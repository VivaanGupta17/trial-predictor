"""
clinicaltrials_fetcher.py
─────────────────────────
Fetches and parses clinical trial data from two complementary sources:
  1. ClinicalTrials.gov v2 REST API  (https://clinicaltrials.gov/api/v2/)
  2. AACT (Aggregate Analysis of ClinicalTrials.gov) PostgreSQL database
     (https://aact.ctti-clinicaltrials.org)

The AACT database is preferred for bulk analysis because it provides a fully
normalised relational schema.  The REST API is used for incremental updates
and individual trial lookups.

Outcome labelling
─────────────────
ClinicalTrials.gov does not provide a single "success / failure" field. We
derive a binary label from the combination of:
  - overall_status        (Completed / Terminated / Withdrawn / Unknown)
  - has_results           (whether a results section is present)
  - primary_completion    (whether primary endpoint was reported)
  - disposition           (in the results, did the drug receive approval or
                           progress to next phase?)

See `TrialOutcomeLabeler` for the full decision tree and its limitations.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator, Optional

import diskcache
import httpx
import pandas as pd
import sqlalchemy as sa
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

# ─── Constants ────────────────────────────────────────────────────────────────

CT_API_BASE = "https://clinicaltrials.gov/api/v2"
DEFAULT_FIELDS = [
    "NCTId", "BriefTitle", "OfficialTitle", "Phase", "OverallStatus",
    "StartDate", "PrimaryCompletionDate", "CompletionDate",
    "LeadSponsorName", "LeadSponsorClass",
    "ResponsiblePartyType",
    "Condition", "InterventionType", "InterventionName",
    "PrimaryOutcomeMeasure", "SecondaryOutcomeMeasure",
    "EnrollmentCount", "EnrollmentType",
    "StudyType", "DesignAllocation", "DesignInterventionModel",
    "DesignMasking", "NumberArms",
    "HasResults", "WhyStopped",
    "LocationCountry",
    "IsFDARegulatedDrug",
]

TERMINAL_STATUSES = {
    "Completed", "Terminated", "Withdrawn",
    "Unknown status", "No longer available",
}
SUCCESS_STATUSES = {"Completed"}
FAILURE_STATUSES = {"Terminated", "Withdrawn"}


# ─── Data models ──────────────────────────────────────────────────────────────

@dataclass
class TrialRecord:
    """Flat representation of a single clinical trial."""
    nct_id: str
    brief_title: str
    official_title: str
    phases: list[str]
    status: str
    start_date: Optional[str]
    primary_completion_date: Optional[str]
    completion_date: Optional[str]
    lead_sponsor: str
    lead_sponsor_class: str    # NIH / INDUSTRY / OTHER
    conditions: list[str]
    intervention_types: list[str]
    intervention_names: list[str]
    primary_endpoints: list[str]
    secondary_endpoints: list[str]
    enrollment: Optional[int]
    enrollment_type: Optional[str]   # Actual / Anticipated
    study_type: Optional[str]        # Interventional / Observational
    allocation: Optional[str]        # Randomized / Non-Randomized
    intervention_model: Optional[str]
    masking: Optional[str]
    n_arms: Optional[int]
    has_results: bool
    why_stopped: Optional[str]
    countries: list[str]
    is_fda_regulated: bool

    # Derived
    outcome_label: Optional[int] = field(default=None)   # 1=success, 0=failure
    outcome_confidence: Optional[float] = field(default=None)


@dataclass
class TrialOutcomeLabeler:
    """
    Heuristic label assignment for clinical trial success / failure.

    Labelling is inherently noisy because 'success' in clinical trials is
    context-dependent (reaching the primary endpoint ≠ regulatory approval).
    We use a tiered confidence approach:

    High confidence (conf=1.0):
      - Status=Terminated + WhyStopped contains safety/efficacy signal → FAILURE
      - Has published results + drug later approved for the indication → SUCCESS

    Medium confidence (conf=0.7):
      - Status=Completed + HasResults=True → likely SUCCESS
      - Status=Terminated, no safety language → FAILURE

    Low confidence (conf=0.4):
      - Status=Completed, no results posted → ambiguous
      - Withdrawn before enrolment → likely abandoned

    IMPORTANT: This labelling strategy introduces survivorship bias.
    Trials that complete but never publish results are systematically
    undercounted in the 'success' category.
    """

    SAFETY_KEYWORDS = frozenset([
        "adverse", "safety", "toxicity", "death", "serious adverse",
        "side effect", "tolerability", "harm", "risk"
    ])
    EFFICACY_KEYWORDS = frozenset([
        "efficacy", "futility", "lack of effect", "not effective",
        "no benefit", "insufficient", "did not meet"
    ])
    ENROLLMENT_KEYWORDS = frozenset([
        "enrollment", "enrolment", "accrual", "recruitment", "insufficient"
    ])

    def label(self, trial: TrialRecord) -> tuple[Optional[int], float]:
        """Returns (label, confidence) where label ∈ {0, 1} or None."""
        status = trial.status
        why = (trial.why_stopped or "").lower()

        if status == "Completed" and trial.has_results:
            return 1, 0.80

        if status == "Completed" and not trial.has_results:
            # Ambiguous: completed but no results — common for old trials
            return None, 0.0

        if status == "Terminated":
            if any(kw in why for kw in self.SAFETY_KEYWORDS):
                return 0, 0.95
            if any(kw in why for kw in self.EFFICACY_KEYWORDS):
                return 0, 0.90
            if any(kw in why for kw in self.ENROLLMENT_KEYWORDS):
                return 0, 0.75
            # Generic termination
            return 0, 0.65

        if status == "Withdrawn":
            # Withdrawn before first participant enrolled → no clinical signal
            return 0, 0.55

        # Unknown / other statuses → drop
        return None, 0.0

    def label_from_row(self, row: dict[str, Any]) -> tuple[Optional[int], float]:
        """Convenience wrapper for DataFrame apply operations."""
        trial = TrialRecord(
            nct_id=row.get("nct_id", ""),
            brief_title=row.get("brief_title", ""),
            official_title=row.get("official_title", ""),
            phases=row.get("phases", []),
            status=row.get("status", ""),
            start_date=row.get("start_date"),
            primary_completion_date=row.get("primary_completion_date"),
            completion_date=row.get("completion_date"),
            lead_sponsor=row.get("lead_sponsor", ""),
            lead_sponsor_class=row.get("lead_sponsor_class", ""),
            conditions=row.get("conditions", []),
            intervention_types=row.get("intervention_types", []),
            intervention_names=row.get("intervention_names", []),
            primary_endpoints=row.get("primary_endpoints", []),
            secondary_endpoints=row.get("secondary_endpoints", []),
            enrollment=row.get("enrollment"),
            enrollment_type=row.get("enrollment_type"),
            study_type=row.get("study_type"),
            allocation=row.get("allocation"),
            intervention_model=row.get("intervention_model"),
            masking=row.get("masking"),
            n_arms=row.get("n_arms"),
            has_results=row.get("has_results", False),
            why_stopped=row.get("why_stopped"),
            countries=row.get("countries", []),
            is_fda_regulated=row.get("is_fda_regulated", False),
        )
        return self.label(trial)


# ─── ClinicalTrials.gov API client ────────────────────────────────────────────

class ClinicalTrialsAPIClient:
    """
    Thin wrapper around the ClinicalTrials.gov v2 API.

    Rate-limiting: The API does not publish explicit rate limits but throttles
    aggressively under load. We default to 3 req/sec with exponential backoff.

    Caching: Responses are cached to disk using `diskcache` to avoid
    re-fetching during iterative development.
    """

    RESULTS_PER_PAGE = 100

    def __init__(
        self,
        cache_dir: str = ".cache/ct_api",
        requests_per_second: float = 3.0,
        timeout: float = 30.0,
    ):
        self.base_url = CT_API_BASE
        self.cache = diskcache.Cache(cache_dir)
        self._min_interval = 1.0 / requests_per_second
        self._last_request_time = 0.0
        self.client = httpx.Client(timeout=timeout)

    def _throttle(self) -> None:
        """Sleep if needed to respect rate limit."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.monotonic()

    def _cache_key(self, url: str, params: dict) -> str:
        raw = url + json.dumps(params, sort_keys=True)
        return hashlib.md5(raw.encode()).hexdigest()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=60),
    )
    def _get(self, endpoint: str, params: dict[str, Any]) -> dict:
        cache_key = self._cache_key(endpoint, params)
        if cache_key in self.cache:
            return self.cache[cache_key]

        self._throttle()
        url = f"{self.base_url}/{endpoint}"
        response = self.client.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        self.cache.set(cache_key, data, expire=86400 * 7)  # 7-day cache
        return data

    def search_trials(
        self,
        phases: list[str] | None = None,
        status: list[str] | None = None,
        study_type: str = "INTERVENTIONAL",
        is_fda_regulated: bool = True,
        fields: list[str] | None = None,
        max_trials: int | None = None,
    ) -> Iterator[dict]:
        """
        Paginate through trial search results.

        Yields individual study dicts from the API response.
        """
        params: dict[str, Any] = {
            "format": "json",
            "pageSize": self.RESULTS_PER_PAGE,
            "fields": ",".join(fields or DEFAULT_FIELDS),
        }

        query_parts = []
        if study_type:
            query_parts.append(f"AREA[StudyType]{study_type}")
        if is_fda_regulated:
            query_parts.append("AREA[IsFDARegulatedDrug]true")
        if phases:
            phase_filter = " OR ".join(
                f"AREA[Phase]{p.upper()}" for p in phases
            )
            query_parts.append(f"({phase_filter})")
        if status:
            status_filter = " OR ".join(
                f"AREA[OverallStatus]{s}" for s in status
            )
            query_parts.append(f"({status_filter})")

        if query_parts:
            params["filter.advanced"] = " AND ".join(query_parts)

        fetched = 0
        page_token = None

        while True:
            if page_token:
                params["pageToken"] = page_token

            data = self._get("studies", params)
            studies = data.get("studies", [])

            for study in studies:
                if max_trials and fetched >= max_trials:
                    return
                yield study
                fetched += 1

            logger.info(f"Fetched {fetched} trials so far...")

            page_token = data.get("nextPageToken")
            if not page_token or not studies:
                break

    def get_trial(self, nct_id: str) -> dict:
        """Fetch a single trial by NCT ID."""
        return self._get(f"studies/{nct_id}", {"format": "json"})


# ─── AACT database client ──────────────────────────────────────────────────────

class AACTDatabaseClient:
    """
    Queries the AACT (Aggregate Analysis of ClinicalTrials.gov) PostgreSQL DB.

    AACT provides a fully normalised schema with pre-joined tables for:
    - studies, conditions, interventions, outcomes, results_groups, etc.

    Schema reference: https://aact.ctti-clinicaltrials.org/data_dictionary

    Requires:
      export AACT_USER=your_username
      export AACT_PASSWORD=your_password
    Or pass credentials directly to the constructor.
    """

    AACT_HOST = "aact-db.ctti-clinicaltrials.org"
    AACT_PORT = 5432
    AACT_DB = "aact"

    def __init__(
        self,
        user: str | None = None,
        password: str | None = None,
        host: str | None = None,
    ):
        import os
        self.user = user or os.getenv("AACT_USER")
        self.password = password or os.getenv("AACT_PASSWORD")
        self.host = host or self.AACT_HOST

        if not self.user or not self.password:
            raise ValueError(
                "AACT credentials required. Set AACT_USER and AACT_PASSWORD "
                "environment variables or pass user/password directly.\n"
                "Register free at: https://aact.ctti-clinicaltrials.org/users/sign_up"
            )

        dsn = (
            f"postgresql://{self.user}:{self.password}"
            f"@{self.host}:{self.AACT_PORT}/{self.AACT_DB}"
        )
        self.engine = sa.create_engine(dsn, pool_pre_ping=True)

    def fetch_trials(
        self,
        phases: list[str] | None = None,
        start_year: int = 2000,
        end_year: int = 2023,
        study_type: str = "Interventional",
        limit: int | None = None,
    ) -> pd.DataFrame:
        """
        Fetch trial metadata with all relevant tables joined.

        Returns a DataFrame with one row per trial.
        """
        phase_filter = ""
        if phases:
            phase_list = ", ".join(f"'Phase {p}'" for p in phases)
            phase_filter = f"AND s.phase IN ({phase_list})"

        limit_clause = f"LIMIT {limit}" if limit else ""

        query = f"""
        SELECT
            s.nct_id,
            s.brief_title,
            s.official_title,
            s.phase,
            s.overall_status,
            s.start_date,
            s.primary_completion_date,
            s.completion_date,
            s.enrollment,
            s.enrollment_type,
            s.study_type,
            s.why_stopped,
            s.has_us_facility,
            s.number_of_arms,
            s.allocation,
            s.intervention_model,
            s.masking,
            s.has_expanded_access,
            s.is_fda_regulated_drug,
            sp.name          AS lead_sponsor,
            sp.agency_class  AS lead_sponsor_class,
            EXTRACT(YEAR FROM s.start_date)::INT AS start_year,
            CASE WHEN r.nct_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_results
        FROM studies s
        LEFT JOIN sponsors sp
            ON s.nct_id = sp.nct_id AND sp.lead_or_collaborator = 'lead'
        LEFT JOIN (
            SELECT DISTINCT nct_id FROM reported_events
        ) r ON s.nct_id = r.nct_id
        WHERE s.study_type = '{study_type}'
          AND s.overall_status IN (
              'Completed', 'Terminated', 'Withdrawn', 'Unknown status'
          )
          AND EXTRACT(YEAR FROM s.start_date) BETWEEN {start_year} AND {end_year}
          AND s.is_fda_regulated_drug = TRUE
          {phase_filter}
        ORDER BY s.start_date
        {limit_clause}
        """

        logger.info(f"Querying AACT for trials ({start_year}–{end_year})...")
        df = pd.read_sql(query, self.engine)
        logger.info(f"Retrieved {len(df):,} trials")
        return df

    def fetch_conditions(self, nct_ids: list[str]) -> pd.DataFrame:
        """Fetch conditions for a set of trial NCT IDs."""
        ids = ", ".join(f"'{nct_id}'" for nct_id in nct_ids)
        query = f"""
        SELECT nct_id, downcase_name AS condition
        FROM conditions
        WHERE nct_id IN ({ids})
        """
        return pd.read_sql(query, self.engine)

    def fetch_interventions(self, nct_ids: list[str]) -> pd.DataFrame:
        """Fetch drug/biologic interventions for a set of trials."""
        ids = ", ".join(f"'{nct_id}'" for nct_id in nct_ids)
        query = f"""
        SELECT nct_id, intervention_type, name AS intervention_name
        FROM interventions
        WHERE nct_id IN ({ids})
          AND intervention_type IN ('Drug', 'Biological', 'Combination Product')
        """
        return pd.read_sql(query, self.engine)

    def fetch_endpoints(self, nct_ids: list[str]) -> pd.DataFrame:
        """Fetch primary and secondary endpoints."""
        ids = ", ".join(f"'{nct_id}'" for nct_id in nct_ids)
        query = f"""
        SELECT nct_id, outcome_type, title AS endpoint_title,
               time_frame, measure
        FROM design_outcomes
        WHERE nct_id IN ({ids})
        ORDER BY nct_id, outcome_type
        """
        return pd.read_sql(query, self.engine)

    def fetch_results_outcomes(self, nct_ids: list[str]) -> pd.DataFrame:
        """Fetch published primary outcome results (p-values, effect sizes)."""
        ids = ", ".join(f"'{nct_id}'" for nct_id in nct_ids)
        query = f"""
        SELECT oa.nct_id,
               oa.title,
               oa.param_type,
               oa.param_value,
               oa.p_value,
               oa.p_value_modifier,
               oa.ci_lower_limit,
               oa.ci_upper_limit
        FROM outcome_analyses oa
        JOIN outcomes o
            ON oa.outcome_id = o.id
        WHERE oa.nct_id IN ({ids})
          AND o.outcome_type = 'Primary'
        """
        return pd.read_sql(query, self.engine)

    def close(self) -> None:
        self.engine.dispose()


# ─── Sponsor feature extraction ───────────────────────────────────────────────

class SponsorFeatureExtractor:
    """
    Computes sponsor-level features from historical trial data.

    These are lagged features: for each trial, we compute sponsor statistics
    from trials that *completed before* the current trial's start date, to
    prevent data leakage.
    """

    def __init__(self, historical_df: pd.DataFrame):
        """
        Parameters
        ----------
        historical_df : DataFrame with columns:
            nct_id, lead_sponsor, start_date, completion_date, phase,
            outcome_label (0/1), condition_msh (MeSH therapeutic area)
        """
        self.df = historical_df.copy()
        self.df["start_date"] = pd.to_datetime(self.df["start_date"])
        self.df["completion_date"] = pd.to_datetime(self.df["completion_date"])

    def compute_sponsor_features(
        self, sponsor: str, as_of_date: pd.Timestamp
    ) -> dict[str, float]:
        """
        Compute time-lagged sponsor features as of a given date.
        """
        prior = self.df[
            (self.df["lead_sponsor"] == sponsor)
            & (self.df["completion_date"] < as_of_date)
        ]

        n_trials = len(prior)
        if n_trials == 0:
            return {
                "sponsor_n_trials": 0,
                "sponsor_success_rate": float("nan"),
                "sponsor_phase2_rate": float("nan"),
                "sponsor_phase3_rate": float("nan"),
                "sponsor_years_active": 0,
                "sponsor_n_indications": 0,
            }

        labeled = prior.dropna(subset=["outcome_label"])
        success_rate = (
            labeled["outcome_label"].mean() if len(labeled) > 0 else float("nan")
        )
        phase2 = prior[prior["phase"].str.contains("2", na=False)]
        phase3 = prior[prior["phase"].str.contains("3", na=False)]

        years_active = (
            (as_of_date - prior["start_date"].min()).days / 365.25
        )

        n_indications = (
            prior["condition_msh"].nunique()
            if "condition_msh" in prior.columns
            else float("nan")
        )

        return {
            "sponsor_n_trials": n_trials,
            "sponsor_success_rate": success_rate,
            "sponsor_phase2_n": len(phase2),
            "sponsor_phase2_rate": (
                phase2["outcome_label"].mean()
                if len(phase2) > 0
                else float("nan")
            ),
            "sponsor_phase3_n": len(phase3),
            "sponsor_phase3_rate": (
                phase3["outcome_label"].mean()
                if len(phase3) > 0
                else float("nan")
            ),
            "sponsor_years_active": years_active,
            "sponsor_n_indications": n_indications,
        }

    def compute_indication_sponsor_features(
        self, sponsor: str, indication: str, as_of_date: pd.Timestamp
    ) -> dict[str, float]:
        """
        Sponsor success rate *specifically in the same indication*.
        """
        prior = self.df[
            (self.df["lead_sponsor"] == sponsor)
            & (self.df["condition_msh"] == indication)
            & (self.df["completion_date"] < as_of_date)
        ]

        n = len(prior)
        labeled = prior.dropna(subset=["outcome_label"])
        return {
            "sponsor_indication_n_trials": n,
            "sponsor_indication_success_rate": (
                labeled["outcome_label"].mean() if len(labeled) > 0 else float("nan")
            ),
        }

    def compute_all(self, trials_df: pd.DataFrame) -> pd.DataFrame:
        """
        Vectorised computation of sponsor features for all trials.
        Returns a DataFrame of sponsor features indexed by nct_id.
        """
        logger.info("Computing sponsor features (this may take a few minutes)...")

        results = []
        for _, row in trials_df.iterrows():
            sponsor = row.get("lead_sponsor", "")
            indication = row.get("condition_msh", "")
            start_date = pd.Timestamp(row.get("start_date", pd.NaT))

            sponsor_feats = self.compute_sponsor_features(sponsor, start_date)
            indication_feats = self.compute_indication_sponsor_features(
                sponsor, indication, start_date
            )

            results.append({
                "nct_id": row["nct_id"],
                **sponsor_feats,
                **indication_feats,
            })

        return pd.DataFrame(results).set_index("nct_id")


# ─── Main pipeline entry point ────────────────────────────────────────────────

class ClinicalTrialsFetcher:
    """
    Orchestrates the full data collection pipeline:
      1. Fetch trial metadata (API or AACT)
      2. Fetch related tables (conditions, interventions, endpoints)
      3. Assign outcome labels
      4. Compute sponsor features
      5. Save to Parquet
    """

    def __init__(
        self,
        source: str = "api",
        cache_dir: str = ".cache",
        aact_user: str | None = None,
        aact_password: str | None = None,
    ):
        self.source = source
        self.labeler = TrialOutcomeLabeler()

        if source == "api":
            self.api_client = ClinicalTrialsAPIClient(
                cache_dir=f"{cache_dir}/ct_api"
            )
        elif source == "aact":
            self.aact_client = AACTDatabaseClient(
                user=aact_user, password=aact_password
            )
        else:
            raise ValueError(f"source must be 'api' or 'aact', got '{source}'")

    def fetch(
        self,
        phases: list[str] | None = None,
        start_year: int = 2000,
        end_year: int = 2023,
        output_path: str = "data/raw/trials.parquet",
        max_trials: int | None = None,
    ) -> pd.DataFrame:
        """Run the full fetch pipeline."""
        if self.source == "aact":
            df = self.aact_client.fetch_trials(
                phases=phases,
                start_year=start_year,
                end_year=end_year,
                limit=max_trials,
            )
        else:
            records = []
            for raw in self.api_client.search_trials(
                phases=phases,
                status=["COMPLETED", "TERMINATED", "WITHDRAWN"],
                max_trials=max_trials,
            ):
                record = self._parse_api_response(raw)
                records.append(asdict(record))
            df = pd.DataFrame(records)

        # Label outcomes
        logger.info("Assigning outcome labels...")
        labels_confidence = df.apply(
            lambda row: pd.Series(self.labeler.label_from_row(row.to_dict())),
            axis=1,
        )
        df["outcome_label"] = labels_confidence[0]
        df["outcome_confidence"] = labels_confidence[1]

        label_counts = df["outcome_label"].value_counts()
        logger.info(
            f"Label distribution: {label_counts.to_dict()} "
            f"(unlabelled: {df['outcome_label'].isna().sum()})"
        )

        # Save
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved {len(df):,} trials to {output_path}")

        return df

    def _parse_api_response(self, raw: dict) -> TrialRecord:
        """Parse a ClinicalTrials.gov v2 API study dict into TrialRecord."""
        proto = raw.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        design = proto.get("designModule", {})
        sponsor_mod = proto.get("sponsorCollaboratorsModule", {})
        conditions_mod = proto.get("conditionsModule", {})
        interventions_mod = proto.get("armsInterventionsModule", {})
        outcomes_mod = proto.get("outcomesModule", {})
        eligibility = proto.get("eligibilityModule", {})
        oversight = proto.get("oversightModule", {})
        results_mod = raw.get("resultsSection", {})

        phases = design.get("phases", [])
        enrollment_info = design.get("enrollmentInfo", {})
        design_info = design.get("designInfo", {})
        masking_info = design_info.get("maskingInfo", {})

        lead_sponsor = sponsor_mod.get("leadSponsor", {})

        primary_outcomes = outcomes_mod.get("primaryOutcomes", [])
        secondary_outcomes = outcomes_mod.get("secondaryOutcomes", [])

        return TrialRecord(
            nct_id=ident.get("nctId", ""),
            brief_title=ident.get("briefTitle", ""),
            official_title=ident.get("officialTitle", ""),
            phases=phases,
            status=status_mod.get("overallStatus", ""),
            start_date=status_mod.get("startDateStruct", {}).get("date"),
            primary_completion_date=status_mod.get(
                "primaryCompletionDateStruct", {}
            ).get("date"),
            completion_date=status_mod.get("completionDateStruct", {}).get("date"),
            lead_sponsor=lead_sponsor.get("name", ""),
            lead_sponsor_class=lead_sponsor.get("class", ""),
            conditions=conditions_mod.get("conditions", []),
            intervention_types=[
                i.get("type", "")
                for i in interventions_mod.get("interventions", [])
            ],
            intervention_names=[
                i.get("name", "")
                for i in interventions_mod.get("interventions", [])
            ],
            primary_endpoints=[
                o.get("measure", "")
                for o in primary_outcomes
            ],
            secondary_endpoints=[
                o.get("measure", "")
                for o in secondary_outcomes
            ],
            enrollment=enrollment_info.get("count"),
            enrollment_type=enrollment_info.get("type"),
            study_type=design.get("studyType"),
            allocation=design_info.get("allocation"),
            intervention_model=design_info.get("interventionModel"),
            masking=masking_info.get("masking"),
            n_arms=design.get("nbrArms"),
            has_results=bool(results_mod),
            why_stopped=status_mod.get("whyStopped"),
            countries=[
                loc.get("country", "")
                for loc in raw.get("protocolSection", {})
                .get("contactsLocationsModule", {})
                .get("locations", [])
            ],
            is_fda_regulated=oversight.get("isFdaRegulatedDrug", False),
        )


import hashlib
import json
from pathlib import Path


CACHE_DIR = Path(".ct_api_cache")


def _cache_key(nct_id: str) -> str:
    return hashlib.md5(nct_id.encode()).hexdigest()


def save_to_cache(nct_id: str, data: dict, cache_dir: Path = CACHE_DIR) -> None:
    """Persist a ClinicalTrials API response to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fpath = cache_dir / f"{_cache_key(nct_id)}.json"
    with open(fpath, "w") as f:
        json.dump({"nct_id": nct_id, "data": data}, f)


def load_from_cache(nct_id: str, cache_dir: Path = CACHE_DIR) -> dict | None:
    """Return cached response or None if not found."""
    fpath = cache_dir / f"{_cache_key(nct_id)}.json"
    if fpath.exists():
        with open(fpath) as f:
            payload = json.load(f)
        return payload.get("data")
    return None
