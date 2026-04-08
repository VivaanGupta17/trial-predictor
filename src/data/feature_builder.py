"""
feature_builder.py
──────────────────
Feature engineering pipeline that assembles the final feature matrix for
clinical trial outcome prediction.

Feature groups:
  1. Compound features        — physicochemical (Lipinski, lead-likeness),
                                structural (drug type, mechanism), target profile
  2. Trial design features    — phase, enrollment, blinding, endpoint type,
                                number of arms, duration, study design
  3. Indication features      — therapeutic area, orphan designation,
                                prior approval rate, competitive landscape
  4. Sponsor features         — historical success rate, portfolio size,
                                experience in indication (computed by
                                SponsorFeatureExtractor with temporal lag)
  5. Temporal features        — start year, regulatory environment trends,
                                competitive landscape at time of filing

Design principles:
  - All features are computed *as of the trial start date* to prevent leakage
  - Categorical features are ordinal-encoded or binary; embeddings are handled
    by the neural model separately
  - Temporal features use rolling windows on prior-completed trials only
  - Missing values are flagged with an additional binary indicator column
"""

from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import LabelEncoder

# ─── Therapeutic area mapping (MeSH-based) ───────────────────────────────────

# Maps free-text condition names to standardised MeSH therapeutic areas.
# This is a simplified mapping; a production system would use a MeSH hierarchy
# lookup or a trained NER model.
CONDITION_TO_TA: dict[str, str] = {
    # Oncology
    "cancer": "oncology",
    "carcinoma": "oncology",
    "leukemia": "oncology",
    "lymphoma": "oncology",
    "sarcoma": "oncology",
    "tumor": "oncology",
    "tumour": "oncology",
    "melanoma": "oncology",
    "glioblastoma": "oncology",
    "myeloma": "oncology",

    # Cardiovascular
    "heart failure": "cardiovascular",
    "hypertension": "cardiovascular",
    "myocardial infarction": "cardiovascular",
    "coronary": "cardiovascular",
    "atrial fibrillation": "cardiovascular",
    "stroke": "cardiovascular",
    "atherosclerosis": "cardiovascular",

    # CNS/Neurology
    "alzheimer": "cns",
    "parkinson": "cns",
    "depression": "cns",
    "schizophrenia": "cns",
    "epilepsy": "cns",
    "multiple sclerosis": "cns",
    "migraine": "cns",
    "anxiety": "cns",

    # Respiratory
    "asthma": "respiratory",
    "copd": "respiratory",
    "chronic obstructive": "respiratory",
    "pulmonary fibrosis": "respiratory",
    "lung": "respiratory",

    # Infectious disease
    "hiv": "infectious_disease",
    "tuberculosis": "infectious_disease",
    "hepatitis": "infectious_disease",
    "malaria": "infectious_disease",
    "covid": "infectious_disease",
    "influenza": "infectious_disease",
    "bacterial": "infectious_disease",

    # Metabolic
    "diabetes": "metabolic",
    "obesity": "metabolic",
    "dyslipidemia": "metabolic",
    "non-alcoholic fatty liver": "metabolic",
    "nash": "metabolic",

    # Autoimmune / Inflammatory
    "rheumatoid arthritis": "autoimmune",
    "inflammatory bowel": "autoimmune",
    "crohn": "autoimmune",
    "ulcerative colitis": "autoimmune",
    "lupus": "autoimmune",
    "psoriasis": "autoimmune",

    # Rare disease
    "orphan": "rare_disease",
}

# Historical Phase II → III success rates by therapeutic area (literature estimates)
# Source: BIO/QLS analysis of clinical development success rates 2011-2020
TA_PHASE_SUCCESS_RATES: dict[str, dict[str, float]] = {
    "hematology":         {"p1_p2": 0.65, "p2_p3": 0.46, "p3_nda": 0.65},
    "oncology":           {"p1_p2": 0.46, "p2_p3": 0.28, "p3_nda": 0.54},
    "cardiovascular":     {"p1_p2": 0.58, "p2_p3": 0.38, "p3_nda": 0.60},
    "cns":                {"p1_p2": 0.48, "p2_p3": 0.19, "p3_nda": 0.50},
    "respiratory":        {"p1_p2": 0.58, "p2_p3": 0.45, "p3_nda": 0.68},
    "infectious_disease": {"p1_p2": 0.62, "p2_p3": 0.52, "p3_nda": 0.76},
    "metabolic":          {"p1_p2": 0.58, "p2_p3": 0.42, "p3_nda": 0.62},
    "autoimmune":         {"p1_p2": 0.64, "p2_p3": 0.48, "p3_nda": 0.71},
    "rare_disease":       {"p1_p2": 0.71, "p2_p3": 0.56, "p3_nda": 0.85},  # FDA priority review
    "other":              {"p1_p2": 0.55, "p2_p3": 0.35, "p3_nda": 0.60},
}

# Endpoint type classification
BIOMARKER_ENDPOINTS = frozenset([
    "biomarker", "surrogate", "pfs", "progression-free", "dfs",
    "disease-free", "os", "overall survival", "event-free", "efs",
])
SUBJECTIVE_ENDPOINTS = frozenset([
    "pain", "quality of life", "vas", "nrs", "patient-reported",
    "functional", "disability", "symptom"
])


# ─── Feature extraction utilities ────────────────────────────────────────────

def extract_phase_numeric(phase_list: list[str] | str | None) -> Optional[float]:
    """
    Extract a numeric phase value from ClinicalTrials.gov phase strings.

    Phase lists like ['Phase 2', 'Phase 3'] → 2.5 (transitional)
    'Phase 2' → 2.0
    'Phase 1/Phase 2' → 1.5
    """
    if phase_list is None:
        return None

    if isinstance(phase_list, str):
        phases_raw = [phase_list]
    else:
        phases_raw = list(phase_list)

    phase_nums = []
    for p in phases_raw:
        match = re.search(r"(\d+)", str(p))
        if match:
            phase_nums.append(int(match.group(1)))

    if not phase_nums:
        return None
    return float(np.mean(phase_nums))


def classify_therapeutic_area(conditions: list[str] | str) -> str:
    """Map conditions to therapeutic area using keyword matching."""
    if isinstance(conditions, str):
        conditions_list = [conditions]
    else:
        conditions_list = list(conditions) if conditions else []

    conditions_str = " ".join(conditions_list).lower()

    for keyword, ta in CONDITION_TO_TA.items():
        if keyword in conditions_str:
            return ta

    return "other"


def classify_endpoint_type(endpoints: list[str] | str) -> str:
    """Classify primary endpoint as 'clinical', 'biomarker', or 'subjective'."""
    if isinstance(endpoints, str):
        eps = [endpoints]
    else:
        eps = list(endpoints) if endpoints else []

    ep_str = " ".join(eps).lower()

    if any(kw in ep_str for kw in BIOMARKER_ENDPOINTS):
        return "biomarker"
    if any(kw in ep_str for kw in SUBJECTIVE_ENDPOINTS):
        return "subjective"
    return "clinical"


def compute_trial_duration_months(
    start_date: Optional[str], completion_date: Optional[str]
) -> Optional[float]:
    """Compute planned/actual trial duration in months."""
    try:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(completion_date)
        if pd.isna(start) or pd.isna(end):
            return None
        return (end - start).days / 30.44
    except Exception:
        return None


def classify_masking(masking: Optional[str]) -> str:
    """Normalise masking description to: double_blind / single_blind / open_label."""
    if not masking:
        return "unknown"
    masking_lower = masking.lower()
    if "double" in masking_lower:
        return "double_blind"
    if "single" in masking_lower:
        return "single_blind"
    if "none" in masking_lower or "open" in masking_lower:
        return "open_label"
    return "unknown"


def classify_control_type(allocation: Optional[str], masking: Optional[str]) -> str:
    """Classify trial control type."""
    if not allocation:
        return "unknown"
    alloc_lower = allocation.lower()
    if "randomized" in alloc_lower or "randomised" in alloc_lower:
        masking_type = classify_masking(masking)
        if masking_type == "double_blind":
            return "rct_double_blind"
        elif masking_type == "single_blind":
            return "rct_single_blind"
        else:
            return "rct_open_label"
    if "non-randomized" in alloc_lower or "single arm" in alloc_lower:
        return "non_randomized"
    return "unknown"


# ─── Indication competitive landscape ────────────────────────────────────────

class IndicationCompetitiveLandscape:
    """
    Computes indication-level competitive features as of a given date.

    These features capture:
      - How crowded the indication space is (# competing active trials)
      - Historical indication-level success rates
      - Whether there are approved drugs already (vs. unmet need)
    """

    def __init__(self, all_trials_df: pd.DataFrame):
        self.df = all_trials_df.copy()
        self.df["start_date"] = pd.to_datetime(self.df["start_date"])
        self.df["completion_date"] = pd.to_datetime(
            self.df.get("completion_date", pd.NaT)
        )

    def get_indication_features(
        self, therapeutic_area: str, as_of_date: pd.Timestamp
    ) -> dict[str, float]:
        """
        Returns indication-level features for a specific TA and date.
        """
        # Trials in the same TA active at time of filing
        active = self.df[
            (self.df["therapeutic_area"] == therapeutic_area)
            & (self.df["start_date"] <= as_of_date)
            & (
                self.df["completion_date"].isna()
                | (self.df["completion_date"] >= as_of_date)
            )
        ]

        # Prior completed trials in the same TA
        prior_completed = self.df[
            (self.df["therapeutic_area"] == therapeutic_area)
            & (self.df["completion_date"] < as_of_date)
        ]
        prior_labeled = prior_completed.dropna(subset=["outcome_label"])

        base_rate = TA_PHASE_SUCCESS_RATES.get(therapeutic_area, {})

        return {
            "indication_n_active_trials": len(active),
            "indication_n_prior_trials": len(prior_completed),
            "indication_prior_success_rate": (
                prior_labeled["outcome_label"].mean()
                if len(prior_labeled) > 0
                else base_rate.get("p2_p3", float("nan"))
            ),
            "indication_p1_p2_base_rate": base_rate.get("p1_p2", float("nan")),
            "indication_p2_p3_base_rate": base_rate.get("p2_p3", float("nan")),
            "indication_p3_approval_base_rate": base_rate.get("p3_nda", float("nan")),
            "indication_competition_density": (
                len(active) / max(1, len(prior_completed))
            ),
        }


# ─── Main feature builder ─────────────────────────────────────────────────────

class FeatureBuilder:
    """
    Assembles all feature groups into a unified DataFrame.

    Usage:
        builder = FeatureBuilder(trials_df, compound_features_df, sponsor_features_df)
        X, y = builder.build()
    """

    # Categorical columns to ordinal-encode
    CATEGORICAL_COLS = [
        "phase_category", "therapeutic_area", "lead_sponsor_class",
        "masking_type", "control_type", "endpoint_type",
        "allocation", "intervention_model",
    ]

    # Numeric columns expected in final feature matrix
    NUMERIC_COLS = [
        # Phase
        "phase_numeric",
        # Compound
        "molecular_weight", "logp", "tpsa", "hbd", "hba",
        "rotatable_bonds", "ring_count", "lipinski_violations",
        "lead_likeness_violations", "n_targets",
        "n_interventions", "has_combination",
        # Trial design
        "enrollment_log", "n_arms", "n_primary_endpoints",
        "n_secondary_endpoints", "trial_duration_months",
        "is_randomized", "is_blinded", "is_placebo_controlled",
        # Indication
        "indication_n_active_trials", "indication_n_prior_trials",
        "indication_prior_success_rate",
        "indication_p2_p3_base_rate", "indication_competition_density",
        # Sponsor
        "sponsor_n_trials", "sponsor_success_rate",
        "sponsor_phase2_rate", "sponsor_phase3_rate",
        "sponsor_years_active", "sponsor_n_indications",
        "sponsor_indication_n_trials", "sponsor_indication_success_rate",
        # Temporal
        "start_year", "years_since_2000",
    ]

    def __init__(
        self,
        trials_df: pd.DataFrame,
        compound_features_df: Optional[pd.DataFrame] = None,
        sponsor_features_df: Optional[pd.DataFrame] = None,
    ):
        self.trials = trials_df.copy()
        self.compound_features = compound_features_df
        self.sponsor_features = sponsor_features_df
        self._encoders: dict[str, LabelEncoder] = {}

    def _compute_trial_features(self) -> pd.DataFrame:
        """Compute trial design features from the raw trials DataFrame."""
        df = self.trials.copy()

        # Phase
        df["phase_numeric"] = df["phases"].apply(extract_phase_numeric)
        df["phase_category"] = df["phase_numeric"].apply(
            lambda x: f"phase_{int(x)}" if x and not pd.isna(x) else "unknown"
        )

        # Therapeutic area
        df["therapeutic_area"] = df["conditions"].apply(classify_therapeutic_area)

        # Enrollment
        df["enrollment_log"] = np.log1p(
            pd.to_numeric(df.get("enrollment", pd.Series()), errors="coerce")
        )

        # Arms / endpoints
        df["n_arms"] = pd.to_numeric(df.get("n_arms", pd.Series()), errors="coerce")
        df["n_primary_endpoints"] = df["primary_endpoints"].apply(
            lambda x: len(x) if isinstance(x, list) else 1
        )
        df["n_secondary_endpoints"] = df["secondary_endpoints"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )

        # Endpoint type
        df["endpoint_type"] = df["primary_endpoints"].apply(classify_endpoint_type)

        # Trial duration
        df["trial_duration_months"] = df.apply(
            lambda row: compute_trial_duration_months(
                row.get("start_date"), row.get("completion_date")
            ),
            axis=1,
        )

        # Design features
        df["masking_type"] = df["masking"].apply(classify_masking)
        df["control_type"] = df.apply(
            lambda row: classify_control_type(
                row.get("allocation"), row.get("masking")
            ),
            axis=1,
        )
        df["is_randomized"] = (
            df.get("allocation", pd.Series(dtype=str))
            .str.lower()
            .str.contains("randomized|randomised", na=False)
            .astype(int)
        )
        df["is_blinded"] = (df["masking_type"] != "open_label").astype(int)
        df["is_placebo_controlled"] = (
            df.get("intervention_model", pd.Series(dtype=str))
            .str.lower()
            .str.contains("placebo", na=False)
            .astype(int)
        )

        # Sponsor class
        df["lead_sponsor_class"] = (
            df.get("lead_sponsor_class", pd.Series(dtype=str)).fillna("OTHER")
        )

        # Temporal
        df["start_year"] = pd.to_datetime(df["start_date"], errors="coerce").dt.year
        df["years_since_2000"] = df["start_year"] - 2000

        # Orphan drug designation (proxy: check conditions for rare disease markers)
        df["has_orphan_designation"] = (
            df["therapeutic_area"] == "rare_disease"
        ).astype(int)

        # FDA regulated
        df["is_fda_regulated"] = (
            df.get("is_fda_regulated", pd.Series(dtype=bool)).fillna(False).astype(int)
        )

        return df

    def _add_missing_indicators(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """Add binary missing-value indicator columns."""
        for col in cols:
            if col in df.columns:
                missing_col = f"{col}_missing"
                df[missing_col] = df[col].isna().astype(int)
        return df

    def _ordinal_encode_categoricals(
        self, df: pd.DataFrame, fit: bool = True
    ) -> pd.DataFrame:
        """Ordinal-encode categorical columns."""
        for col in self.CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            df[col] = df[col].fillna("unknown").astype(str)
            if fit:
                le = LabelEncoder()
                df[f"{col}_encoded"] = le.fit_transform(df[col])
                self._encoders[col] = le
            else:
                le = self._encoders.get(col)
                if le:
                    known_classes = set(le.classes_)
                    df[col] = df[col].apply(
                        lambda x: x if x in known_classes else "unknown"
                    )
                    df[f"{col}_encoded"] = le.transform(df[col])
        return df

    def build(
        self,
        fit_encoders: bool = True,
        include_label: bool = True,
        min_label_confidence: float = 0.6,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Build the full feature matrix.

        Parameters
        ----------
        fit_encoders : bool
            If True, fit label encoders (use for training set).
            If False, use pre-fitted encoders (use for test/inference).
        include_label : bool
            If True, also return the outcome label series.
        min_label_confidence : float
            Minimum labelling confidence; trials with lower confidence
            are dropped (set outcome_label = NaN).

        Returns
        -------
        X : DataFrame of features
        y : Series of outcome labels (1=success, 0=failure), or None
        """
        logger.info("Computing trial design features...")
        df = self._compute_trial_features()

        # Merge compound features
        if self.compound_features is not None:
            logger.info("Merging compound features...")
            df = df.merge(
                self.compound_features,
                left_on="nct_id",
                right_index=True,
                how="left",
            )

        # Merge sponsor features
        if self.sponsor_features is not None:
            logger.info("Merging sponsor features...")
            df = df.merge(
                self.sponsor_features,
                left_on="nct_id",
                right_index=True,
                how="left",
            )

        # Apply label confidence filter
        if "outcome_confidence" in df.columns and include_label:
            low_conf = df["outcome_confidence"] < min_label_confidence
            if low_conf.sum() > 0:
                logger.warning(
                    f"Dropping {low_conf.sum():,} trials below confidence threshold "
                    f"({min_label_confidence})"
                )
                df.loc[low_conf, "outcome_label"] = np.nan

        # Add missing value indicators
        df = self._add_missing_indicators(df, self.NUMERIC_COLS)

        # Ordinal-encode categoricals
        df = self._ordinal_encode_categoricals(df, fit=fit_encoders)

        # Select feature columns (numeric + encoded categoricals)
        feature_cols = (
            self.NUMERIC_COLS
            + [f"{c}_encoded" for c in self.CATEGORICAL_COLS if c in df.columns]
            + [f"{c}_missing" for c in self.NUMERIC_COLS if f"{c}_missing" in df.columns]
        )
        feature_cols = [c for c in feature_cols if c in df.columns]

        X = df[feature_cols].copy()

        # Log feature statistics
        logger.info(
            f"Feature matrix: {X.shape[0]:,} samples × {X.shape[1]} features"
        )
        missing_pct = (X.isna().sum() / len(X) * 100).sort_values(ascending=False)
        high_missing = missing_pct[missing_pct > 20]
        if len(high_missing) > 0:
            logger.warning(
                f"High missing rate features: {high_missing.to_dict()}"
            )

        if not include_label or "outcome_label" not in df.columns:
            return X, None

        y = df["outcome_label"].astype(float)
        labeled_mask = y.notna()
        logger.info(
            f"Labeled samples: {labeled_mask.sum():,} / {len(y):,} "
            f"({labeled_mask.mean()*100:.1f}%)"
        )

        return X[labeled_mask], y[labeled_mask]

    def get_feature_names(self) -> list[str]:
        """Return feature names in the order they appear in the feature matrix."""
        feature_cols = (
            self.NUMERIC_COLS
            + [f"{c}_encoded" for c in self.CATEGORICAL_COLS]
        )
        return feature_cols

    def transform(self, trials_df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new trial data using fitted encoders (inference mode).
        """
        builder = FeatureBuilder(
            trials_df=trials_df,
            compound_features=self.compound_features,
            sponsor_features=self.sponsor_features,
        )
        builder._encoders = self._encoders
        X, _ = builder.build(fit_encoders=False, include_label=False)
        return X


# ─── Temporal train/test splitter ─────────────────────────────────────────────

def temporal_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    start_year: pd.Series,
    cutoff_year: int = 2018,
    gap_years: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Temporal split: train on trials starting before cutoff, test on those after.

    A gap of `gap_years` is added between train and test periods to account
    for the time lag between trial start and result publication.

    This is the only valid validation strategy for clinical trial prediction —
    random splits would leak future information about trial outcomes.
    """
    train_mask = start_year < cutoff_year
    test_mask = start_year >= (cutoff_year + gap_years)

    X_train = X[train_mask]
    X_test = X[test_mask]
    y_train = y[train_mask]
    y_test = y[test_mask]

    logger.info(
        f"Temporal split (cutoff={cutoff_year}, gap={gap_years}y): "
        f"train={len(X_train):,}, test={len(X_test):,} "
        f"| Train success rate: {y_train.mean():.3f} "
        f"| Test success rate: {y_test.mean():.3f}"
    )
    return X_train, X_test, y_train, y_test

TEMPORAL_SPLIT_YEAR = 2019  # train <= 2018, test >= 2019


MOA_UNKNOWN_LABEL = "unknown_moa"


def handle_missing_mechanism_of_action(df, moa_col: str = "mechanism_of_action") -> tuple:
    """
    Gracefully fill missing mechanism of action (MoA) fields.

    Strategy:
      1. If drug class is known, impute from most common MoA in that class.
      2. Otherwise, assign 'unknown_moa' placeholder category.
      3. Add a boolean indicator feature 'moa_imputed' for downstream models.
    """
    out = df.copy()
    missing_mask = out[moa_col].isna() | (out[moa_col] == "")

    if "drug_class" in out.columns:
        # class-level mode imputation
        class_mode = (
            out[~missing_mask]
            .groupby("drug_class")[moa_col]
            .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else MOA_UNKNOWN_LABEL)
        )
        for cls, mode_val in class_mode.items():
            class_mask = missing_mask & (out["drug_class"] == cls)
            out.loc[class_mask, moa_col] = mode_val

    # fill remaining with placeholder
    still_missing = out[moa_col].isna() | (out[moa_col] == "")
    out.loc[still_missing, moa_col] = MOA_UNKNOWN_LABEL
    out["moa_imputed"] = missing_mask.astype(int)

    return out, int(missing_mask.sum())
