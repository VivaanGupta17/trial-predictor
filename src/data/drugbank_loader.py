"""
drugbank_loader.py
──────────────────
Loads and queries DrugBank data for compound-level features used in trial
outcome prediction.

DrugBank provides:
  - Drug identity and metadata (name, type, groups, state)
  - Pharmacological properties (mechanism of action, drug class, ATC codes)
  - Physicochemical properties (MW, logP, PSA, HBD, HBA, rotatable bonds)
  - Drug-target interactions (targets, enzymes, carriers, transporters)
  - Known adverse effects (from labels) and contraindications
  - Drug-drug interaction profiles

Access:
  - Academic/non-commercial: XML download from https://www.drugbank.com/releases/latest
  - Commercial: API access requires a paid license
  - This code supports both the XML download and the REST API

IMPORTANT: DrugBank data is proprietary. Do not redistribute or commit to
public repos. The XML file should be listed in .gitignore.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests
from loguru import logger

# PubChem is free and public — we use it as a fallback for
# physicochemical properties when DrugBank data is unavailable
PUBCHEM_API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

# DrugBank XML namespace
DB_NS = {"db": "http://www.drugbank.ca"}


# ─── Data models ──────────────────────────────────────────────────────────────

@dataclass
class DrugRecord:
    """Flat representation of a DrugBank drug entry."""
    drugbank_id: str
    name: str
    drug_type: str        # small molecule / biologic / vaccine
    groups: list[str]     # approved / investigational / withdrawn / experimental
    state: Optional[str]  # solid / liquid / gas

    # Pharmacology
    atc_codes: list[str]
    drug_classes: list[str]
    mechanism_of_action: Optional[str]
    pharmacodynamics: Optional[str]
    indication: Optional[str]
    toxicity: Optional[str]

    # Physicochemical (Lipinski rule-of-5)
    molecular_weight: Optional[float]   # Da
    molecular_formula: Optional[str]
    logp: Optional[float]               # predicted octanol/water partition
    psa: Optional[float]                # topological polar surface area (Å²)
    hbd: Optional[int]                  # H-bond donors
    hba: Optional[int]                  # H-bond acceptors
    rotatable_bonds: Optional[int]
    rings: Optional[int]

    # Targets
    target_ids: list[str]     # UniProt IDs
    target_names: list[str]
    target_actions: list[str]  # inhibitor / agonist / antagonist / modulator
    target_organisms: list[str]

    # Known adverse effects (from approved labels)
    adverse_effects: list[str] = field(default_factory=list)
    contraindications: list[str] = field(default_factory=list)
    black_box_warnings: list[str] = field(default_factory=list)

    # Cross-references for mapping
    synonyms: list[str] = field(default_factory=list)
    inchi_key: Optional[str] = None
    cas_number: Optional[str] = None
    pubchem_cid: Optional[str] = None

    # Derived features
    lipinski_violations: Optional[int] = None
    lead_likeness_violations: Optional[int] = None
    is_approved: bool = False
    is_investigational: bool = False
    is_withdrawn: bool = False
    n_approved_indications: int = 0


@dataclass
class LipinskiAnalysis:
    """
    Lipinski Rule-of-Five analysis for oral bioavailability prediction.

    Rules:
      MW ≤ 500 Da
      logP ≤ 5
      HBD ≤ 5
      HBA ≤ 10

    Violation of >1 rule predicts poor absorption/permeation.
    Biologics are exempt from Lipinski rules.

    Veber rules (GI absorption):
      Rotatable bonds ≤ 10
      PSA ≤ 140 Å²
    """

    mw: Optional[float]
    logp: Optional[float]
    hbd: Optional[int]
    hba: Optional[int]
    psa: Optional[float]
    rotatable_bonds: Optional[int]

    @property
    def lipinski_violations(self) -> int:
        violations = 0
        if self.mw is not None and self.mw > 500:
            violations += 1
        if self.logp is not None and self.logp > 5:
            violations += 1
        if self.hbd is not None and self.hbd > 5:
            violations += 1
        if self.hba is not None and self.hba > 10:
            violations += 1
        return violations

    @property
    def veber_violations(self) -> int:
        violations = 0
        if self.rotatable_bonds is not None and self.rotatable_bonds > 10:
            violations += 1
        if self.psa is not None and self.psa > 140:
            violations += 1
        return violations

    @property
    def lead_likeness_violations(self) -> int:
        """Lead-likeness criteria (stricter than Lipinski)."""
        violations = 0
        if self.mw is not None and (self.mw < 200 or self.mw > 350):
            violations += 1
        if self.logp is not None and (self.logp < -1 or self.logp > 3.5):
            violations += 1
        if self.rotatable_bonds is not None and self.rotatable_bonds > 7:
            violations += 1
        return violations

    def to_dict(self) -> dict:
        return {
            "lipinski_violations": self.lipinski_violations,
            "veber_violations": self.veber_violations,
            "lead_likeness_violations": self.lead_likeness_violations,
            "passes_lipinski": self.lipinski_violations <= 1,
            "passes_veber": self.veber_violations == 0,
        }


# ─── XML loader ───────────────────────────────────────────────────────────────

class DrugBankXMLLoader:
    """
    Parses the DrugBank full XML download.

    The XML file is large (~1.5 GB uncompressed). We parse it incrementally
    using iterparse to avoid loading the whole tree into memory.
    """

    def __init__(self, xml_path: str):
        self.xml_path = Path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(
                f"DrugBank XML not found: {xml_path}\n"
                "Download from: https://www.drugbank.com/releases/latest"
            )

    def parse(self) -> list[DrugRecord]:
        """Parse all drug records from the XML file."""
        logger.info(f"Parsing DrugBank XML: {self.xml_path}")
        records = []
        context = ET.iterparse(str(self.xml_path), events=("start", "end"))

        for event, elem in context:
            if event == "end" and elem.tag == f"{{{DB_NS['db']}}}drug":
                record = self._parse_drug_element(elem)
                if record:
                    records.append(record)
                elem.clear()  # Free memory

        logger.info(f"Parsed {len(records):,} drug records")
        return records

    def _text(self, element: ET.Element, path: str) -> Optional[str]:
        node = element.find(path, DB_NS)
        return node.text if node is not None and node.text else None

    def _float(self, element: ET.Element, path: str) -> Optional[float]:
        val = self._text(element, path)
        try:
            return float(val) if val else None
        except (ValueError, TypeError):
            return None

    def _int(self, element: ET.Element, path: str) -> Optional[int]:
        val = self._text(element, path)
        try:
            return int(float(val)) if val else None
        except (ValueError, TypeError):
            return None

    def _list(self, element: ET.Element, path: str, tag: str) -> list[str]:
        container = element.find(path, DB_NS)
        if container is None:
            return []
        return [
            node.text.strip()
            for node in container.findall(f"db:{tag}", DB_NS)
            if node.text
        ]

    def _parse_drug_element(self, elem: ET.Element) -> Optional[DrugRecord]:
        drug_type = elem.get("type", "")
        drugbank_id = self._text(elem, "db:drugbank-id[@primary='true']")
        name = self._text(elem, "db:name")

        if not drugbank_id or not name:
            return None

        # Groups (approved / investigational / withdrawn / experimental)
        groups_elem = elem.find("db:groups", DB_NS)
        groups = []
        if groups_elem is not None:
            groups = [
                g.text.strip()
                for g in groups_elem.findall("db:group", DB_NS)
                if g.text
            ]

        # ATC codes
        atc_codes_elem = elem.find("db:atc-codes", DB_NS)
        atc_codes = []
        if atc_codes_elem is not None:
            atc_codes = [
                code.get("code", "")
                for code in atc_codes_elem.findall("db:atc-code", DB_NS)
            ]

        # Drug categories (class)
        cats_elem = elem.find("db:categories", DB_NS)
        drug_classes = []
        if cats_elem is not None:
            drug_classes = [
                cat.text.strip()
                for cat in cats_elem.findall(".//db:category", DB_NS)
                if cat.text
            ]

        # Targets
        targets_elem = elem.find("db:targets", DB_NS)
        target_ids, target_names, target_actions, target_organisms = [], [], [], []
        if targets_elem is not None:
            for target in targets_elem.findall("db:target", DB_NS):
                polypeptide = target.find(".//db:polypeptide", DB_NS)
                uniprot = (
                    polypeptide.get("id", "") if polypeptide is not None else ""
                )
                tname = self._text(target, "db:name")
                org = self._text(target, ".//db:organism")
                actions_elem = target.find("db:actions", DB_NS)
                actions = []
                if actions_elem is not None:
                    actions = [
                        a.text.strip()
                        for a in actions_elem.findall("db:action", DB_NS)
                        if a.text
                    ]

                target_ids.append(uniprot)
                target_names.append(tname or "")
                target_actions.extend(actions)
                target_organisms.append(org or "")

        # Physicochemical properties
        props: dict[str, Any] = {}
        calc_props = elem.find("db:calculated-properties", DB_NS)
        if calc_props is not None:
            for prop in calc_props.findall("db:property", DB_NS):
                kind = self._text(prop, "db:kind")
                value = self._text(prop, "db:value")
                if kind and value:
                    props[kind] = value

        mw = float(props.get("Molecular Weight", 0) or 0) or None
        logp = float(props.get("logP", 0) or 0) or None
        psa = float(props.get("Polar Surface Area (PSA)", 0) or 0) or None
        hbd = int(float(props.get("H Bond Donor Count", 0) or 0)) or None
        hba = int(float(props.get("H Bond Acceptor Count", 0) or 0)) or None
        rotatable = int(float(props.get("Rotatable Bond Count", 0) or 0)) or None
        rings = int(float(props.get("Number of Rings", 0) or 0)) or None
        inchi_key = props.get("InChIKey")
        formula = self._text(elem, "db:molecular-formula")

        # Adverse effects (from parsed drug labels)
        ae_elem = elem.find("db:adverse-reactions", DB_NS)
        adverse_effects = [ae_elem.text.strip()] if (ae_elem is not None and ae_elem.text) else []

        # Synonyms
        synonyms_elem = elem.find("db:synonyms", DB_NS)
        synonyms = []
        if synonyms_elem is not None:
            synonyms = [
                s.text.strip()
                for s in synonyms_elem.findall("db:synonym", DB_NS)
                if s.text
            ]

        # CAS number
        ext_ids = elem.find("db:external-identifiers", DB_NS)
        cas = None
        pubchem_cid = None
        if ext_ids is not None:
            for ext_id in ext_ids.findall("db:external-identifier", DB_NS):
                resource = self._text(ext_id, "db:resource")
                identifier = self._text(ext_id, "db:identifier")
                if resource == "CAS Registry Number":
                    cas = identifier
                elif resource == "PubChem Compound":
                    pubchem_cid = identifier

        # Lipinski analysis
        lipinski = LipinskiAnalysis(
            mw=mw, logp=logp, hbd=hbd, hba=hba,
            psa=psa, rotatable_bonds=rotatable
        )

        record = DrugRecord(
            drugbank_id=drugbank_id,
            name=name,
            drug_type=drug_type,
            groups=groups,
            state=self._text(elem, "db:state"),
            atc_codes=atc_codes,
            drug_classes=drug_classes,
            mechanism_of_action=self._text(elem, "db:mechanism-of-action"),
            pharmacodynamics=self._text(elem, "db:pharmacodynamics"),
            indication=self._text(elem, "db:indication"),
            toxicity=self._text(elem, "db:toxicity"),
            molecular_weight=mw,
            molecular_formula=formula,
            logp=logp,
            psa=psa,
            hbd=hbd,
            hba=hba,
            rotatable_bonds=rotatable,
            rings=rings,
            target_ids=target_ids,
            target_names=target_names,
            target_actions=list(set(target_actions)),
            target_organisms=target_organisms,
            adverse_effects=adverse_effects,
            synonyms=synonyms,
            inchi_key=inchi_key,
            cas_number=cas,
            pubchem_cid=pubchem_cid,
            is_approved="approved" in groups,
            is_investigational="investigational" in groups,
            is_withdrawn="withdrawn" in groups,
            lipinski_violations=lipinski.lipinski_violations,
            lead_likeness_violations=lipinski.lead_likeness_violations,
        )
        return record


# ─── Name → DrugBank ID mapper ────────────────────────────────────────────────

class DrugNameMapper:
    """
    Maps ClinicalTrials.gov intervention names to DrugBank IDs.

    ClinicalTrials.gov uses free-text intervention names (e.g. "atorvastatin",
    "ATORVASTATIN CALCIUM", "Lipitor", "CI-981"). DrugBank records names,
    synonyms, and brand names. We build a lookup table with fuzzy matching.
    """

    def __init__(self, drugs: list[DrugRecord]):
        self._build_index(drugs)

    def _build_index(self, drugs: list[DrugRecord]) -> None:
        """Build a name → DrugBank ID lookup dict."""
        self._exact: dict[str, str] = {}     # lowercase name → drugbank_id
        self._drugs: dict[str, DrugRecord] = {}  # drugbank_id → record

        for drug in drugs:
            did = drug.drugbank_id
            self._drugs[did] = drug

            # Index canonical name + all synonyms
            for name_variant in [drug.name] + drug.synonyms:
                key = name_variant.lower().strip()
                # Remove common salt descriptors for matching
                key_clean = re.sub(
                    r"\s*(hydrochloride|hcl|sodium|calcium|citrate|acetate|"
                    r"sulfate|maleate|tartrate|mesylate|phosphate|dihydrate)\s*$",
                    "",
                    key,
                    flags=re.IGNORECASE,
                )
                self._exact[key] = did
                self._exact[key_clean] = did

    def lookup(self, name: str) -> Optional[str]:
        """Return DrugBank ID for an intervention name, or None."""
        if not name:
            return None
        return self._exact.get(name.lower().strip())

    def lookup_many(self, names: list[str]) -> dict[str, Optional[str]]:
        """Map a list of names to DrugBank IDs."""
        return {name: self.lookup(name) for name in names}


# ─── PubChem fallback ─────────────────────────────────────────────────────────

class PubChemFetcher:
    """
    Fetches physicochemical properties from PubChem when DrugBank is
    unavailable or the compound is not yet in DrugBank.

    PubChem is entirely free and public — no license required.
    """

    PROPERTY_NAMES = [
        "MolecularFormula",
        "MolecularWeight",
        "XLogP",
        "TPSA",
        "HBondDonorCount",
        "HBondAcceptorCount",
        "RotatableBondCount",
        "RingCount",
        "HeavyAtomCount",
        "InChIKey",
    ]

    def __init__(self, cache_dir: str = ".cache/pubchem"):
        import diskcache
        self.cache = diskcache.Cache(cache_dir)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "trial-predictor/0.1"})

    def fetch_by_name(self, name: str) -> Optional[dict]:
        """Fetch properties for a compound by name."""
        cache_key = f"pubchem_name_{name.lower()}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        props = ",".join(self.PROPERTY_NAMES)
        url = (
            f"{PUBCHEM_API}/compound/name/{requests.utils.quote(name)}"
            f"/property/{props}/JSON"
        )
        try:
            resp = self.session.get(url, timeout=10)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            result = data["PropertyTable"]["Properties"][0]
            self.cache.set(cache_key, result, expire=86400 * 30)  # 30 days
            return result
        except Exception as e:
            logger.warning(f"PubChem lookup failed for '{name}': {e}")
            return None

    def fetch_by_cid(self, cid: str) -> Optional[dict]:
        """Fetch properties by PubChem CID."""
        cache_key = f"pubchem_cid_{cid}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        props = ",".join(self.PROPERTY_NAMES)
        url = f"{PUBCHEM_API}/compound/cid/{cid}/property/{props}/JSON"
        try:
            resp = self.session.get(url, timeout=10)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            result = data["PropertyTable"]["Properties"][0]
            self.cache.set(cache_key, result, expire=86400 * 30)
            return result
        except Exception as e:
            logger.warning(f"PubChem CID lookup failed for '{cid}': {e}")
            return None

    def to_drug_features(self, pubchem_data: dict) -> dict:
        """Convert PubChem property dict to our feature naming convention."""
        if not pubchem_data:
            return {}

        lipinski = LipinskiAnalysis(
            mw=pubchem_data.get("MolecularWeight"),
            logp=pubchem_data.get("XLogP"),
            hbd=pubchem_data.get("HBondDonorCount"),
            hba=pubchem_data.get("HBondAcceptorCount"),
            psa=pubchem_data.get("TPSA"),
            rotatable_bonds=pubchem_data.get("RotatableBondCount"),
        )
        return {
            "molecular_weight": pubchem_data.get("MolecularWeight"),
            "logp": pubchem_data.get("XLogP"),
            "tpsa": pubchem_data.get("TPSA"),
            "hbd": pubchem_data.get("HBondDonorCount"),
            "hba": pubchem_data.get("HBondAcceptorCount"),
            "rotatable_bonds": pubchem_data.get("RotatableBondCount"),
            "ring_count": pubchem_data.get("RingCount"),
            "heavy_atom_count": pubchem_data.get("HeavyAtomCount"),
            "inchi_key": pubchem_data.get("InChIKey"),
            "molecular_formula": pubchem_data.get("MolecularFormula"),
            **lipinski.to_dict(),
        }


# ─── DrugBank feature table builder ──────────────────────────────────────────

class DrugBankLoader:
    """
    High-level interface that:
      1. Loads DrugBank XML (if available) or falls back to PubChem
      2. Maps ClinicalTrials.gov intervention names to drug records
      3. Returns a feature DataFrame ready for the feature_builder pipeline
    """

    def __init__(
        self,
        xml_path: Optional[str] = None,
        cache_dir: str = ".cache",
    ):
        self.drugs: dict[str, DrugRecord] = {}
        self.mapper: Optional[DrugNameMapper] = None
        self.pubchem = PubChemFetcher(cache_dir=f"{cache_dir}/pubchem")

        if xml_path and Path(xml_path).exists():
            loader = DrugBankXMLLoader(xml_path)
            records = loader.parse()
            self.drugs = {r.drugbank_id: r for r in records}
            self.mapper = DrugNameMapper(records)
            logger.info(f"Loaded {len(self.drugs):,} DrugBank records")
        else:
            logger.warning(
                "DrugBank XML not provided or not found. "
                "Falling back to PubChem for physicochemical properties."
            )

    def get_compound_features(
        self, intervention_name: str
    ) -> dict[str, Any]:
        """
        Get compound features for a given intervention name.
        Tries DrugBank first, falls back to PubChem.
        """
        features: dict[str, Any] = {
            "intervention_name": intervention_name,
            "drugbank_id": None,
            "drug_type": None,
            "is_approved": None,
            "is_investigational": None,
            "n_atc_codes": None,
            "n_drug_classes": None,
            "n_targets": None,
            "n_inhibitor_targets": None,
            "n_agonist_targets": None,
            "has_black_box_warning": None,
            "lipinski_violations": None,
            "lead_likeness_violations": None,
            "molecular_weight": None,
            "logp": None,
            "tpsa": None,
            "hbd": None,
            "hba": None,
            "rotatable_bonds": None,
            "ring_count": None,
        }

        # Try DrugBank first
        if self.mapper:
            dbid = self.mapper.lookup(intervention_name)
            if dbid and dbid in self.drugs:
                drug = self.drugs[dbid]
                lipinski = LipinskiAnalysis(
                    mw=drug.molecular_weight,
                    logp=drug.logp,
                    hbd=drug.hbd,
                    hba=drug.hba,
                    psa=drug.psa,
                    rotatable_bonds=drug.rotatable_bonds,
                )
                features.update({
                    "drugbank_id": drug.drugbank_id,
                    "drug_type": drug.drug_type,
                    "is_approved": drug.is_approved,
                    "is_investigational": drug.is_investigational,
                    "n_atc_codes": len(drug.atc_codes),
                    "n_drug_classes": len(drug.drug_classes),
                    "n_targets": len(drug.target_ids),
                    "n_inhibitor_targets": sum(
                        1 for a in drug.target_actions
                        if "inhibitor" in a.lower()
                    ),
                    "n_agonist_targets": sum(
                        1 for a in drug.target_actions
                        if "agonist" in a.lower()
                    ),
                    "has_black_box_warning": len(drug.black_box_warnings) > 0,
                    "lipinski_violations": lipinski.lipinski_violations,
                    "lead_likeness_violations": lipinski.lead_likeness_violations,
                    "molecular_weight": drug.molecular_weight,
                    "logp": drug.logp,
                    "tpsa": drug.psa,
                    "hbd": drug.hbd,
                    "hba": drug.hba,
                    "rotatable_bonds": drug.rotatable_bonds,
                    "ring_count": drug.rings,
                })
                return features

        # Fallback: PubChem
        pubchem_data = self.pubchem.fetch_by_name(intervention_name)
        if pubchem_data:
            features.update(self.pubchem.to_drug_features(pubchem_data))

        return features

    def build_compound_feature_table(
        self, trials_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Build a compound feature table for all trials.

        For trials with multiple drug interventions, we take the most complex
        compound (most Lipinski violations, highest MW) as the primary drug,
        on the assumption that it drives the risk profile.

        Parameters
        ----------
        trials_df : DataFrame with 'nct_id' and 'intervention_names' columns
                    (intervention_names can be list or semicolon-separated string)

        Returns
        -------
        DataFrame indexed by nct_id with compound features
        """
        results = []
        for _, row in trials_df.iterrows():
            nct_id = row["nct_id"]
            names = row.get("intervention_names", [])
            if isinstance(names, str):
                names = [n.strip() for n in names.split(";") if n.strip()]
            if not names:
                results.append({"nct_id": nct_id})
                continue

            # Get features for all interventions
            all_features = [
                self.get_compound_features(name) for name in names[:5]
            ]

            # Select "primary" drug: prefer higher MW (biologics > small mol)
            primary = max(
                all_features,
                key=lambda f: f.get("molecular_weight") or 0,
            )
            primary["nct_id"] = nct_id
            primary["n_interventions"] = len(names)
            primary["has_combination"] = len(names) > 1
            results.append(primary)

        df = pd.DataFrame(results).set_index("nct_id")
        logger.info(
            f"Built compound features for {len(df):,} trials "
            f"({df['drugbank_id'].notna().sum():,} matched to DrugBank)"
        )
        return df


def lipinski_filter(df, mw_col="mw_daltons", logp_col="logp",
                    hbd_col="hba_donors", hba_col="hba_acceptors",
                    tpsa_col=None) -> tuple:
    """
    Apply Lipinski Rule of Five to filter drug-like compounds.
    Returns (filtered_df, rejection_report).

    Rules:
      - MW <= 500 Da
      - LogP <= 5
      - H-bond donors <= 5
      - H-bond acceptors <= 10
    """
    mask = (
        (df[mw_col] <= 500)
        & (df[logp_col] <= 5)
        & (df[hbd_col] <= 5)
        & (df[hba_col] <= 10)
    )
    filtered = df[mask].copy()

    report = {
        "n_input": len(df),
        "n_passed": len(filtered),
        "n_rejected": len(df) - len(filtered),
        "pass_rate": round(len(filtered) / max(len(df), 1), 3),
        "rejections_by_rule": {
            "mw_gt_500": int((df[mw_col] > 500).sum()),
            "logp_gt_5": int((df[logp_col] > 5).sum()),
            "hbd_gt_5":  int((df[hbd_col] > 5).sum()),
            "hba_gt_10": int((df[hba_col] > 10).sum()),
        },
    }
    return filtered, report
