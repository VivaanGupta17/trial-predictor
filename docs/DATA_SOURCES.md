# Data Sources Documentation

This document describes every data source used in TrialPredictor, including
access instructions, schema details, data quality caveats, and how outcome
labels are derived.

---

## 1. ClinicalTrials.gov

**URL:** https://clinicaltrials.gov  
**Access:** Free, public — no registration required  
**Update frequency:** Near-real-time (trials updated by sponsors continuously)

### What it provides

ClinicalTrials.gov is the primary registry for clinical studies conducted in
the United States (and many international trials with US sites). As of 2024
it contains over 460,000 registered studies.

The key fields used by TrialPredictor:

| Field | Description | Notes |
|---|---|---|
| `NCTId` | Unique study identifier (e.g., NCT01234567) | Primary key |
| `Phase` | Clinical phase (Phase 1/2/3/4) | Free text; normalised by us |
| `OverallStatus` | Completed / Terminated / Withdrawn / Recruiting | Primary label source |
| `StartDate` | Date first participant enrolled | Used for temporal features |
| `PrimaryCompletionDate` | Date primary outcome data collected | For duration calculation |
| `Enrollment` | Actual or anticipated participant count | Imputed when missing |
| `WhyStopped` | Free-text reason for termination | Used for failure mode classification |
| `HasResults` | Boolean: results section present | Key for success labelling |
| `LeadSponsor` | Primary responsible party | For sponsor features |
| `InterventionName` | Drug/biologic name | For DrugBank mapping |
| `Condition` | Disease/indication being studied | For TA classification |
| `PrimaryOutcome` | Primary endpoint measure | For endpoint type features |
| `DesignAllocation` | Randomized / Non-randomized | Trial design feature |
| `Masking` | Double/Single/None | Trial design feature |
| `NumberArms` | Number of trial arms | Trial design feature |

### API access

The v2 API supports paginated JSON responses:

```
GET https://clinicaltrials.gov/api/v2/studies?format=json&pageSize=100
```

Rate limiting: Approximately 3–5 requests/second before throttling.  
See `src/data/clinicaltrials_fetcher.py` for the rate-limited client.

### Known data quality issues

1. **Missing results**: ~40% of completed trials never post results to ClinicalTrials.gov,
   despite being legally required to do so for most industry-sponsored studies.
   This introduces survivorship bias in our outcome labels.

2. **Phase classification inconsistency**: Phase "2/3" trials (adaptive designs)
   are inconsistently classified. We normalise these to numeric phase = 2.5.

3. **Enrollment imprecision**: Enrolled counts may be "anticipated" rather than actual
   for trials that completed before 2017 (when results reporting became mandatory).

4. **International trials**: ClinicalTrials.gov contains many non-US trials since 2007.
   Regulatory differences (EMA vs. FDA) may affect outcome definitions.

---

## 2. AACT Database (Aggregate Analysis of ClinicalTrials.gov)

**URL:** https://aact.ctti-clinicaltrials.org  
**Access:** Free with registration (academic + commercial)  
**Update frequency:** Monthly snapshot downloads; daily incremental via connection

### What it provides

AACT normalises ClinicalTrials.gov XML data into a fully relational PostgreSQL
database with 50+ tables. It is the preferred source for bulk analysis.

### Key tables used

| Table | Description |
|---|---|
| `studies` | One row per study — primary metadata |
| `sponsors` | Lead and collaborating sponsors |
| `conditions` | Disease/condition MeSH terms |
| `interventions` | Drug names, types |
| `design_outcomes` | Primary and secondary endpoints |
| `outcomes` | Published outcome measure results |
| `outcome_analyses` | Statistical results (p-values, effect sizes) |
| `reported_events` | Adverse event counts by type |
| `facilities` | Site locations |

### Schema reference

Full schema with field descriptions:  
https://aact.ctti-clinicaltrials.org/data_dictionary

### Connection

```python
import psycopg2
conn = psycopg2.connect(
    host="aact-db.ctti-clinicaltrials.org",
    database="aact",
    user="your_username",
    password="your_password",
    port=5432,
)
```

Register at: https://aact.ctti-clinicaltrials.org/users/sign_up

---

## 3. DrugBank

**URL:** https://www.drugbank.com  
**Access:** Academic download license (free for non-commercial); API costs money  
**Update frequency:** Quarterly XML snapshots + continuous API updates

### What it provides

DrugBank is the most comprehensive structured drug database, covering:
- ~14,000 drug entries (small molecules + biologics)
- Physicochemical properties (MW, logP, PSA, HBD, HBA)
- Pharmacological data (mechanism, targets, enzymes)
- Drug-drug interactions
- Approved indications and toxicity information

### How to access

1. Register at https://www.drugbank.com/releases/latest
2. Apply for academic license (typically approved within 48h)
3. Download `drugbank_all_full_database.xml.zip` (~1.5GB compressed)
4. Set `xml_path` in `configs/trial_config.yaml`

### IMPORTANT: Licensing

DrugBank data is **proprietary**. You must:
- Hold an active academic license for non-commercial research
- Never commit the XML file to a public repository
- Add `data/drugbank/` and `drugbank_*.xml` to `.gitignore`
- Obtain a commercial license before using in industry settings

The `.gitignore` in this repository already excludes DrugBank files.

### Fields used

| Field | Description |
|---|---|
| `molecular_weight` | Daltons |
| `logP` | Octanol-water partition coefficient |
| `PSA` | Polar surface area (Å²) |
| `HBD` | Hydrogen bond donor count |
| `HBA` | Hydrogen bond acceptor count |
| `rotatable_bonds` | Rotatable bond count |
| `atc_codes` | WHO ATC drug class codes |
| `drug_type` | small molecule / biologic / vaccine |
| `groups` | approved / investigational / withdrawn |
| `targets` | UniProt IDs + action type |
| `mechanism_of_action` | Free text mechanism description |

---

## 4. PubChem (Fallback for Compound Properties)

**URL:** https://pubchem.ncbi.nlm.nih.gov  
**Access:** Completely free, public  
**Update frequency:** Real-time

PubChem is used as a fallback when DrugBank data is unavailable (e.g., novel
investigational compounds not yet in DrugBank, or when operating without a
DrugBank license).

### Properties retrieved

- MolecularFormula, MolecularWeight
- XLogP (computed logP)
- TPSA (topological polar surface area)
- HBondDonorCount, HBondAcceptorCount
- RotatableBondCount, RingCount
- InChIKey (for deduplication)

### API example

```
GET https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/atorvastatin/property/MolecularWeight,XLogP/JSON
```

---

## 5. FDA Drug Labels (DailyMed)

**URL:** https://dailymed.nlm.nih.gov/dailymed/  
**Access:** Free, public  
**Update frequency:** Continuous

FDA-approved product labels contain structured efficacy, safety, and indication
information. Used for:
- Black box warning identification
- Known adverse effect profiles
- Approved indication history (to compute "mechanism validation" features)

---

## Outcome Label Derivation

The most critical and difficult data question in TrialPredictor: **What counts as success?**

ClinicalTrials.gov has no single "success" field. We derive binary labels using the following hierarchy:

### Labelling decision tree

```
OVERALL_STATUS = ?
│
├── Completed + HasResults = True
│     └── LABEL = 1 (SUCCESS), confidence = 0.80
│         Note: Completion with results is our best proxy for "worked well enough
│         to report". The drug may not have been approved, but it met its
│         primary endpoint or was assessed as clinically meaningful.
│
├── Completed + HasResults = False
│     └── LABEL = None (DROP), confidence = 0.0
│         Note: These are ambiguous — old trials that predate results reporting
│         requirements. We drop them to avoid noisy labels.
│
├── Terminated
│     ├── WhyStopped contains safety/toxicity keywords
│     │     └── LABEL = 0 (FAILURE), confidence = 0.95
│     ├── WhyStopped contains efficacy/futility keywords
│     │     └── LABEL = 0 (FAILURE), confidence = 0.90
│     ├── WhyStopped contains enrollment/accrual keywords
│     │     └── LABEL = 0 (FAILURE), confidence = 0.75
│     └── WhyStopped other / missing
│           └── LABEL = 0 (FAILURE), confidence = 0.65
│
└── Withdrawn
      └── LABEL = 0 (FAILURE), confidence = 0.55
          Note: Many withdrawals occur before enrollment begins;
          these represent commercial/strategic abandonment.
```

### Limitations of this labelling scheme

1. **"Success" ≠ regulatory approval**: A trial that "completed" may have demonstrated
   statistically significant but clinically meaningless efficacy, and the sponsor may
   have abandoned the programme anyway. We cannot distinguish these cases without
   FDA approval records (which we do not link to trials systematically).

2. **Publication bias**: Industry-sponsored trials with negative results are less likely
   to post results. This means "Completed + no results" is likely enriched for failures,
   and we drop these rather than label them, losing signal.

3. **Dose-finding Phase I/II trials**: Many Phase I trials are designed to establish
   MTD (maximum tolerated dose) and are never intended to "succeed" in the efficacy
   sense. Phase-specific models handle this partially.

4. **Time lag**: Trial results may be posted years after completion. A trial completed
   in 2020 may not have results posted until 2023. Training on such trials requires
   careful temporal cutoff handling.

5. **Sponsorship changes**: If a sponsor acquires or out-licenses a programme mid-trial,
   the outcome may be attributed to the acquiring company's strategy, not the molecule's merit.

### Future improvements

- Link to FDA approval database by indication + active ingredient
- Use Natural Language Processing on results sections to extract efficacy signals
- Incorporate analyst opinion (pipeline databases like Citeline)
- Use outcome measures (p-values from `outcome_analyses` table) for higher-confidence labels

---

## Data Flow Summary

```
ClinicalTrials.gov API / AACT DB
           │
           ▼
  clinicaltrials_fetcher.py  ──── raw trial metadata
           │
           ├──▶ DrugBank XML / PubChem API
           │           │
           │           ▼
           │    drugbank_loader.py ──── compound features
           │
           ▼
    feature_builder.py ──── engineered feature matrix
           │
           ▼
    data/processed/features.parquet  (for model training)
    data/processed/labels.parquet    (outcome labels with confidence)
```
