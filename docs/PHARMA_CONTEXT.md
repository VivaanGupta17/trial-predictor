# Pharmaceutical Context

This document provides the pharmaceutical industry context that underpins the
design of TrialPredictor. Understanding why the model is built the way it is
requires understanding the drug development pipeline, how decisions are made,
and what "success" means in different contexts.

---

## 1. The Drug Development Pipeline

Drug development proceeds through a series of regulated stages before a new
medicine can reach patients. Each stage has distinct objectives, costs,
and success rates.

```
Discovery & Lead Optimization
        │
        ▼ ~3-6 years, $100-500M
Preclinical Development
  - In vitro: cell assays, mechanism validation
  - In vivo: animal efficacy + toxicology (GLP studies)
  - Pharmacokinetics: ADME profiling
  - Outcome: IND (Investigational New Drug) application
        │
        ▼ ~60% advance to Phase II
Phase I (First-in-Human)
  - 20-100 healthy volunteers (or patients for oncology)
  - Objective: Safety + tolerability; PK/PD profiling
  - Establish MTD, dose range, dosing frequency
  - Duration: 12-18 months, $10-30M
        │
        ▼ ~35-40% advance to Phase III
Phase II (Proof-of-Concept)
  - 100-500 patients with the target disease
  - Objective: Preliminary efficacy + dose-response
  - Often randomised controlled (placebo or active comparator)
  - First test of the clinical hypothesis
  - Duration: 2-3 years, $30-100M
        │
        ▼ ~55-65% advance to NDA/BLA (if Phase II succeeded)
Phase III (Pivotal Trials)
  - 1,000-10,000+ patients across multiple sites
  - Objective: Definitive efficacy + safety for regulatory submission
  - Must be randomised, controlled, often double-blind
  - Pre-specified primary endpoints (agreed with FDA)
  - Duration: 3-5 years, $100-500M
        │
        ▼ ~85% of submitted drugs approved
Regulatory Submission (NDA / BLA)
  - FDA review of the complete dataset
  - Advisory Committee meetings for controversial applications
  - PDUFA date: ~10-12 months standard review, 6 months priority
        │
        ▼
Approval + Market Launch
  - Phase IV post-marketing surveillance
  - Risk Evaluation and Mitigation Strategies (REMS)
  - Patent/exclusivity management
```

### Overall success rate: ~12-14% from Phase I to Approval

This low success rate is not random — it reflects fundamental challenges in
translating biological hypotheses to clinical benefit in heterogeneous patient
populations.

---

## 2. Why 90% of Drug Candidates Fail

### The three root problems

**1. Translation failure (preclinical → clinical)**  
Animal models do not reliably predict human responses. A compound that
dramatically reduces tumour volume in mice may have no effect in humans due to:
- Species differences in target expression, binding, or downstream signalling
- Different pharmacokinetics (human P450 metabolism differs significantly)
- Immune microenvironment differences (critical in oncology)
- Patient heterogeneity not captured in inbred animal models

**2. Insufficient efficacy (~55% of Phase III failures)**  
The most common failure mode. Often the drug "works" but not well enough:
- Effect size too small for statistical significance in Phase III sample sizes
- Responder subpopulation exists but wasn't identified in Phase II
- Wrong patient selection criteria (inclusion/exclusion)
- Wrong endpoint — surrogate markers didn't predict clinical benefit

**3. Unacceptable safety (~30% of failures)**  
Safety signals that were absent or manageable in Phase I emerge at higher doses
or longer durations:
- Organ toxicity (liver, kidney, heart) at therapeutic doses
- Drug-drug interactions in the polypharmacy patient population
- Rare but severe adverse events (DRESS syndrome, QT prolongation)
- Teratogenicity not detected in small trials

### Phase-specific failure patterns

| Phase | Primary failure driver | Secondary |
|---|---|---|
| Phase I → II | Safety / tolerability | PK: wrong exposure |
| Phase II → III | Insufficient efficacy signal | Trial design: underpowered |
| Phase III → NDA | Efficacy size + statistical significance | Safety at scale |

---

## 3. How Prediction Models Fit Into R&D Decision-Making

### The go/no-go decision problem

At multiple points in drug development, companies face binary decisions:
- **Phase II initiation**: Should we take this compound into Phase II?
- **Phase II continuation**: Should we proceed after interim analysis?
- **Phase III start**: Is the Phase II signal robust enough to invest $200M+?
- **Business development**: Should we in-license/acquire this asset?

These decisions are currently made by:
- Clinical teams (scientific assessment of data)
- Portfolio committees (strategic fit)
- Commercial teams (market opportunity)
- Finance (NPV analysis with subjective probability estimates)

The subjective probability estimates ("we think this has a 40% chance of success")
are often based on a handful of comparisons to historical analogues —
a process that ML can systematically improve.

### Where TrialPredictor adds value

**1. More precise probability estimates**  
Replace "expert judgment" with model-calibrated probabilities that integrate
dozens of features simultaneously and are grounded in thousands of historical trials.

**2. Early identification of likely failures**  
Identify trials with low predicted probability before Phase III investment.
A model that increases Phase II → III selection accuracy by 5pp can prevent
one unnecessary Phase III failure per 20 trials — saving $150-250M.

**3. Trial design optimisation**  
Feature importance analysis reveals which design choices are most predictive
of success. Teams can use this to improve their trial designs before initiation.

**4. Portfolio diversification**  
Quantify correlation between predicted failure modes across a portfolio.
Two trials that might both fail due to the same mechanism-of-action shouldn't
both be advanced; the portfolio simulator quantifies this risk.

**5. Competitive intelligence**  
Indication profiler identifies which TAs are crowded vs. underserved,
and which have historically better success rates.

---

## 4. Portfolio Optimisation and the eNPV Framework

### Expected Net Present Value (eNPV)

In pharmaceutical finance, every drug candidate is valued using eNPV:

```
eNPV = Σ_phases [-Cost_i × discount(t_i)] + P(approval) × NPV_commercial

Where:
  P(approval) = Π P(phase_i | phase_{i-1})  (product of phase transition probs)
  NPV_commercial = DCF of revenue stream if approved
  discount(t) = 1 / (1 + r)^t              (r = cost of capital, typically 10%)
```

A typical Phase III compound with:
- 60% P(Phase III success) × 85% P(approval) = 51% P(approval)
- $500M peak annual revenue
- 10-year exclusivity

...has a commercial NPV of ~$2B, giving eNPV ≈ 0.51 × $2B - $200M (costs) ≈ $820M.

### How prediction quality affects eNPV

If TrialPredictor improves Phase II → Phase III transition probability estimates
by just 0.05 AUROC (from 0.79 → 0.84), the portfolio optimization is able to
select assets with genuinely higher P(success), shifting the mean eNPV of the portfolio
upward by the analysis shown in the portfolio simulation outputs.

### Why the portfolio simulator matters

An AUROC improvement has no intrinsic dollar value. The value comes from *decisions*:
- Which 20 assets do you advance out of 80 Phase II candidates?
- How much do you bid for an in-licensing opportunity?

The portfolio simulator directly answers these questions by translating model output
to portfolio economics under uncertainty (bootstrapped simulations).

---

## 5. Regulatory Considerations

### TrialPredictor is a decision-support tool, not a clinical decision tool

This distinction has critical regulatory implications:
- **Decision-support tools** that aid internal R&D prioritisation are not FDA-regulated
  as medical devices.
- **Clinical decision tools** that influence treatment of individual patients are
  regulated under FDA's AI/ML guidance (21 CFR Part 11, proposed regulations).

TrialPredictor is explicitly designed for internal portfolio management — helping
pharma R&D teams decide which programmes to fund — not to make patient-level
treatment decisions.

### FDA's evolving position on AI/ML in drug development

The FDA has issued several guidance documents relevant to AI in pharma R&D:
- *Artificial Intelligence and Machine Learning in Software as a Medical Device* (2021)
- *Using Artificial Intelligence and Machine Learning in the Development of Drug
  and Biological Products* (2023)

Key principles from FDA guidance:
1. **Transparency**: AI systems used in IND/NDA submissions must be documented
   and interpretable. SHAP values satisfy this.
2. **Data quality**: Training data must be adequately described (addressed in DATA_SOURCES.md).
3. **Validation**: Models must be validated on data that is truly held-out and temporally
   separated from training (our temporal validation satisfies this).
4. **Human oversight**: Model predictions should augment, not replace, expert judgment.

### Using model outputs responsibly

- Always report calibrated probability intervals, not point estimates
- Include model uncertainty (MC Dropout std dev) in communications
- Report phase-specific and TA-specific performance (models work better in some areas)
- Re-validate periodically as regulatory environment evolves
- Never present model predictions as regulatory guarantees

---

## 6. Competitive Landscape of Clinical Trial Prediction

### Academic literature

Several published models have predicted clinical trial outcomes:

| Paper | Approach | AUROC | Notes |
|---|---|---|---|
| Lo et al. (2019) | Logistic regression, compound features | 0.70 | Phase II/III |
| Gayvert et al. (2016) | Machine learning, drug-target features | 0.72 | Phase II |
| Qi et al. (2019) | Deep learning, molecular graphs | 0.78 | Oncology only |
| Sun et al. (2022) | Multi-modal (text + tabular) | 0.81 | ClinicalBERT embeddings |
| **TrialPredictor** | XGBoost + portfolio simulation | **0.791** | General + business value |

### What makes TrialPredictor different

1. **Portfolio simulation**: No published model links ML predictions to pharmaceutical
   economics and portfolio decisions. This is the key differentiator.

2. **Sponsor features**: Few models use sponsor track record as a feature, despite it
   being one of the strongest predictors in our analysis.

3. **Calibration focus**: Most published work reports AUROC only. We treat calibration
   as a first-class objective, because uncalibrated probabilities are dangerous in
   financial modelling contexts.

4. **Failure mode analysis**: Clustering failure reasons and building separate analyses
   per failure mode goes beyond binary prediction to actionable insight.

5. **Survival models**: Predicting *when* trials complete, not just whether they succeed,
   is essential for portfolio planning but largely absent from the literature.

---

## 7. Limitations of Any Clinical Trial Prediction Model

These are fundamental limitations that cannot be solved with more data or better models:

1. **Unknown unknowns**: Clinical failures from safety signals that were never
   measured in preclinical work cannot be predicted from available data.

2. **Black swan biology**: Novel mechanisms (e.g., first PCSK9 inhibitor, first
   checkpoint inhibitor) have no historical comparators for base rate estimation.

3. **Regulatory drift**: FDA standards evolve. An endpoint type that was acceptable
   in 2010 (e.g., progression-free survival) may face higher scrutiny in 2024.

4. **Strategic information gap**: Many trial terminations are driven by internal
   commercial strategy that is never disclosed publicly. The model cannot learn
   from signals it cannot observe.

5. **Sample selection bias**: Only trials that reached the ClinicalTrials.gov
   registration stage are in our training data. Many earlier-stage decisions
   (which programme to take into Phase I at all) are unobserved.

These limitations motivate the calibration focus and the explicit uncertainty
quantification in TrialPredictor — a model that knows what it doesn't know is
more useful than one that presents false confidence.
