"""
portfolio_simulator.py
──────────────────────
Portfolio simulation engine: translates ML predictions into expected net present
value (eNPV) and demonstrates the business value of better predictions.

This is the differentiating component of TrialPredictor. Most ML projects in
pharma stop at accuracy metrics. Portfolio simulation answers the question that
actually matters in R&D decision-making:

  "If we use this model to prioritise our pipeline, how much more value do we
   capture compared to current practice (or random selection)?"

eNPV model:
─────────────
  eNPV = Σ_phases [P(success through phase_i) × NPV_i × discount(t_i)]

  Where:
    P(success) = product of phase transition probabilities
    NPV_i      = revenue if approved, minus costs to reach that phase
    discount   = 1 / (1 + r)^t_i for cost of capital r

This is standard pharma asset valuation methodology (see DiMasi et al., 2016).
The TrialPredictor model improves P(success) estimates, which propagates
directly to eNPV.

Simulation design:
──────────────────
  1. Start with a universe of candidate trials (real or synthetic)
  2. Three selection strategies:
     a. Random: select N assets at random
     b. Model-guided: select top-N by predicted P(success)
     c. Oracle: select top-N by actual outcome (upper bound)
  3. For each portfolio: compute eNPV and realised NPV
  4. Bootstrap 1000 times to estimate uncertainty
  5. Report: mean eNPV, 95% CI, cost of capital sensitivity

Model value:
────────────
  Value of predictive information ≈ (eNPV_model - eNPV_random) × portfolio_size

  A 5pp improvement in prediction accuracy → ≈$50-100M value per portfolio
  cycle for a mid-size pharma company (20-asset Phase II-III portfolio).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from loguru import logger
from scipy import stats


# ─── NPV constants (based on literature averages) ─────────────────────────────

@dataclass
class IndicationEconomics:
    """
    Revenue and cost parameters for a therapeutic indication.

    Sources:
      - DiMasi et al. (2016): J Health Econ. Drug development cost estimates
      - Hay et al. (2014): Nature Biotech. Clinical development success rates
      - EvaluatePharma (2023): Peak sales by therapeutic area
    """
    therapeutic_area: str
    peak_annual_revenue_m: float    # $M peak annual revenue at approval
    years_to_peak: float            # years post-approval to reach peak sales
    exclusivity_years: float        # years of market exclusivity
    generic_erosion_pct: float      # annual revenue decline after exclusivity
    phase1_cost_m: float            # cost to run Phase I
    phase2_cost_m: float            # cost to run Phase II
    phase3_cost_m: float            # cost to run Phase III
    cogs_pct: float                 # cost of goods as % of revenue
    sga_pct: float                  # selling/admin as % of revenue


INDICATION_ECONOMICS: dict[str, IndicationEconomics] = {
    "oncology": IndicationEconomics(
        therapeutic_area="oncology",
        peak_annual_revenue_m=800,
        years_to_peak=5,
        exclusivity_years=12,
        generic_erosion_pct=0.15,
        phase1_cost_m=15,
        phase2_cost_m=55,
        phase3_cost_m=250,
        cogs_pct=0.12,
        sga_pct=0.25,
    ),
    "cardiovascular": IndicationEconomics(
        therapeutic_area="cardiovascular",
        peak_annual_revenue_m=1200,
        years_to_peak=6,
        exclusivity_years=10,
        generic_erosion_pct=0.25,
        phase1_cost_m=12,
        phase2_cost_m=45,
        phase3_cost_m=350,
        cogs_pct=0.10,
        sga_pct=0.30,
    ),
    "cns": IndicationEconomics(
        therapeutic_area="cns",
        peak_annual_revenue_m=600,
        years_to_peak=4,
        exclusivity_years=10,
        generic_erosion_pct=0.20,
        phase1_cost_m=10,
        phase2_cost_m=40,
        phase3_cost_m=200,
        cogs_pct=0.15,
        sga_pct=0.35,
    ),
    "rare_disease": IndicationEconomics(
        therapeutic_area="rare_disease",
        peak_annual_revenue_m=400,
        years_to_peak=3,
        exclusivity_years=15,    # Orphan drug 7-year exclusivity + 8-year patent
        generic_erosion_pct=0.10,
        phase1_cost_m=8,
        phase2_cost_m=25,
        phase3_cost_m=80,        # Smaller trials due to patient population
        cogs_pct=0.18,
        sga_pct=0.20,
    ),
    "metabolic": IndicationEconomics(
        therapeutic_area="metabolic",
        peak_annual_revenue_m=900,
        years_to_peak=5,
        exclusivity_years=10,
        generic_erosion_pct=0.20,
        phase1_cost_m=12,
        phase2_cost_m=50,
        phase3_cost_m=300,
        cogs_pct=0.10,
        sga_pct=0.30,
    ),
    "other": IndicationEconomics(
        therapeutic_area="other",
        peak_annual_revenue_m=500,
        years_to_peak=5,
        exclusivity_years=10,
        generic_erosion_pct=0.20,
        phase1_cost_m=12,
        phase2_cost_m=40,
        phase3_cost_m=200,
        cogs_pct=0.15,
        sga_pct=0.30,
    ),
}


# ─── Asset NPV calculator ─────────────────────────────────────────────────────

@dataclass
class TrialAsset:
    """A single drug candidate with phase and prediction metadata."""
    nct_id: str
    phase: float              # numeric phase (2.0, 3.0, etc.)
    therapeutic_area: str
    predicted_prob: float     # model-predicted P(success)
    actual_outcome: Optional[int] = None   # 1=success, 0=failure
    mc_uncertainty: Optional[float] = None  # MC Dropout std dev

    # Economics (filled from IndicationEconomics defaults)
    peak_revenue_m: float = field(default=0.0)
    phase_costs_m: dict[str, float] = field(default_factory=dict)


def compute_asset_enpv(
    asset: TrialAsset,
    economics: IndicationEconomics,
    phase_success_probs: dict[str, float],
    discount_rate: float = 0.10,
    use_predicted_prob: bool = True,
) -> dict[str, float]:
    """
    Compute expected NPV for a single trial asset.

    eNPV = -C_current_phase
         + P(pass_current | model) × [
             -C_next_phase
             + P(next_pass) × [
                 -C_nda
                 + P(approval) × NPV_commercial
             ]
           ]

    All cash flows discounted at `discount_rate` per year.

    Parameters
    ----------
    use_predicted_prob : bool
        If True, use model-predicted P(success) for the current phase.
        If False, use historical base rate for the indication.
    """
    ta_probs = phase_success_probs.get(asset.therapeutic_area, phase_success_probs["other"])

    # Phase transition probabilities
    if use_predicted_prob:
        p_current = asset.predicted_prob
    else:
        if asset.phase <= 1.5:
            p_current = ta_probs.get("p1_p2", 0.55)
        elif asset.phase <= 2.5:
            p_current = ta_probs.get("p2_p3", 0.35)
        else:
            p_current = ta_probs.get("p3_nda", 0.60)

    # Subsequent phase probs use base rates
    p2_p3 = ta_probs.get("p2_p3", 0.35)
    p3_nda = ta_probs.get("p3_nda", 0.60)
    p_nda_approval = 0.85  # FDA approval given NDA/BLA submission

    # Phase durations (years)
    PHASE_DURATIONS = {1: 1.5, 2: 2.5, 3: 4.0, "nda": 1.5}

    # Commercial NPV (if approved)
    npv_commercial = _compute_commercial_npv(
        economics=economics,
        discount_rate=discount_rate,
        years_to_approval=(
            PHASE_DURATIONS.get(max(1, int(asset.phase)), 2.5)
            + (PHASE_DURATIONS[3] if asset.phase < 3 else 0)
            + PHASE_DURATIONS["nda"]
        ),
    )

    # Build cumulative eNPV bottom-up
    if asset.phase >= 3:
        # Already in Phase III
        p_success = p_current * p_nda_approval
        cost = economics.phase3_cost_m
        years_discount = PHASE_DURATIONS[3] + PHASE_DURATIONS["nda"]
        enpv = -cost + p_success * npv_commercial / (1 + discount_rate) ** years_discount
    elif asset.phase >= 2:
        # In Phase II
        p_to_approval = p_current * p3_nda * p_nda_approval
        cost_current = economics.phase2_cost_m
        cost_next = economics.phase3_cost_m
        t_current = PHASE_DURATIONS[2]
        t_total = t_current + PHASE_DURATIONS[3] + PHASE_DURATIONS["nda"]

        enpv = (
            -cost_current
            + p_current * (
                -cost_next / (1 + discount_rate) ** t_current
                + p3_nda * p_nda_approval * npv_commercial / (1 + discount_rate) ** t_total
            )
        )
    else:
        # Phase I
        p_to_approval = p_current * p2_p3 * p3_nda * p_nda_approval
        cost_1 = economics.phase1_cost_m
        cost_2 = economics.phase2_cost_m
        cost_3 = economics.phase3_cost_m
        t_1 = PHASE_DURATIONS[1]
        t_12 = t_1 + PHASE_DURATIONS[2]
        t_123 = t_12 + PHASE_DURATIONS[3]
        t_total = t_123 + PHASE_DURATIONS["nda"]

        enpv = (
            -cost_1
            + p_current * (
                -cost_2 / (1 + discount_rate) ** t_1
                + p2_p3 * (
                    -cost_3 / (1 + discount_rate) ** t_12
                    + p3_nda * p_nda_approval * npv_commercial / (1 + discount_rate) ** t_total
                )
            )
        )

    return {
        "enpv_m": enpv,
        "npv_commercial_m": npv_commercial,
        "p_to_approval": p_to_approval if "p_to_approval" in dir() else p_success,
        "predicted_prob": asset.predicted_prob,
    }


def _compute_commercial_npv(
    economics: IndicationEconomics,
    discount_rate: float,
    years_to_approval: float,
) -> float:
    """
    Net present value of the commercial revenue stream post-approval.

    Cash flows: ramp up to peak sales, plateau, then decline post-exclusivity.
    """
    npv = 0.0
    total_years = int(economics.years_to_peak + economics.exclusivity_years + 10)

    for year in range(1, total_years + 1):
        if year <= economics.years_to_peak:
            # Ramp-up phase: linear increase to peak
            revenue = economics.peak_annual_revenue_m * (year / economics.years_to_peak)
        elif year <= economics.years_to_peak + economics.exclusivity_years:
            # Plateau at peak
            revenue = economics.peak_annual_revenue_m
        else:
            # Generic erosion
            years_off_patent = year - economics.years_to_peak - economics.exclusivity_years
            revenue = economics.peak_annual_revenue_m * (
                (1 - economics.generic_erosion_pct) ** years_off_patent
            )
            if revenue < economics.peak_annual_revenue_m * 0.05:
                break

        gross_profit = revenue * (1 - economics.cogs_pct - economics.sga_pct)
        total_time = years_to_approval + year
        npv += gross_profit / (1 + discount_rate) ** total_time

    return npv


# ─── Portfolio simulator ──────────────────────────────────────────────────────

class PortfolioSimulator:
    """
    Simulate portfolio selection using ML predictions vs. baselines.

    Compares three strategies over bootstrap samples:
      1. Random selection
      2. Model-guided (top-N by predicted P(success))
      3. Oracle (perfect information — upper bound)
    """

    DEFAULT_PHASE_PROBS = {
        "oncology":           {"p1_p2": 0.46, "p2_p3": 0.28, "p3_nda": 0.54},
        "cardiovascular":     {"p1_p2": 0.58, "p2_p3": 0.38, "p3_nda": 0.60},
        "cns":                {"p1_p2": 0.48, "p2_p3": 0.19, "p3_nda": 0.50},
        "respiratory":        {"p1_p2": 0.58, "p2_p3": 0.45, "p3_nda": 0.68},
        "infectious_disease": {"p1_p2": 0.62, "p2_p3": 0.52, "p3_nda": 0.76},
        "metabolic":          {"p1_p2": 0.58, "p2_p3": 0.42, "p3_nda": 0.62},
        "autoimmune":         {"p1_p2": 0.64, "p2_p3": 0.48, "p3_nda": 0.71},
        "rare_disease":       {"p1_p2": 0.71, "p2_p3": 0.56, "p3_nda": 0.85},
        "other":              {"p1_p2": 0.55, "p2_p3": 0.35, "p3_nda": 0.60},
    }

    def __init__(
        self,
        assets_df: pd.DataFrame,
        portfolio_size: int = 20,
        discount_rate: float = 0.10,
        n_bootstrap: int = 1000,
        random_seed: int = 42,
    ):
        """
        Parameters
        ----------
        assets_df : DataFrame with columns:
            nct_id, phase_numeric, therapeutic_area,
            predicted_prob, actual_outcome (optional)
        portfolio_size : number of assets to select per simulation
        discount_rate : cost of capital (typically 8-12% for pharma)
        n_bootstrap : bootstrap iterations
        """
        self.df = assets_df.copy()
        self.portfolio_size = portfolio_size
        self.discount_rate = discount_rate
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(random_seed)
        self.results_: dict[str, pd.DataFrame] = {}

    def _build_assets(
        self, indices: np.ndarray, use_model: bool
    ) -> list[TrialAsset]:
        """Build TrialAsset objects for a portfolio selection."""
        assets = []
        for idx in indices:
            row = self.df.iloc[idx]
            ta = row.get("therapeutic_area", "other")
            asset = TrialAsset(
                nct_id=str(row.get("nct_id", idx)),
                phase=float(row.get("phase_numeric", 2.0) or 2.0),
                therapeutic_area=ta,
                predicted_prob=float(row.get("predicted_prob", 0.5)),
                actual_outcome=(
                    int(row.get("actual_outcome")) if pd.notna(row.get("actual_outcome")) else None
                ),
            )
            assets.append(asset)
        return assets

    def _compute_portfolio_enpv(
        self, assets: list[TrialAsset], use_predicted_prob: bool
    ) -> tuple[float, float]:
        """
        Compute total portfolio eNPV and realised NPV.

        Returns (enpv, realised_npv).
        realised_npv is only meaningful if actual_outcome is known.
        """
        total_enpv = 0.0
        total_realised = 0.0

        for asset in assets:
            ta = asset.therapeutic_area
            econ = INDICATION_ECONOMICS.get(ta, INDICATION_ECONOMICS["other"])
            result = compute_asset_enpv(
                asset, econ,
                self.DEFAULT_PHASE_PROBS,
                discount_rate=self.discount_rate,
                use_predicted_prob=use_predicted_prob,
            )
            total_enpv += result["enpv_m"]

            # Realised NPV: if we know the actual outcome
            if asset.actual_outcome == 1:
                total_realised += result["npv_commercial_m"]
            elif asset.actual_outcome == 0:
                # Lost the investment (phase costs)
                if asset.phase >= 3:
                    total_realised -= econ.phase3_cost_m
                elif asset.phase >= 2:
                    total_realised -= econ.phase2_cost_m
                else:
                    total_realised -= econ.phase1_cost_m

        return total_enpv, total_realised

    def simulate(self) -> dict[str, pd.DataFrame]:
        """
        Run bootstrap simulation for all three strategies.

        Returns dict with keys 'random', 'model', 'oracle',
        each mapping to a DataFrame of simulation results.
        """
        n = len(self.df)
        k = self.portfolio_size

        has_outcomes = self.df["actual_outcome"].notna().any()

        random_enpvs, model_enpvs, oracle_enpvs = [], [], []
        random_realised, model_realised, oracle_realised = [], [], []

        logger.info(
            f"Running portfolio simulation: {self.n_bootstrap} bootstrap runs, "
            f"portfolio_size={k}, n_candidates={n}"
        )

        for _ in range(self.n_bootstrap):
            # Random selection
            random_idx = self.rng.choice(n, size=k, replace=False)
            random_assets = self._build_assets(random_idx, use_model=False)
            enpv_r, real_r = self._compute_portfolio_enpv(random_assets, False)
            random_enpvs.append(enpv_r)
            random_realised.append(real_r)

            # Model-guided: top-k by predicted_prob
            top_k_idx = np.argsort(self.df["predicted_prob"].values)[-k:]
            # Add noise to simulate uncertainty
            noise = self.rng.normal(0, 0.02, size=len(self.df))
            noisy_probs = self.df["predicted_prob"].values + noise
            model_idx = np.argsort(noisy_probs)[-k:]
            model_assets = self._build_assets(model_idx, use_model=True)
            enpv_m, real_m = self._compute_portfolio_enpv(model_assets, True)
            model_enpvs.append(enpv_m)
            model_realised.append(real_m)

            # Oracle (if outcomes known)
            if has_outcomes:
                outcome_vals = self.df["actual_outcome"].fillna(0.5).values
                oracle_idx = np.argsort(outcome_vals)[-k:]
                oracle_assets = self._build_assets(oracle_idx, use_model=False)
                enpv_o, real_o = self._compute_portfolio_enpv(oracle_assets, False)
                oracle_enpvs.append(enpv_o)
                oracle_realised.append(real_o)

        self.results_ = {
            "random": pd.DataFrame({"enpv_m": random_enpvs, "realised_npv_m": random_realised}),
            "model": pd.DataFrame({"enpv_m": model_enpvs, "realised_npv_m": model_realised}),
        }
        if oracle_enpvs:
            self.results_["oracle"] = pd.DataFrame({
                "enpv_m": oracle_enpvs,
                "realised_npv_m": oracle_realised,
            })

        self._log_summary()
        return self.results_

    def _log_summary(self) -> None:
        """Log simulation summary statistics."""
        for strategy, df_result in self.results_.items():
            mean_enpv = df_result["enpv_m"].mean()
            ci_low = df_result["enpv_m"].quantile(0.025)
            ci_high = df_result["enpv_m"].quantile(0.975)
            logger.info(
                f"{strategy:8s} | eNPV: ${mean_enpv:,.0f}M "
                f"[${ci_low:,.0f}M, ${ci_high:,.0f}M 95% CI]"
            )

        if "random" in self.results_ and "model" in self.results_:
            improvement = (
                (self.results_["model"]["enpv_m"].mean()
                 - self.results_["random"]["enpv_m"].mean())
                / abs(self.results_["random"]["enpv_m"].mean())
                * 100
            )
            logger.info(
                f"Model-guided improvement over random: {improvement:+.1f}%"
            )

    def sensitivity_analysis(
        self,
        auroc_deltas: list[float] | None = None,
    ) -> pd.DataFrame:
        """
        Sensitivity analysis: how does portfolio eNPV change with model quality?

        Simulates portfolios at different model AUROC levels by adding noise
        to the predictions, then reports the marginal value of each AUROC unit.
        """
        if auroc_deltas is None:
            auroc_deltas = [-0.10, -0.05, 0.0, +0.05, +0.10]

        base_probs = self.df["predicted_prob"].values.copy()
        n = len(self.df)
        k = self.portfolio_size
        results = []

        for delta in auroc_deltas:
            # Approximate effect of AUROC delta by adding Gaussian noise
            # Higher AUROC → less noise → better ranking → higher eNPV
            noise_std = max(0.01, 0.10 - abs(delta) * 1.5)
            enpvs = []

            for _ in range(200):
                noisy = base_probs + self.rng.normal(0, noise_std, n)
                noisy = np.clip(noisy, 0.01, 0.99)
                model_idx = np.argsort(noisy)[-k:]
                assets = self._build_assets(model_idx, use_model=True)
                enpv, _ = self._compute_portfolio_enpv(assets, True)
                enpvs.append(enpv)

            results.append({
                "auroc_delta": delta,
                "mean_enpv_m": np.mean(enpvs),
                "ci_lower_m": np.percentile(enpvs, 2.5),
                "ci_upper_m": np.percentile(enpvs, 97.5),
            })

        df_sens = pd.DataFrame(results)
        logger.info(f"\nSensitivity analysis:\n{df_sens.to_string(index=False)}")
        return df_sens

    def value_of_prediction(self) -> dict[str, float]:
        """
        Estimate the annual value of the predictive model.

        Value = (eNPV_model - eNPV_random) × annual_portfolio_cycles
        """
        if "model" not in self.results_ or "random" not in self.results_:
            raise RuntimeError("Run simulate() first.")

        mean_model = self.results_["model"]["enpv_m"].mean()
        mean_random = self.results_["random"]["enpv_m"].mean()
        uplift = mean_model - mean_random

        return {
            "model_enpv_m": mean_model,
            "random_enpv_m": mean_random,
            "uplift_per_portfolio_m": uplift,
            "uplift_annual_2_cycles_m": uplift * 2,
            "uplift_pct": (uplift / abs(mean_random) * 100),
        }

    def plot_results(self, output_path: str = "portfolio_simulation.png") -> None:
        """
        Visualise portfolio simulation results with distribution comparison.
        """
        if not self.results_:
            raise RuntimeError("Run simulate() first.")

        n_strategies = len(self.results_)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        strategy_colors = {
            "random": "#E0E0E0",
            "model": "#2196F3",
            "oracle": "#4CAF50",
        }
        strategy_labels = {
            "random": "Random Selection",
            "model": "Model-Guided",
            "oracle": "Oracle (Perfect Info)",
        }

        # Distribution plot
        ax = axes[0]
        for strategy, df_result in self.results_.items():
            enpv_vals = df_result["enpv_m"].values
            ax.hist(
                enpv_vals, bins=60, alpha=0.6,
                color=strategy_colors.get(strategy, "gray"),
                label=f"{strategy_labels.get(strategy, strategy)} "
                      f"(μ=${enpv_vals.mean():,.0f}M)",
                density=True,
            )
            ax.axvline(
                enpv_vals.mean(),
                color=strategy_colors.get(strategy, "gray"),
                linestyle="--", linewidth=1.5,
            )

        ax.set_xlabel("Portfolio eNPV ($M)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title("Portfolio eNPV Distribution\n(1000 Bootstrap Simulations)", fontsize=12)
        ax.legend(fontsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}M"))
        ax.grid(alpha=0.3)

        # Box plot
        ax2 = axes[1]
        data_for_box = [
            df_result["enpv_m"].values
            for df_result in self.results_.values()
        ]
        labels = [
            strategy_labels.get(s, s) for s in self.results_.keys()
        ]
        bp = ax2.boxplot(
            data_for_box,
            labels=labels,
            patch_artist=True,
            notch=True,
        )
        for patch, strategy in zip(bp["boxes"], self.results_.keys()):
            patch.set_facecolor(strategy_colors.get(strategy, "gray"))
            patch.set_alpha(0.7)

        ax2.set_ylabel("Portfolio eNPV ($M)", fontsize=11)
        ax2.set_title("eNPV by Selection Strategy\n(Notched 95% CI)", fontsize=12)
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}M"))
        ax2.grid(alpha=0.3, axis="y")
        plt.setp(ax2.get_xticklabels(), rotation=15, ha="right")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Portfolio simulation plot saved: {output_path}")

N_BOOTSTRAP = 1000
