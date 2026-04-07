"""
indication_profiler.py
──────────────────────
Therapeutic area and indication-level analysis.

This module answers strategic R&D questions:
  - Which indications have the highest historical success rates?
  - Which therapeutic areas are most competitive (many active trials)?
  - What is the mechanistic landscape in each indication?
  - Where do models perform best and worst?
  - Which emerging indications have improving success trends?

These insights support:
  - Indication selection for new drug programmes
  - Portfolio diversification analysis
  - "White space" identification (underserved indications)
  - Business development and licensing decisions

Pharma context:
  "Indication choice is one of the highest-leverage decisions in drug development.
   A compound that would fail in one indication may succeed in another. The
   right indication-compound match can be the difference between a blockbuster
   and a write-off." — standard pharma R&D principle
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from loguru import logger
from scipy import stats


# ─── Therapeutic area success rate analysis ───────────────────────────────────

class IndicationProfiler:
    """
    Comprehensive indication-level profiling tool.
    """

    def __init__(self, trials_df: pd.DataFrame):
        """
        Parameters
        ----------
        trials_df : DataFrame with columns:
            nct_id, therapeutic_area, phase_numeric, outcome_label,
            start_year, lead_sponsor, intervention_names, predicted_prob (optional)
        """
        self.df = trials_df.copy()
        if "start_date" in self.df.columns:
            self.df["start_year"] = pd.to_datetime(
                self.df["start_date"], errors="coerce"
            ).dt.year

    def compute_success_rates(
        self,
        group_by: str = "therapeutic_area",
        phase: Optional[float] = None,
        min_n: int = 30,
    ) -> pd.DataFrame:
        """
        Compute success rates by therapeutic area (or other grouping variable).

        Parameters
        ----------
        group_by : column to group by
        phase : if specified, filter to this phase value
        min_n : minimum sample size for inclusion

        Returns
        -------
        DataFrame sorted by success rate with confidence intervals
        """
        df = self.df.dropna(subset=["outcome_label", group_by])
        if phase is not None:
            df = df[df["phase_numeric"] == phase]

        results = []
        for group_val, grp in df.groupby(group_by):
            labeled = grp.dropna(subset=["outcome_label"])
            n = len(labeled)
            if n < min_n:
                continue

            k = labeled["outcome_label"].sum()
            p = k / n

            # Wilson confidence interval for proportions
            ci_low, ci_high = _wilson_ci(k, n)

            results.append({
                group_by: group_val,
                "n_trials": n,
                "n_success": int(k),
                "success_rate": p,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "n_sponsors": grp["lead_sponsor"].nunique(),
            })

        df_out = pd.DataFrame(results).sort_values("success_rate", ascending=False)
        return df_out

    def compute_phase_transition_matrix(
        self, therapeutic_area: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Compute phase-by-phase success rates (transition probabilities).

        Returns a DataFrame with phase transition rates for each TA.
        Useful for comparing how failure rates differ across the pipeline.
        """
        df = self.df.dropna(subset=["outcome_label"])
        if therapeutic_area:
            df = df[df["therapeutic_area"] == therapeutic_area]

        transitions = {
            "Phase 1 → 2": df[df["phase_numeric"] <= 1.5],
            "Phase 2 → 3": df[(df["phase_numeric"] > 1.5) & (df["phase_numeric"] <= 2.5)],
            "Phase 3 → NDA": df[df["phase_numeric"] > 2.5],
        }

        results = []
        for transition, grp in transitions.items():
            if len(grp) == 0:
                continue
            labeled = grp.dropna(subset=["outcome_label"])
            n = len(labeled)
            if n < 10:
                continue
            success_rate = labeled["outcome_label"].mean()
            ci_low, ci_high = _wilson_ci(int(labeled["outcome_label"].sum()), n)
            results.append({
                "transition": transition,
                "n_trials": n,
                "success_rate": success_rate,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
            })

        return pd.DataFrame(results).set_index("transition")

    def competitive_landscape(
        self,
        therapeutic_area: str,
        as_of_year: Optional[int] = None,
    ) -> dict[str, float]:
        """
        Competitive landscape metrics for a therapeutic area at a given time.

        Returns metrics that quantify competition intensity:
          - n_active_trials: number of concurrent trials
          - n_sponsors: number of distinct sponsors
          - herfindahl_index: concentration index (0 = monopoly, 1 = fragmented)
          - success_rate: historical approval rate
        """
        df = self.df[self.df["therapeutic_area"] == therapeutic_area].copy()
        if as_of_year:
            df = df[df["start_year"] <= as_of_year]

        active = df[df.get("status", pd.Series()) != "Terminated"]

        sponsor_counts = df.groupby("lead_sponsor").size()
        total = sponsor_counts.sum()
        hhi = ((sponsor_counts / total) ** 2).sum() if total > 0 else 0.0

        labeled = df.dropna(subset=["outcome_label"])
        success_rate = labeled["outcome_label"].mean() if len(labeled) > 0 else float("nan")

        return {
            "n_trials_total": len(df),
            "n_active_trials": len(active),
            "n_sponsors": df["lead_sponsor"].nunique(),
            "herfindahl_index": hhi,
            "success_rate": success_rate,
        }

    def identify_emerging_indications(
        self,
        window: int = 5,
        min_trials: int = 20,
    ) -> pd.DataFrame:
        """
        Identify therapeutic areas with improving success rate trends.

        Uses linear regression on annual success rates over the last `window`
        years. Positive slope → improving success trend.
        """
        if "start_year" not in self.df.columns:
            raise ValueError("start_year column required")

        latest_year = self.df["start_year"].max()
        recent = self.df[self.df["start_year"] >= (latest_year - window)].copy()
        recent = recent.dropna(subset=["outcome_label"])

        results = []
        for ta, grp in recent.groupby("therapeutic_area"):
            if len(grp) < min_trials:
                continue

            # Annual success rates
            annual = (
                grp.groupby("start_year")["outcome_label"]
                .agg(["mean", "count"])
                .rename(columns={"mean": "success_rate", "count": "n"})
            )
            if len(annual) < 3:
                continue

            # Linear trend
            slope, intercept, r, p, se = stats.linregress(
                annual.index, annual["success_rate"]
            )

            results.append({
                "therapeutic_area": ta,
                "n_trials": len(grp),
                "mean_success_rate": grp["outcome_label"].mean(),
                "trend_slope": slope,
                "trend_pvalue": p,
                "trend_r2": r ** 2,
                "latest_year_rate": annual["success_rate"].iloc[-1],
            })

        df_results = pd.DataFrame(results).sort_values("trend_slope", ascending=False)
        emerging = df_results[df_results["trend_slope"] > 0]
        logger.info(
            f"Emerging indications (improving trend): "
            f"{emerging['therapeutic_area'].tolist()}"
        )
        return df_results

    def mechanism_success_analysis(
        self,
        mechanism_col: str = "mechanism_of_action",
    ) -> pd.DataFrame:
        """
        Success rate by mechanism of action.

        Mechanisms with validated prior approvals have higher base rates —
        this is one of the strongest predictors of trial success.
        """
        if mechanism_col not in self.df.columns:
            raise ValueError(f"Column '{mechanism_col}' not in DataFrame")

        df = self.df.dropna(subset=["outcome_label", mechanism_col])
        results = []
        for mechanism, grp in df.groupby(mechanism_col):
            n = len(grp)
            if n < 10:
                continue
            k = grp["outcome_label"].sum()
            p = k / n
            ci_low, ci_high = _wilson_ci(int(k), n)
            results.append({
                "mechanism": mechanism,
                "n_trials": n,
                "success_rate": p,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
            })

        return pd.DataFrame(results).sort_values("success_rate", ascending=False)

    def model_performance_by_indication(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray,
        min_n: int = 50,
    ) -> pd.DataFrame:
        """
        Evaluate model AUROC broken down by therapeutic area.

        Reveals which TAs the model finds hardest to predict (often CNS,
        where the biology is most heterogeneous and trials most variable).
        """
        from sklearn.metrics import roc_auc_score

        results = []
        for ta, grp in self.df.groupby("therapeutic_area"):
            idx = grp.index
            y_t = y_true[idx].dropna()
            idx_valid = y_t.index
            y_p = y_proba[self.df.index.get_indexer(idx_valid)]

            n = len(y_t)
            if n < min_n or len(np.unique(y_t)) < 2:
                continue

            try:
                auroc = roc_auc_score(y_t, y_p)
            except Exception:
                continue

            results.append({
                "therapeutic_area": ta,
                "n_trials": n,
                "auroc": auroc,
                "prevalence": float(y_t.mean()),
            })

        return pd.DataFrame(results).sort_values("auroc", ascending=False)

    def plot_success_rates(
        self,
        output_path: str = "success_rates_by_ta.png",
    ) -> None:
        """Forest plot of success rates by therapeutic area with CIs."""
        df = self.compute_success_rates(group_by="therapeutic_area")
        if df.empty:
            return

        df = df.sort_values("success_rate")
        fig, ax = plt.subplots(figsize=(9, max(5, len(df) * 0.5)))

        y_pos = range(len(df))
        colors = plt.cm.RdYlGn(df["success_rate"].values)

        ax.barh(list(y_pos), df["success_rate"].values, color=colors, alpha=0.8)
        ax.errorbar(
            df["success_rate"].values, list(y_pos),
            xerr=[
                df["success_rate"].values - df["ci_lower"].values,
                df["ci_upper"].values - df["success_rate"].values,
            ],
            fmt="none", color="black", linewidth=1.5, capsize=3,
        )

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(
            [
                f"{ta.replace('_', ' ').title()} (n={int(n):,})"
                for ta, n in zip(df["therapeutic_area"], df["n_trials"])
            ],
            fontsize=10,
        )
        ax.set_xlabel("Success Rate (95% CI)", fontsize=11)
        ax.set_title("Clinical Trial Success Rates by Therapeutic Area", fontsize=12)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.axvline(df["success_rate"].mean(), color="red", linestyle="--",
                   linewidth=1, label=f"Mean: {df['success_rate'].mean():.1%}")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3, axis="x")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Success rate plot saved: {output_path}")

    def plot_competitive_landscape_matrix(
        self,
        output_path: str = "competitive_landscape.png",
    ) -> None:
        """
        2D scatter: success rate vs. competition density by TA.

        Quadrant interpretation:
          High success + low competition → "Blue ocean" opportunities
          High success + high competition → "Crowded successful" areas
          Low success + low competition → "Difficult underpenetrated"
          Low success + high competition → "Red ocean" — avoid
        """
        tas = self.df["therapeutic_area"].dropna().unique()
        records = []
        for ta in tas:
            landscape = self.competitive_landscape(ta)
            if landscape["n_trials_total"] < 30:
                continue
            records.append({
                "therapeutic_area": ta,
                "success_rate": landscape["success_rate"],
                "n_active_trials": landscape["n_active_trials"],
                "n_trials_total": landscape["n_trials_total"],
            })

        df_plot = pd.DataFrame(records).dropna()
        if df_plot.empty:
            return

        fig, ax = plt.subplots(figsize=(11, 8))
        sizes = np.log1p(df_plot["n_trials_total"]) * 20
        scatter = ax.scatter(
            df_plot["success_rate"],
            df_plot["n_active_trials"],
            s=sizes,
            alpha=0.7,
            c=df_plot["success_rate"],
            cmap="RdYlGn",
            vmin=0, vmax=1,
            edgecolors="white",
            linewidths=0.5,
        )

        for _, row in df_plot.iterrows():
            ax.annotate(
                row["therapeutic_area"].replace("_", " ").title(),
                (row["success_rate"], row["n_active_trials"]),
                fontsize=8, ha="center", va="bottom",
                xytext=(0, 5), textcoords="offset points",
            )

        # Quadrant lines
        ax.axvline(df_plot["success_rate"].median(), color="gray",
                   linestyle="--", linewidth=1, alpha=0.5)
        ax.axhline(df_plot["n_active_trials"].median(), color="gray",
                   linestyle="--", linewidth=1, alpha=0.5)

        plt.colorbar(scatter, label="Success Rate")
        ax.set_xlabel("Historical Success Rate", fontsize=11)
        ax.set_ylabel("Number of Active Trials (Competition)", fontsize=11)
        ax.set_title(
            "Therapeutic Area Landscape: Opportunity vs. Competition",
            fontsize=12
        )
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Competitive landscape plot saved: {output_path}")


# ─── Utilities ────────────────────────────────────────────────────────────────

def _wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """
    Wilson score interval for a proportion.

    More accurate than normal approximation for extreme probabilities or
    small sample sizes.
    """
    if n == 0:
        return 0.0, 1.0
    z = stats.norm.ppf(1 - alpha / 2)
    p_hat = k / n
    denominator = 1 + z ** 2 / n
    center = (p_hat + z ** 2 / (2 * n)) / denominator
    margin = (z * np.sqrt(p_hat * (1 - p_hat) / n + z ** 2 / (4 * n ** 2))) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)
