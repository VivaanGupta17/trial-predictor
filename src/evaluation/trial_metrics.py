"""
trial_metrics.py
────────────────
Comprehensive evaluation metrics for clinical trial outcome prediction.

Beyond raw AUROC, clinical trial prediction requires:
  - Calibration: Are predicted probabilities reliable? A model that says
    "70% success" should be right 70% of the time — not 80% or 50%.
  - Decision analysis: Net benefit and decision curves show whether the model
    actually improves outcomes at clinically meaningful thresholds.
  - Phase-specific performance: Phase II models may have different failure modes
    than Phase III; combined evaluation masks this.
  - Temporal stability: Does the model degrade on more recent trials?
  - Prevalence-adjusted metrics: AUPRC is better than AUROC when class
    distribution varies across phases/TAs.

Reference:
  Decision curve analysis: Vickers & Elkin, 2006
  Calibration: Naeini et al., 2015 (reliability diagrams)
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from loguru import logger
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    log_loss,
)
from scipy import stats


# ─── Core metrics ─────────────────────────────────────────────────────────────

def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    prefix: str = "",
) -> dict[str, float]:
    """
    Compute the full set of binary classification metrics.

    Parameters
    ----------
    y_true : ground truth labels (0/1)
    y_proba : predicted probabilities for class 1 (success)
    threshold : decision threshold for binary predictions
    prefix : optional string prefix for metric names

    Returns
    -------
    dict with keys: auroc, auprc, brier_score, log_loss, ece,
                    sensitivity, specificity, ppv, npv, f1, etc.
    """
    y_pred = (y_proba >= threshold).astype(int)

    auroc = roc_auc_score(y_true, y_proba)
    auprc = average_precision_score(y_true, y_proba)
    brier = brier_score_loss(y_true, y_proba)
    logloss = log_loss(y_true, y_proba)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0            # precision
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (
        2 * ppv * sensitivity / (ppv + sensitivity)
        if (ppv + sensitivity) > 0
        else 0.0
    )

    # Expected Calibration Error
    ece = expected_calibration_error(y_true, y_proba)

    metrics = {
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": brier,
        "log_loss": logloss,
        "ece": ece,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "n_samples": len(y_true),
        "prevalence": y_true.mean(),
        "threshold": threshold,
    }

    if prefix:
        metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}

    return metrics


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (ECE).

    Partitions predicted probabilities into bins and computes the
    probability-weighted average deviation between mean predicted
    probability and actual fraction of positives.

    ECE = Σ_b (n_b/N) × |acc_b - conf_b|

    A well-calibrated model has ECE → 0.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (y_proba >= low) & (y_proba < high)
        if mask.sum() == 0:
            continue
        bin_frac = mask.sum() / len(y_true)
        bin_conf = y_proba[mask].mean()
        bin_acc = y_true[mask].mean()
        ece += bin_frac * abs(bin_conf - bin_acc)
    return ece


# ─── Phase-specific evaluation ────────────────────────────────────────────────

def evaluate_by_phase(
    y_true: pd.Series,
    y_proba: np.ndarray,
    phase_series: pd.Series,
) -> pd.DataFrame:
    """
    Compute AUROC and AUPRC for each phase transition separately.

    Different phases have different base rates and failure modes:
    - Phase I → II: Safety-driven failures dominate
    - Phase II → III: Efficacy signal failures dominate
    - Phase III → NDA: Design/statistical failures + efficacy gaps
    """
    results = []
    y_true_arr = np.array(y_true)
    phase_arr = np.array(phase_series)

    for phase_val in sorted(set(phase_arr)):
        mask = phase_arr == phase_val
        n = mask.sum()
        if n < 30:
            continue

        y_t = y_true_arr[mask]
        y_p = y_proba[mask]

        if len(np.unique(y_t)) < 2:
            continue

        metrics = compute_classification_metrics(y_t, y_p)
        results.append({
            "phase": phase_val,
            "n_trials": n,
            "prevalence": float(y_t.mean()),
            "auroc": metrics["auroc"],
            "auprc": metrics["auprc"],
            "brier_score": metrics["brier_score"],
            "ece": metrics["ece"],
        })

    df = pd.DataFrame(results).set_index("phase")
    logger.info(f"\nPhase-specific metrics:\n{df.to_string()}")
    return df


def evaluate_by_therapeutic_area(
    y_true: pd.Series,
    y_proba: np.ndarray,
    ta_series: pd.Series,
) -> pd.DataFrame:
    """Compute metrics per therapeutic area."""
    results = []
    for ta in ta_series.unique():
        mask = np.array(ta_series == ta)
        n = mask.sum()
        if n < 30:
            continue
        y_t = np.array(y_true)[mask]
        y_p = y_proba[mask]
        if len(np.unique(y_t)) < 2:
            continue
        m = compute_classification_metrics(y_t, y_p)
        results.append({"therapeutic_area": ta, "n_trials": n, **m})
    return pd.DataFrame(results).sort_values("auroc", ascending=False)


# ─── Temporal stability ────────────────────────────────────────────────────────

def temporal_performance_analysis(
    y_true: pd.Series,
    y_proba: np.ndarray,
    start_years: pd.Series,
    window_size: int = 3,
) -> pd.DataFrame:
    """
    Compute rolling AUROC over time windows to assess temporal stability.

    Model degradation over time can indicate:
    - Regulatory environment changes (stricter FDA guidance post-2012)
    - Therapeutic area shifts (precision medicine era, COVID pipeline changes)
    - Label definition drift (trial reporting standards change)
    """
    results = []
    years = sorted(start_years.unique())
    y_arr = np.array(y_true)

    for i, year in enumerate(years):
        window_years = years[max(0, i - window_size + 1): i + 1]
        mask = start_years.isin(window_years).values
        n = mask.sum()
        if n < 50:
            continue
        y_t = y_arr[mask]
        y_p = y_proba[mask]
        if len(np.unique(y_t)) < 2:
            continue
        auroc = roc_auc_score(y_t, y_p)
        brier = brier_score_loss(y_t, y_p)
        results.append({
            "year_end": year,
            "year_window": f"{window_years[0]}–{year}",
            "n_trials": n,
            "auroc": auroc,
            "brier_score": brier,
        })

    return pd.DataFrame(results)


# ─── Decision curve analysis ──────────────────────────────────────────────────

def decision_curve_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Decision curve analysis (net benefit across probability thresholds).

    Net benefit at threshold pt:
      NB(pt) = (TP/N) - (FP/N) × [pt / (1 - pt)]

    Interpretation:
    - "Treat all" baseline: NB = prevalence - (1-prevalence) × pt/(1-pt)
    - "Treat none" baseline: NB = 0
    - Model is useful where NB > both baselines

    This directly answers: "At what probability thresholds does using this
    model actually improve portfolio decisions vs. simpler strategies?"
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 200)

    n = len(y_true)
    prevalence = y_true.mean()
    results = []

    for pt in thresholds:
        y_pred = (y_proba >= pt).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()

        nb_model = (tp / n) - (fp / n) * (pt / (1 - pt))

        # "Treat all" strategy
        nb_treat_all = prevalence - (1 - prevalence) * (pt / (1 - pt))

        results.append({
            "threshold": pt,
            "net_benefit_model": nb_model,
            "net_benefit_treat_all": max(nb_treat_all, 0.0),
            "net_benefit_treat_none": 0.0,
        })

    return pd.DataFrame(results)


def plot_decision_curve(
    y_true: np.ndarray,
    y_proba_dict: dict[str, np.ndarray],
    output_path: str = "decision_curve.png",
) -> None:
    """
    Plot decision curves for multiple models on the same axes.

    Parameters
    ----------
    y_proba_dict : {'Model Name': y_proba_array}
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    thresholds = np.linspace(0.05, 0.90, 200)
    colors = plt.cm.Set2.colors

    # Treat-all baseline
    dc_all = decision_curve_analysis(y_true, np.ones(len(y_true)), thresholds)
    ax.plot(
        thresholds, dc_all["net_benefit_treat_all"],
        "--", color="gray", label="Treat All", linewidth=1.5
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1.5, label="Treat None")

    for (name, y_proba), color in zip(y_proba_dict.items(), colors):
        dc = decision_curve_analysis(y_true, y_proba, thresholds)
        ax.plot(
            thresholds, dc["net_benefit_model"],
            color=color, label=name, linewidth=2
        )

    ax.set_xlabel("Probability Threshold", fontsize=12)
    ax.set_ylabel("Net Benefit", fontsize=12)
    ax.set_title("Decision Curve Analysis", fontsize=13)
    ax.set_xlim(0.05, 0.90)
    ax.set_ylim(-0.05, None)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ─── Calibration analysis ─────────────────────────────────────────────────────

def plot_calibration(
    y_true: np.ndarray,
    y_proba_dict: dict[str, np.ndarray],
    n_bins: int = 10,
    output_path: str = "calibration.png",
) -> None:
    """
    Reliability diagram (calibration plot) for multiple models.

    A well-calibrated model lies along the diagonal.
    Points above → model is under-confident (too low probabilities).
    Points below → model is over-confident (too high probabilities).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Calibration curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1.5)
    colors = plt.cm.Set2.colors

    for (name, y_proba), color in zip(y_proba_dict.items(), colors):
        fraction_pos, mean_predicted = calibration_curve(
            y_true, y_proba, n_bins=n_bins, strategy="uniform"
        )
        ece = expected_calibration_error(y_true, y_proba, n_bins)
        ax.plot(
            mean_predicted, fraction_pos,
            "o-", color=color,
            label=f"{name} (ECE={ece:.3f})", linewidth=2
        )

    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Fraction of Positives (Actual)", fontsize=11)
    ax.set_title("Calibration: Reliability Diagram", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    # Probability histogram
    ax2 = axes[1]
    for (name, y_proba), color in zip(y_proba_dict.items(), colors):
        ax2.hist(
            y_proba, bins=40, alpha=0.5, color=color, label=name, density=True
        )
    ax2.set_xlabel("Predicted Probability", fontsize=11)
    ax2.set_ylabel("Density", fontsize=11)
    ax2.set_title("Predicted Probability Distribution", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ─── Comprehensive evaluation report ──────────────────────────────────────────

class TrialMetricsReporter:
    """
    Generates a complete evaluation report for trial outcome prediction.
    """

    def __init__(
        self,
        output_dir: str = "outputs/evaluation",
    ):
        import os
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        self.results_: dict[str, Any] = {}

    def evaluate(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray,
        model_name: str,
        metadata_df: Optional[pd.DataFrame] = None,
    ) -> dict[str, Any]:
        """
        Run the full evaluation suite.

        Parameters
        ----------
        y_true : ground truth labels
        y_proba : predicted probabilities
        model_name : string identifier for the model
        metadata_df : optional DataFrame with phase, therapeutic_area,
                      start_year columns for subgroup analysis
        """
        logger.info(f"Evaluating model: {model_name}")
        y_arr = np.array(y_true)
        results: dict[str, Any] = {}

        # Overall metrics
        overall = compute_classification_metrics(y_arr, y_proba)
        results["overall"] = overall
        logger.info(
            f"Overall | AUROC={overall['auroc']:.4f} | "
            f"AUPRC={overall['auprc']:.4f} | "
            f"Brier={overall['brier_score']:.4f} | "
            f"ECE={overall['ece']:.4f}"
        )

        # Subgroup analysis if metadata available
        if metadata_df is not None:
            if "phase_numeric" in metadata_df.columns:
                results["by_phase"] = evaluate_by_phase(
                    y_true, y_proba, metadata_df["phase_numeric"]
                )
            if "therapeutic_area" in metadata_df.columns:
                results["by_ta"] = evaluate_by_therapeutic_area(
                    y_true, y_proba, metadata_df["therapeutic_area"]
                )
            if "start_year" in metadata_df.columns:
                results["temporal"] = temporal_performance_analysis(
                    y_true, y_proba, metadata_df["start_year"]
                )

        # Decision curve
        dc = decision_curve_analysis(y_arr, y_proba)
        results["decision_curve"] = dc

        # Save metrics
        results["model_name"] = model_name
        self.results_[model_name] = results

        return results

    def plot_roc_pr(
        self,
        y_true: np.ndarray,
        y_proba_dict: dict[str, np.ndarray],
        output_path: Optional[str] = None,
    ) -> None:
        """Combined ROC and PR curve plot."""
        path = output_path or f"{self.output_dir}/roc_pr_curves.png"
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = plt.cm.Set2.colors

        # ROC curves
        ax = axes[0]
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.5)")
        for (name, y_proba), color in zip(y_proba_dict.items(), colors):
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            auroc = roc_auc_score(y_true, y_proba)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{name} (AUC={auroc:.3f})")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        # PR curves
        ax2 = axes[1]
        prevalence = y_true.mean()
        ax2.axhline(prevalence, color="gray", linestyle="--",
                    label=f"Random (AP={prevalence:.3f})", linewidth=1)
        for (name, y_proba), color in zip(y_proba_dict.items(), colors):
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            ap = average_precision_score(y_true, y_proba)
            ax2.plot(recall, precision, color=color, linewidth=2,
                     label=f"{name} (AP={ap:.3f})")
        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.set_title("Precision-Recall Curves")
        ax2.legend(loc="upper right")
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"ROC/PR curves saved: {path}")

    def generate_report(self) -> pd.DataFrame:
        """Compile all results into a summary DataFrame."""
        rows = []
        for model_name, results in self.results_.items():
            row = {"model": model_name, **results.get("overall", {})}
            rows.append(row)
        return pd.DataFrame(rows).set_index("model")
