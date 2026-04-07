"""
evaluate.py
───────────
CLI entry point for model evaluation.

Loads a trained model, generates predictions on the test set, and produces:
  - AUROC, AUPRC, Brier score, ECE (overall and by phase/TA)
  - Calibration (reliability diagram)
  - ROC and PR curves
  - Decision curve analysis
  - Temporal performance analysis
  - HTML/CSV summary report

Usage:
    python scripts/evaluate.py --model-path models/xgboost_best.pkl
    python scripts/evaluate.py --model-path models/xgboost_best.pkl --compare models/lightgbm_best.pkl
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import click
import pandas as pd
import numpy as np
from loguru import logger

from src.evaluation.trial_metrics import (
    TrialMetricsReporter,
    compute_classification_metrics,
    plot_calibration,
    plot_decision_curve,
)
from src.data.feature_builder import temporal_train_test_split


@click.command()
@click.option(
    "--model-path",
    required=True,
    type=click.Path(exists=True),
    help="Path to trained model pickle file",
)
@click.option(
    "--compare",
    multiple=True,
    type=click.Path(exists=True),
    help="Additional model paths to compare (can specify multiple)",
)
@click.option(
    "--features-path",
    default="data/processed/features.parquet",
    show_default=True,
)
@click.option(
    "--labels-path",
    default="data/processed/labels.parquet",
    show_default=True,
)
@click.option(
    "--metadata-path",
    default="data/raw/trials.parquet",
    show_default=True,
)
@click.option(
    "--cutoff-year",
    type=int,
    default=2018,
    show_default=True,
)
@click.option(
    "--output-dir",
    default="outputs/evaluation",
    show_default=True,
)
@click.option(
    "--threshold",
    type=float,
    default=0.5,
    show_default=True,
    help="Decision threshold for binary predictions",
)
def main(
    model_path: str,
    compare: tuple,
    features_path: str,
    labels_path: str,
    metadata_path: str,
    cutoff_year: int,
    output_dir: str,
    threshold: float,
) -> None:
    """Evaluate clinical trial outcome prediction models."""
    logger.add("logs/evaluate.log", rotation="100 MB", level="INFO")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    X = pd.read_parquet(features_path)
    y = pd.read_parquet(labels_path)["outcome_label"]
    meta = pd.read_parquet(metadata_path).set_index("nct_id")

    common_idx = X.index.intersection(y.index)
    X = X.loc[common_idx]
    y = y.loc[common_idx]

    start_years = pd.to_datetime(
        meta.loc[common_idx, "start_date"], errors="coerce"
    ).dt.year.fillna(cutoff_year - 5).astype(int)

    valid_mask = y.notna()
    X = X[valid_mask].astype(float)
    y = y[valid_mask].astype(int)
    start_years = start_years[valid_mask]

    # Test set (temporal split)
    _, X_test, _, y_test = temporal_train_test_split(
        X, y, start_years, cutoff_year=cutoff_year
    )
    meta_test = meta.loc[X_test.index]

    logger.info(
        f"Test set: {len(X_test):,} samples | "
        f"Positive rate: {y_test.mean():.3f}"
    )

    # ── Load models ───────────────────────────────────────────────────────────
    models_to_eval: dict[str, object] = {}

    def load_model(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)

    primary_name = Path(model_path).stem.replace("_best", "").replace("_", " ").title()
    models_to_eval[primary_name] = load_model(model_path)

    for extra_path in compare:
        extra_name = Path(extra_path).stem.replace("_best", "").replace("_", " ").title()
        models_to_eval[extra_name] = load_model(extra_path)

    # ── Generate predictions ──────────────────────────────────────────────────
    probas: dict[str, np.ndarray] = {}
    for name, model_obj in models_to_eval.items():
        logger.info(f"Generating predictions: {name}")
        probas[name] = model_obj.predict_proba(X_test)[:, 1]

    # ── Evaluate ──────────────────────────────────────────────────────────────
    reporter = TrialMetricsReporter(output_dir=output_dir)

    for name, y_proba in probas.items():
        reporter.evaluate(
            y_true=y_test,
            y_proba=y_proba,
            model_name=name,
            metadata_df=meta_test,
        )

    # ── Generate plots ─────────────────────────────────────────────────────────
    reporter.plot_roc_pr(y_test.values, probas, f"{output_dir}/roc_pr_curves.png")
    plot_calibration(y_test.values, probas, output_path=f"{output_dir}/calibration.png")
    plot_decision_curve(
        y_test.values, probas, output_path=f"{output_dir}/decision_curve.png"
    )

    # ── Summary report ────────────────────────────────────────────────────────
    summary = reporter.generate_report()
    logger.info(f"\nEvaluation Summary:\n{summary.to_string()}")

    summary_path = f"{output_dir}/evaluation_summary.csv"
    summary.to_csv(summary_path)
    logger.success(f"Evaluation complete! Summary → {summary_path}")


if __name__ == "__main__":
    main()
