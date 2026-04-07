"""
train.py
────────
CLI entry point for model training.

Loads processed feature matrix, applies temporal train/test split,
trains the specified model, optionally runs hyperparameter tuning,
and saves the trained model artifact.

Usage:
    python scripts/train.py --model xgboost
    python scripts/train.py --model lightgbm --tune --tune-trials 50
    python scripts/train.py --model catboost --config configs/trial_config.yaml
    python scripts/train.py --model survival   # Train survival model
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.data.feature_builder import temporal_train_test_split
from src.models.gradient_boosting import build_model, BayesianHPTuner
from src.models.survival_model import (
    CoxTrialModel,
    DeepSurvTrainer,
    DeepSurvNet,
    prepare_survival_data,
)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


@click.command()
@click.option(
    "--model",
    type=click.Choice(["xgboost", "lightgbm", "catboost", "tabnet", "survival"]),
    default="xgboost",
    show_default=True,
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
    help="Raw trials DataFrame for metadata (phase, year, etc.)",
)
@click.option(
    "--output-dir",
    default="models",
    show_default=True,
)
@click.option(
    "--config",
    "config_path",
    default="configs/trial_config.yaml",
    type=click.Path(exists=True),
)
@click.option(
    "--tune",
    is_flag=True,
    default=False,
    help="Run Bayesian hyperparameter tuning before training",
)
@click.option(
    "--tune-trials",
    type=int,
    default=100,
    show_default=True,
    help="Number of Optuna trials for hyperparameter tuning",
)
@click.option(
    "--cutoff-year",
    type=int,
    default=2018,
    show_default=True,
    help="Temporal split cutoff year (train on < cutoff, test on >= cutoff+gap)",
)
def main(
    model: str,
    features_path: str,
    labels_path: str,
    metadata_path: str,
    output_dir: str,
    config_path: str,
    tune: bool,
    tune_trials: int,
    cutoff_year: int,
) -> None:
    """Train a clinical trial outcome prediction model."""
    logger.add("logs/train.log", rotation="100 MB", level="INFO")

    cfg = load_config(config_path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info(f"Loading features from {features_path}")
    X = pd.read_parquet(features_path)
    y = pd.read_parquet(labels_path)["outcome_label"].astype(float)

    # Align
    common_idx = X.index.intersection(y.index)
    X = X.loc[common_idx]
    y = y.loc[common_idx]

    # Load metadata for temporal split
    meta = pd.read_parquet(metadata_path)
    start_years = pd.to_datetime(
        meta.set_index("nct_id").loc[common_idx, "start_date"],
        errors="coerce",
    ).dt.year.fillna(cutoff_year - 5).astype(int)

    # Drop samples with NaN labels
    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask].astype(int)
    start_years = start_years[valid_mask]

    logger.info(
        f"Dataset: {len(X):,} samples × {X.shape[1]} features "
        f"| Positive rate: {y.mean():.3f}"
    )

    # ── Temporal train/test split ─────────────────────────────────────────────
    X_train, X_test, y_train, y_test = temporal_train_test_split(
        X, y, start_years, cutoff_year=cutoff_year
    )

    if model == "survival":
        _train_survival(cfg, X_train, X_test, y_train, y_test, meta, output_dir)
        return

    # ── Hyperparameter tuning ─────────────────────────────────────────────────
    model_params = None
    if tune:
        logger.info(f"Running Bayesian hyperparameter tuning ({tune_trials} trials)...")
        tuner = BayesianHPTuner(
            model_type=model,
            n_trials=tune_trials,
            metric="auroc",
        )
        model_params = tuner.tune(X_train, y_train)
        logger.info(f"Best params: {model_params}")

        # Save tuning results
        import json
        tuning_path = f"{output_dir}/{model}_best_params.json"
        with open(tuning_path, "w") as f:
            json.dump(model_params, f, indent=2)
        logger.info(f"Best params saved: {tuning_path}")

    # ── Train model ───────────────────────────────────────────────────────────
    logger.info(f"Training {model} model...")
    t0 = time.time()

    predictor = build_model(model, params=model_params)
    predictor.fit(X_train, y_train, X_val=X_test, y_val=y_test)

    training_time = time.time() - t0
    logger.info(f"Training completed in {training_time:.1f}s")

    # Quick validation metrics
    from sklearn.metrics import roc_auc_score
    y_proba_test = predictor.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, y_proba_test)
    logger.info(f"Test AUROC: {auroc:.4f}")

    # ── SHAP feature importance ───────────────────────────────────────────────
    if hasattr(predictor, "compute_shap"):
        logger.info("Computing SHAP feature importances...")
        predictor.compute_shap(X_test)
        shap_path = f"{output_dir}/{model}_shap_summary.png"
        predictor.plot_shap_summary(X_test, output_path=shap_path)

    # ── Save model ────────────────────────────────────────────────────────────
    model_path = f"{output_dir}/{model}_best.pkl"
    predictor.save(model_path)
    logger.success(f"Model saved: {model_path} | Test AUROC: {auroc:.4f}")


def _train_survival(
    cfg: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    meta: pd.DataFrame,
    output_dir: str,
) -> None:
    """Train Cox PH and DeepSurv survival models."""
    meta_indexed = meta.set_index("nct_id")

    # Get survival-specific targets
    durations_train = (
        meta_indexed.loc[X_train.index, "trial_duration_months"].fillna(24.0)
    )
    events_train = y_train.reindex(X_train.index).fillna(0).astype(int)

    durations_test = (
        meta_indexed.loc[X_test.index, "trial_duration_months"].fillna(24.0)
    )
    events_test = y_test.reindex(X_test.index).fillna(0).astype(int)

    # Cox PH
    logger.info("Training Cox PH model...")
    survival_cfg = cfg.get("survival", {}).get("cox", {})
    cox = CoxTrialModel(
        penalizer=survival_cfg.get("penalizer", 0.1),
        l1_ratio=survival_cfg.get("l1_ratio", 0.0),
    )

    # Add survival columns to training data
    train_survival_df = X_train.copy()
    train_survival_df["trial_duration_months"] = durations_train
    train_survival_df["completion_event"] = events_train

    cox.fit(
        train_survival_df,
        feature_cols=list(X_train.columns),
        duration_col="trial_duration_months",
        event_col="completion_event",
    )
    cox.save(f"{output_dir}/cox_model.pkl")

    # DeepSurv
    logger.info("Training DeepSurv model...")
    deepsurv_cfg = cfg.get("survival", {}).get("deepsurv", {})
    net = DeepSurvNet(
        n_features=X_train.shape[1],
        hidden_dims=deepsurv_cfg.get("hidden_dims", [256, 128, 64]),
        dropout=deepsurv_cfg.get("dropout", 0.3),
    )
    trainer = DeepSurvTrainer(
        net,
        lr=deepsurv_cfg.get("lr", 0.001),
        weight_decay=1e-4,
    )
    trainer.fit(
        X_train, durations_train, events_train,
        X_val=X_test,
        durations_val=durations_test,
        events_val=events_test,
        n_epochs=deepsurv_cfg.get("n_epochs", 100),
        patience=deepsurv_cfg.get("patience", 15),
    )
    trainer.save(f"{output_dir}/deepsurv_model.pkl")
    logger.success("Survival models saved.")


if __name__ == "__main__":
    main()
