"""
analyze.py
──────────
CLI entry point for post-hoc analysis.

Runs portfolio simulation, failure mode analysis, and indication profiling.
Generates publication-ready visualisations.

Usage:
    python scripts/analyze.py --mode portfolio
    python scripts/analyze.py --mode failure
    python scripts/analyze.py --mode indication
    python scripts/analyze.py --mode all
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import click
import numpy as np
import pandas as pd
from loguru import logger

from src.evaluation.portfolio_simulator import PortfolioSimulator
from src.analysis.failure_analyzer import FailureModeAnalyzer, FailureTextClusterer
from src.analysis.indication_profiler import IndicationProfiler
from src.data.feature_builder import temporal_train_test_split


@click.command()
@click.option(
    "--mode",
    type=click.Choice(["portfolio", "failure", "indication", "all"]),
    default="all",
    show_default=True,
    help="Analysis mode to run",
)
@click.option(
    "--model-path",
    default="models/xgboost_best.pkl",
    type=click.Path(),
    help="Path to trained classification model",
)
@click.option(
    "--features-path",
    default="data/processed/features.parquet",
)
@click.option(
    "--labels-path",
    default="data/processed/labels.parquet",
)
@click.option(
    "--trials-path",
    default="data/raw/trials.parquet",
)
@click.option(
    "--output-dir",
    default="outputs/analysis",
)
@click.option(
    "--cutoff-year",
    type=int,
    default=2018,
)
@click.option(
    "--portfolio-size",
    type=int,
    default=20,
    show_default=True,
)
@click.option(
    "--n-bootstrap",
    type=int,
    default=1000,
    show_default=True,
)
def main(
    mode: str,
    model_path: str,
    features_path: str,
    labels_path: str,
    trials_path: str,
    output_dir: str,
    cutoff_year: int,
    portfolio_size: int,
    n_bootstrap: int,
) -> None:
    """Run TrialPredictor analysis pipeline."""
    logger.add("logs/analyze.log", rotation="100 MB", level="INFO")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    X = pd.read_parquet(features_path)
    y = pd.read_parquet(labels_path)["outcome_label"]
    trials = pd.read_parquet(trials_path)

    common_idx = X.index.intersection(y.index)
    X = X.loc[common_idx]
    y = y.loc[common_idx]

    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask].astype(int)

    meta = trials.set_index("nct_id")
    start_years = pd.to_datetime(
        meta.loc[common_idx[valid_mask], "start_date"], errors="coerce"
    ).dt.year.fillna(cutoff_year - 5).astype(int)

    _, X_test, _, y_test = temporal_train_test_split(
        X, y, start_years, cutoff_year=cutoff_year
    )

    # Load model
    model_obj = None
    if Path(model_path).exists():
        with open(model_path, "rb") as f:
            model_obj = pickle.load(f)
        y_proba = model_obj.predict_proba(X_test)[:, 1]
        logger.info(f"Loaded model: {model_path}")
    else:
        logger.warning(f"Model not found: {model_path}. Using random predictions.")
        y_proba = np.random.uniform(0, 1, len(X_test))

    # ── Portfolio simulation ───────────────────────────────────────────────────
    if mode in ("portfolio", "all"):
        logger.info("Running portfolio simulation...")
        Path(f"{output_dir}/portfolio").mkdir(parents=True, exist_ok=True)

        # Build assets DataFrame
        meta_test = meta.loc[X_test.index]
        assets_df = pd.DataFrame({
            "nct_id": X_test.index,
            "phase_numeric": X_test.get("phase_numeric", pd.Series(2.0, index=X_test.index)),
            "therapeutic_area": meta_test.get(
                "therapeutic_area",
                pd.Series("other", index=X_test.index)
            ),
            "predicted_prob": y_proba,
            "actual_outcome": y_test.values,
        })

        simulator = PortfolioSimulator(
            assets_df=assets_df,
            portfolio_size=portfolio_size,
            discount_rate=0.10,
            n_bootstrap=n_bootstrap,
        )
        simulator.simulate()

        # Plots
        simulator.plot_results(f"{output_dir}/portfolio/portfolio_simulation.png")

        # Value of prediction
        value_info = simulator.value_of_prediction()
        logger.info(
            f"\nValue of Predictive Model:\n"
            f"  Model eNPV:   ${value_info['model_enpv_m']:,.0f}M\n"
            f"  Random eNPV:  ${value_info['random_enpv_m']:,.0f}M\n"
            f"  Uplift:       ${value_info['uplift_per_portfolio_m']:,.0f}M "
            f"({value_info['uplift_pct']:+.1f}%)"
        )

        # Sensitivity analysis
        sens_df = simulator.sensitivity_analysis()
        sens_path = f"{output_dir}/portfolio/sensitivity_analysis.csv"
        sens_df.to_csv(sens_path, index=False)
        logger.info(f"Sensitivity analysis → {sens_path}")

    # ── Failure mode analysis ─────────────────────────────────────────────────
    if mode in ("failure", "all"):
        logger.info("Running failure mode analysis...")
        Path(f"{output_dir}/failure").mkdir(parents=True, exist_ok=True)

        trials_with_meta = trials.merge(
            X[["therapeutic_area"]] if "therapeutic_area" in X.columns else X.head(0),
            left_on="nct_id",
            right_index=True,
            how="left",
        )

        analyzer = FailureModeAnalyzer(
            trials_df=trials_with_meta,
            features_df=X,
        )

        # Failure mode heatmap
        analyzer.plot_failure_heatmap(f"{output_dir}/failure/failure_mode_heatmap.png")
        analyzer.plot_temporal_trend(f"{output_dir}/failure/failure_trend.png")

        # Distribution table
        dist_df = analyzer.get_failure_mode_distribution()
        dist_df.to_csv(f"{output_dir}/failure/failure_mode_distribution.csv")

        # Text clustering
        terminated = trials[trials["status"] == "Terminated"]
        if "why_stopped" in terminated.columns and len(terminated) > 100:
            clusterer = FailureTextClusterer(n_clusters=8)
            cluster_ids, pca_coords = clusterer.fit_transform(
                terminated["why_stopped"].dropna()
            )
            clusterer.plot_clusters(
                pca_coords, cluster_ids,
                f"{output_dir}/failure/failure_text_clusters.png"
            )
            logger.info(
                f"Cluster labels:\n" +
                "\n".join(f"  C{i}: {lbl}" for i, lbl in enumerate(clusterer.cluster_labels_ or []))
            )

    # ── Indication profiling ───────────────────────────────────────────────────
    if mode in ("indication", "all"):
        logger.info("Running indication profiling...")
        Path(f"{output_dir}/indication").mkdir(parents=True, exist_ok=True)

        # Add labels to trials
        trials_labeled = trials.copy()
        trials_labeled = trials_labeled.merge(
            y.rename("outcome_label"),
            left_on="nct_id",
            right_index=True,
            how="left",
        )

        if "phase_numeric" not in trials_labeled.columns:
            from src.data.feature_builder import extract_phase_numeric
            trials_labeled["phase_numeric"] = trials_labeled.get(
                "phases", pd.Series(dtype=object)
            ).apply(extract_phase_numeric)

        profiler = IndicationProfiler(trials_labeled)

        # Success rates plot
        profiler.plot_success_rates(
            f"{output_dir}/indication/success_rates_by_ta.png"
        )
        profiler.plot_competitive_landscape_matrix(
            f"{output_dir}/indication/competitive_landscape.png"
        )

        # Emerging indications
        emerging_df = profiler.identify_emerging_indications()
        emerging_df.to_csv(
            f"{output_dir}/indication/emerging_indications.csv", index=False
        )

        # Success rate table
        success_df = profiler.compute_success_rates()
        success_df.to_csv(
            f"{output_dir}/indication/success_rates.csv", index=False
        )
        logger.info(
            f"\nTop 5 indications by success rate:\n"
            f"{success_df.head(5).to_string(index=False)}"
        )

    logger.success(f"Analysis complete! Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
