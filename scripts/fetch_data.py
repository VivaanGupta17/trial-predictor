"""
fetch_data.py
─────────────
CLI entry point for clinical trial data collection.

Fetches trial metadata from ClinicalTrials.gov (API or AACT database),
enriches with compound properties from DrugBank/PubChem, builds features,
and saves to Parquet files ready for model training.

Usage:
    python scripts/fetch_data.py --help
    python scripts/fetch_data.py --source api --phases 2 3
    python scripts/fetch_data.py --source aact --start-year 2005 --end-year 2022
    python scripts/fetch_data.py --build-features --input data/raw/trials.parquet
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from loguru import logger

from src.data.clinicaltrials_fetcher import ClinicalTrialsFetcher
from src.data.drugbank_loader import DrugBankLoader
from src.data.feature_builder import FeatureBuilder
from src.data.clinicaltrials_fetcher import SponsorFeatureExtractor


@click.command()
@click.option(
    "--source",
    type=click.Choice(["api", "aact"]),
    default="api",
    show_default=True,
    help="Data source: ClinicalTrials.gov API or AACT PostgreSQL database",
)
@click.option(
    "--phases",
    multiple=True,
    default=["2", "3"],
    show_default=True,
    help="Phase filters (can specify multiple: --phases 2 --phases 3)",
)
@click.option(
    "--start-year",
    type=int,
    default=2000,
    show_default=True,
    help="Start year filter for trial start date",
)
@click.option(
    "--end-year",
    type=int,
    default=2023,
    show_default=True,
    help="End year filter for trial start date",
)
@click.option(
    "--max-trials",
    type=int,
    default=None,
    help="Maximum number of trials to fetch (useful for testing)",
)
@click.option(
    "--output",
    type=click.Path(),
    default="data/raw/trials.parquet",
    show_default=True,
    help="Output path for raw trial data",
)
@click.option(
    "--build-features",
    is_flag=True,
    default=False,
    help="If set, also build the feature matrix after fetching",
)
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=False),
    default=None,
    help="Input path for pre-fetched raw data (skip fetch step)",
)
@click.option(
    "--drugbank-xml",
    type=click.Path(),
    default=None,
    help="Path to DrugBank XML file (optional; falls back to PubChem)",
)
@click.option(
    "--config",
    type=click.Path(exists=True),
    default="configs/trial_config.yaml",
    help="Path to YAML config file",
)
def main(
    source: str,
    phases: tuple,
    start_year: int,
    end_year: int,
    max_trials: int | None,
    output: str,
    build_features: bool,
    input_path: str | None,
    drugbank_xml: str | None,
    config: str,
) -> None:
    """
    Fetch and preprocess clinical trial data for TrialPredictor.
    """
    # Configure logging
    logger.add("logs/fetch_data.log", rotation="100 MB", level="INFO")
    logger.info(f"Starting data collection | source={source} | phases={phases}")

    # ── Step 1: Fetch raw trial data ──────────────────────────────────────────
    if input_path and Path(input_path).exists():
        import pandas as pd
        logger.info(f"Loading pre-fetched data from {input_path}")
        trials_df = pd.read_parquet(input_path)
    else:
        fetcher = ClinicalTrialsFetcher(
            source=source,
            cache_dir=".cache",
        )
        trials_df = fetcher.fetch(
            phases=list(phases),
            start_year=start_year,
            end_year=end_year,
            output_path=output,
            max_trials=max_trials,
        )
        logger.info(f"Fetched {len(trials_df):,} trials → {output}")

    if not build_features:
        logger.info("Data fetch complete. Run with --build-features to build feature matrix.")
        return

    # ── Step 2: Compound features ─────────────────────────────────────────────
    logger.info("Building compound features...")
    drug_loader = DrugBankLoader(
        xml_path=drugbank_xml,
        cache_dir=".cache",
    )
    compound_features = drug_loader.build_compound_feature_table(trials_df)
    compound_path = "data/processed/compound_features.parquet"
    Path(compound_path).parent.mkdir(parents=True, exist_ok=True)
    compound_features.to_parquet(compound_path)
    logger.info(f"Compound features → {compound_path}")

    # ── Step 3: Sponsor features ──────────────────────────────────────────────
    logger.info("Computing sponsor features (temporal)...")
    sponsor_extractor = SponsorFeatureExtractor(trials_df)
    sponsor_features = sponsor_extractor.compute_all(trials_df)
    sponsor_path = "data/processed/sponsor_features.parquet"
    sponsor_features.to_parquet(sponsor_path)
    logger.info(f"Sponsor features → {sponsor_path}")

    # ── Step 4: Build full feature matrix ─────────────────────────────────────
    logger.info("Assembling feature matrix...")
    builder = FeatureBuilder(
        trials_df=trials_df,
        compound_features_df=compound_features,
        sponsor_features_df=sponsor_features,
    )
    X, y = builder.build(fit_encoders=True)

    features_path = "data/processed/features.parquet"
    labels_path = "data/processed/labels.parquet"
    X.to_parquet(features_path)
    if y is not None:
        y.to_frame("outcome_label").to_parquet(labels_path)

    logger.info(
        f"Feature matrix ({X.shape}) → {features_path}\n"
        f"Labels ({y.sum() if y is not None else 0} positives) → {labels_path}"
    )
    logger.success("Data collection and feature engineering complete!")


if __name__ == "__main__":
    main()
