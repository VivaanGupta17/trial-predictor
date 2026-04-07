"""
failure_analyzer.py
───────────────────
Failure mode analysis for clinical trial outcomes.

The majority of clinical trial failures fall into four root cause categories:
  1. Safety / tolerability (~30%): adverse events exceed benefit threshold
  2. Efficacy (~55%): drug doesn't work well enough in the intended population
  3. Operational (~10%): enrollment failures, protocol issues, funding
  4. Strategic (~5%): competitive landscape change, commercial re-prioritisation

Understanding *which* failure mode is likely for a given trial is more
actionable than a single "fail probability" score. A trial predicted to fail
due to enrollment issues can be redesigned; one predicted to fail on safety
requires going back to the bench.

This module:
  1. Clusters failed trials by failure reason text (NLP + embedding-based)
  2. Trains a multi-class classifier: what failure mode will this trial exhibit?
  3. Identifies features that are specifically predictive of each failure mode
  4. Analyses temporal trends in failure modes
  5. Provides indication-specific failure profiles

Data sources:
  - ClinicalTrials.gov "why_stopped" free text field
  - FDA Complete Response Letters (CRL) database
  - Published literature on Phase III failures
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from loguru import logger
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


# ─── Failure mode taxonomy ────────────────────────────────────────────────────

class FailureMode:
    """Enumeration of clinical trial failure mode categories."""
    SAFETY = "safety"
    EFFICACY = "efficacy"
    ENROLLMENT = "enrollment"
    STRATEGIC = "strategic"
    FUNDING = "funding"
    UNKNOWN = "unknown"


FAILURE_MODE_KEYWORDS: dict[str, list[str]] = {
    FailureMode.SAFETY: [
        "adverse", "safety", "toxicity", "toxic", "tolerability", "harm",
        "side effect", "serious adverse event", "sae", "hepatotoxicity",
        "cardiotoxicity", "death", "fatal", "injury", "risk", "severe",
        "dose limiting", "dlc", "maximum tolerated dose", "mtd",
    ],
    FailureMode.EFFICACY: [
        "efficacy", "lack of effect", "futility", "not effective",
        "no benefit", "insufficient", "did not meet", "primary endpoint",
        "interim analysis", "failed to demonstrate", "negative result",
        "poor response", "low response rate", "tumor progression",
    ],
    FailureMode.ENROLLMENT: [
        "enrollment", "enrolment", "accrual", "recruitment", "insufficient",
        "unable to enroll", "low accrual", "slow", "patient", "eligibility",
        "not enough", "difficult to recruit",
    ],
    FailureMode.STRATEGIC: [
        "business", "strategic", "company decision", "sponsor decision",
        "portfolio", "commercial", "reprioritized", "resource",
        "discontinued", "market", "competition",
    ],
    FailureMode.FUNDING: [
        "funding", "financial", "budget", "sponsor withdrew", "grant",
        "no funding", "resources unavailable", "financial constraint",
    ],
}


def classify_failure_mode(why_stopped: Optional[str]) -> str:
    """
    Rule-based classification of failure mode from 'why_stopped' text.

    Returns one of the FailureMode constants.
    """
    if not why_stopped or pd.isna(why_stopped):
        return FailureMode.UNKNOWN

    text = why_stopped.lower()

    # Multi-label: find best match by keyword count
    scores: dict[str, int] = {}
    for mode, keywords in FAILURE_MODE_KEYWORDS.items():
        scores[mode] = sum(1 for kw in keywords if kw in text)

    best_mode = max(scores, key=lambda m: scores[m])
    if scores[best_mode] == 0:
        return FailureMode.UNKNOWN
    return best_mode


# ─── NLP-based failure clustering ─────────────────────────────────────────────

class FailureTextClusterer:
    """
    Clusters trial failure reasons using TF-IDF + KMeans.

    Unlike keyword-based classification, clustering discovers latent failure
    patterns that may not match predefined categories (e.g., manufacturing
    failures, COVID-19 disruptions, immunogenicity issues).

    Pipeline:
      1. Extract 'why_stopped' text for terminated/withdrawn trials
      2. Compute TF-IDF vectors
      3. KMeans clustering into n_clusters
      4. PCA for 2D visualisation
      5. Label clusters with top TF-IDF terms
    """

    def __init__(
        self,
        n_clusters: int = 8,
        max_features: int = 1000,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.max_features = max_features
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=3,
        )
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
        )
        self.pca = PCA(n_components=2, random_state=random_state)
        self.cluster_labels_: Optional[list[str]] = None
        self.cluster_centers_: Optional[np.ndarray] = None

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def fit_transform(
        self, why_stopped_series: pd.Series
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fit TF-IDF + KMeans on failure texts.

        Returns (cluster_assignments, pca_coords).
        """
        valid = why_stopped_series.dropna().astype(str)
        cleaned = valid.apply(self._clean_text)

        logger.info(
            f"Clustering {len(cleaned):,} failure texts into "
            f"{self.n_clusters} clusters..."
        )

        tfidf_matrix = self.vectorizer.fit_transform(cleaned)
        cluster_ids = self.kmeans.fit_predict(tfidf_matrix)

        # PCA for visualisation
        pca_coords = self.pca.fit_transform(tfidf_matrix.toarray())

        # Label clusters with top terms
        self.cluster_labels_ = self._label_clusters()

        logger.info(f"Cluster sizes: {Counter(cluster_ids).most_common()}")
        return cluster_ids, pca_coords

    def _label_clusters(self, n_top_terms: int = 5) -> list[str]:
        """
        Generate human-readable labels for each cluster using centroid terms.
        """
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        labels = []
        for center in self.kmeans.cluster_centers_:
            top_idx = np.argsort(center)[-n_top_terms:][::-1]
            top_terms = feature_names[top_idx].tolist()
            labels.append(", ".join(top_terms))
        return labels

    def plot_clusters(
        self,
        pca_coords: np.ndarray,
        cluster_ids: np.ndarray,
        output_path: str = "failure_clusters.png",
    ) -> None:
        """Scatter plot of failure text clusters in PCA space."""
        fig, ax = plt.subplots(figsize=(12, 8))
        colors = plt.cm.tab20.colors

        for k in range(self.n_clusters):
            mask = cluster_ids == k
            color = colors[k % len(colors)]
            label = (
                f"C{k}: {self.cluster_labels_[k][:40]}"
                if self.cluster_labels_
                else f"Cluster {k}"
            )
            ax.scatter(
                pca_coords[mask, 0], pca_coords[mask, 1],
                c=[color], label=label, alpha=0.6, s=20,
            )

        ax.set_xlabel("PCA Component 1", fontsize=11)
        ax.set_ylabel("PCA Component 2", fontsize=11)
        ax.set_title("Clinical Trial Failure Reason Clusters (TF-IDF + KMeans)", fontsize=12)
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.01, 1.0),
            fontsize=7, ncol=1,
        )
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Cluster plot saved: {output_path}")


# ─── Failure mode feature analysis ───────────────────────────────────────────

class FailureModeAnalyzer:
    """
    Main failure analysis class.

    Identifies which features most strongly predict each failure mode,
    enabling targeted intervention recommendations.
    """

    def __init__(self, trials_df: pd.DataFrame, features_df: pd.DataFrame):
        """
        Parameters
        ----------
        trials_df : raw trials DataFrame with nct_id, why_stopped, status
        features_df : feature matrix indexed by nct_id
        """
        self.trials = trials_df.copy()
        self.features = features_df.copy()

        # Assign failure modes
        self.trials["failure_mode"] = self.trials["why_stopped"].apply(
            classify_failure_mode
        )
        logger.info(
            f"Failure mode distribution:\n"
            f"{self.trials['failure_mode'].value_counts().to_string()}"
        )

    def get_failure_mode_distribution(
        self,
        by_phase: bool = False,
        by_ta: bool = False,
    ) -> pd.DataFrame:
        """
        Return failure mode counts and percentages.

        Optionally stratified by phase or therapeutic area.
        """
        terminated = self.trials[self.trials["status"] == "Terminated"]

        if by_phase and "phase_numeric" in terminated.columns:
            return (
                terminated.groupby(["phase_numeric", "failure_mode"])
                .size()
                .reset_index(name="count")
                .pivot(index="phase_numeric", columns="failure_mode", values="count")
                .fillna(0)
                .apply(lambda row: row / row.sum(), axis=1)
            )
        elif by_ta and "therapeutic_area" in terminated.columns:
            return (
                terminated.groupby(["therapeutic_area", "failure_mode"])
                .size()
                .reset_index(name="count")
                .pivot(index="therapeutic_area", columns="failure_mode", values="count")
                .fillna(0)
                .apply(lambda row: row / row.sum(), axis=1)
            )
        else:
            counts = terminated["failure_mode"].value_counts()
            return pd.DataFrame({"count": counts, "pct": counts / counts.sum()})

    def get_predictive_features_by_mode(
        self,
        failure_mode: str,
        top_n: int = 15,
    ) -> pd.DataFrame:
        """
        Identify features that discriminate a specific failure mode from others.

        Uses point-biserial correlation (equivalent to t-test for binary).
        Returns features ranked by effect size.
        """
        from scipy.stats import pointbiserialr, mannwhitneyu

        terminated = self.trials[
            (self.trials["status"] == "Terminated")
            & (self.trials["failure_mode"] != FailureMode.UNKNOWN)
        ]
        target = (terminated["failure_mode"] == failure_mode).astype(int)

        # Join features
        merged = terminated[["nct_id"]].merge(
            self.features,
            left_on="nct_id",
            right_index=True,
            how="inner",
        )
        target_aligned = target[target.index.isin(merged.index)]
        merged = merged.loc[target_aligned.index]

        results = []
        for col in merged.select_dtypes(include=[np.number]).columns:
            if merged[col].isna().mean() > 0.5:
                continue
            x = merged[col].fillna(merged[col].median())
            if x.std() == 0:
                continue
            corr, pval = pointbiserialr(target_aligned, x)
            results.append({
                "feature": col,
                "correlation": corr,
                "abs_correlation": abs(corr),
                "p_value": pval,
            })

        df_results = pd.DataFrame(results).sort_values(
            "abs_correlation", ascending=False
        ).head(top_n)
        return df_results

    def temporal_failure_trend(self) -> pd.DataFrame:
        """
        Compute failure mode proportions by year to identify temporal shifts.

        E.g., enrollment failures may have spiked during COVID-19 (2020–2021).
        Strategic withdrawals may increase during pipeline consolidations.
        """
        if "start_year" not in self.trials.columns:
            self.trials["start_year"] = pd.to_datetime(
                self.trials.get("start_date"), errors="coerce"
            ).dt.year

        terminated = self.trials[self.trials["status"] == "Terminated"].copy()
        trend = (
            terminated.groupby(["start_year", "failure_mode"])
            .size()
            .reset_index(name="count")
            .pivot(index="start_year", columns="failure_mode", values="count")
            .fillna(0)
        )
        # Normalize to proportions
        trend = trend.div(trend.sum(axis=1), axis=0)
        return trend

    def plot_failure_heatmap(
        self,
        output_path: str = "failure_heatmap.png",
    ) -> None:
        """
        Heatmap of failure mode proportions by therapeutic area and phase.
        """
        dist = self.get_failure_mode_distribution(by_ta=True)
        if dist.empty:
            logger.warning("Not enough data for failure heatmap")
            return

        fig, ax = plt.subplots(figsize=(12, 7))
        im = ax.imshow(dist.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

        ax.set_xticks(range(len(dist.columns)))
        ax.set_xticklabels(
            [c.replace("_", " ").title() for c in dist.columns],
            rotation=30, ha="right", fontsize=10
        )
        ax.set_yticks(range(len(dist.index)))
        ax.set_yticklabels(
            [str(ta).replace("_", " ").title() for ta in dist.index],
            fontsize=10
        )

        # Annotate cells
        for i in range(len(dist.index)):
            for j in range(len(dist.columns)):
                val = dist.values[i, j]
                ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                        color="black" if val < 0.5 else "white", fontsize=9)

        plt.colorbar(im, ax=ax, label="Proportion of Terminated Trials")
        ax.set_title(
            "Trial Failure Mode Distribution by Therapeutic Area",
            fontsize=13, pad=15,
        )
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Failure heatmap saved: {output_path}")

    def plot_temporal_trend(
        self,
        output_path: str = "failure_trend.png",
    ) -> None:
        """Stacked area chart of failure mode proportions over time."""
        trend = self.temporal_failure_trend()
        if trend.empty:
            return

        colors = {
            "safety": "#EF5350",
            "efficacy": "#FF9800",
            "enrollment": "#42A5F5",
            "strategic": "#AB47BC",
            "funding": "#66BB6A",
            "unknown": "#BDBDBD",
        }

        fig, ax = plt.subplots(figsize=(12, 6))
        cols_present = [c for c in FailureMode.__dict__.values() if c in trend.columns]
        colors_list = [colors.get(c, "#999999") for c in cols_present]

        ax.stackplot(
            trend.index,
            [trend[c].values for c in cols_present],
            labels=[c.replace("_", " ").title() for c in cols_present],
            colors=colors_list,
            alpha=0.8,
        )

        ax.set_xlabel("Trial Start Year", fontsize=11)
        ax.set_ylabel("Proportion of Terminated Trials", fontsize=11)
        ax.set_title("Failure Mode Trends Over Time", fontsize=13)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.2, axis="y")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Failure trend plot saved: {output_path}")
