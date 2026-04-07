"""
survival_model.py
─────────────────
Survival analysis models for clinical trial timeline prediction.

Why survival analysis for clinical trials?
  Standard classification predicts *whether* a trial succeeds. Survival models
  predict *when* a trial reaches each event (completion, termination, interim).
  This is critical for:
    - Portfolio planning: "When will this asset be ready for Phase III?"
    - Resource allocation: "How long until this trial resolves?"
    - Competitive intelligence: "Will a competitor's trial complete first?"

Events modelled:
  1. Trial termination (failure event)
  2. Trial completion (success event)
  3. Interim analysis / futility stopping

Key models:
  1. Cox Proportional Hazards (baseline, interpretable, log-rank tests)
  2. DeepSurv (neural Cox model: non-linear risk function)
  3. Kaplan-Meier (non-parametric, for group comparisons)

Evaluation:
  - Concordance index (C-index): analogous to AUROC for survival outcomes
  - Brier score at t=12, 24, 36 months
  - Integrated Brier Score (IBS)
  - Log-rank test p-values for subgroup comparisons

References:
  DeepSurv: https://arxiv.org/abs/1606.00931
  lifelines: https://lifelines.readthedocs.io
  pycox: https://github.com/havakv/pycox
"""

from __future__ import annotations

import pickle
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from loguru import logger
from sklearn.preprocessing import StandardScaler

try:
    import lifelines as lf
    from lifelines import (
        CoxPHFitter,
        KaplanMeierFitter,
        WeibullAFTFitter,
    )
    from lifelines.statistics import logrank_test, multivariate_logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ─── Survival data preparation ────────────────────────────────────────────────

def prepare_survival_data(
    trials_df: pd.DataFrame,
    event_col: str = "outcome_label",  # 1=completed, 0=terminated/censored
    duration_col: str = "trial_duration_months",
) -> pd.DataFrame:
    """
    Prepare survival data from trials DataFrame.

    For survival analysis:
      - duration = observed time in months (from start to completion or censoring)
      - event = 1 if trial reached endpoint (completed), 0 if censored
        (still running or terminated before natural completion)

    Censoring scheme:
      - COMPLETED → event=1, duration = actual duration
      - TERMINATED → event=1 (termination is the adverse event), duration = actual
      - WITHDRAWN → event=0 (censored — withdrew before any event)
      - ONGOING → event=0 (right-censored at analysis date)
    """
    df = trials_df.copy()

    df["survival_event"] = (
        df[event_col].isin([1, 0]).astype(int)
    )
    df.loc[df["status"] == "Withdrawn", "survival_event"] = 0
    df.loc[df["status"] == "Unknown status", "survival_event"] = 0

    # For termination events, we want time-to-termination specifically
    df["termination_event"] = (df["status"] == "Terminated").astype(int)
    df["completion_event"] = (df["status"] == "Completed").astype(int)

    # Clip unrealistic durations
    df[duration_col] = df[duration_col].clip(lower=0.5, upper=240)  # 0.5–240 months

    return df


# ─── Cox Proportional Hazards ─────────────────────────────────────────────────

class CoxTrialModel:
    """
    Cox Proportional Hazards model for trial time-to-event prediction.

    The Cox model estimates hazard ratios for each feature, which are
    directly interpretable as multiplicative effects on the hazard rate.
    E.g., HR=2.0 for 'lipinski_violations' means each additional violation
    doubles the instantaneous rate of trial termination.

    Assumptions:
      - Proportional hazards (validated via Schoenfeld residuals)
      - Log-linear relationship between features and hazard
    """

    def __init__(self, penalizer: float = 0.1, l1_ratio: float = 0.0):
        """
        Parameters
        ----------
        penalizer : float
            Ridge (L2) regularisation strength.
        l1_ratio : float
            Elastic net mixing. 0.0 = pure ridge, 1.0 = pure lasso.
        """
        if not HAS_LIFELINES:
            raise ImportError("lifelines is required: pip install lifelines")
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.model_: Optional[CoxPHFitter] = None
        self.feature_cols_: Optional[list[str]] = None

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        duration_col: str = "trial_duration_months",
        event_col: str = "completion_event",
    ) -> "CoxTrialModel":
        self.feature_cols_ = feature_cols
        data = df[feature_cols + [duration_col, event_col]].dropna()

        self.model_ = CoxPHFitter(
            penalizer=self.penalizer,
            l1_ratio=self.l1_ratio,
        )
        self.model_.fit(
            data,
            duration_col=duration_col,
            event_col=event_col,
        )

        c_index = self.model_.concordance_index_
        logger.info(f"Cox PH fitted | C-index: {c_index:.4f}")
        self.model_.print_summary()
        return self

    def predict_median_survival(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict median survival time (months to trial completion).
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted.")
        sf = self.model_.predict_survival_function(X[self.feature_cols_])
        return np.array([
            sf[col].idxmin() if sf[col].min() <= 0.5 else np.inf
            for col in sf.columns
        ])

    def predict_survival_at(
        self, X: pd.DataFrame, times: list[float]
    ) -> pd.DataFrame:
        """
        Predict P(trial still running at time t) for each trial and time point.
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted.")
        sf = self.model_.predict_survival_function(
            X[self.feature_cols_], times=times
        )
        return sf.T

    def get_hazard_ratios(self) -> pd.DataFrame:
        """
        Return hazard ratios (exp(beta)) with confidence intervals.
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted.")
        summary = self.model_.summary
        summary["hazard_ratio"] = np.exp(summary["coef"])
        summary["hr_lower_95"] = np.exp(summary["coef lower 95%"])
        summary["hr_upper_95"] = np.exp(summary["coef upper 95%"])
        return summary[["hazard_ratio", "hr_lower_95", "hr_upper_95", "p"]].sort_values(
            "hazard_ratio", ascending=False
        )

    def test_proportional_hazards(self) -> pd.DataFrame:
        """
        Schoenfeld residual test for proportional hazards assumption.
        p < 0.05 for a feature → PH assumption may be violated.
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted.")
        from lifelines.statistics import proportional_hazard_test
        test_result = proportional_hazard_test(self.model_, self.model_.training_data_)
        return test_result.summary

    def plot_survival_by_risk_group(
        self,
        X: pd.DataFrame,
        df: pd.DataFrame,
        n_groups: int = 3,
        output_path: str = "survival_by_risk.png",
    ) -> None:
        """
        Kaplan-Meier curves stratified by predicted risk quartile.

        High-risk group = model predicts short survival (early termination).
        Low-risk group = model predicts long survival (trials go to completion).
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted.")

        risk_scores = self.model_.predict_partial_hazard(X[self.feature_cols_])
        risk_labels = pd.qcut(
            risk_scores,
            q=n_groups,
            labels=[f"Risk Q{i+1}" for i in range(n_groups)],
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, n_groups))

        for i, group in enumerate(risk_labels.cat.categories):
            mask = risk_labels == group
            kmf = KaplanMeierFitter()
            kmf.fit(
                df.loc[mask, "trial_duration_months"],
                df.loc[mask, "completion_event"],
                label=group,
            )
            kmf.plot_survival_function(ax=ax, color=colors[i], ci_show=True)

        ax.set_xlabel("Trial Duration (months)", fontsize=12)
        ax.set_ylabel("P(Trial still running)", fontsize=12)
        ax.set_title("Trial Survival: Kaplan-Meier by Predicted Risk Group", fontsize=13)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Survival plot saved: {output_path}")

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "CoxTrialModel":
        with open(path, "rb") as f:
            return pickle.load(f)


# ─── DeepSurv ─────────────────────────────────────────────────────────────────

class DeepSurvNet(nn.Module):
    """
    Neural Cox model (DeepSurv) for non-linear risk function estimation.

    DeepSurv outputs a single risk score h(x) = NN(x), which parameterises
    the Cox partial hazard. The loss is the negative partial log-likelihood.

    Architecture:
      Input → [Linear → BatchNorm → GELU → Dropout] × n_layers → Linear(1)

    Reference: Katzman et al., 2018 (https://arxiv.org/abs/1606.00931)
    """

    def __init__(
        self,
        n_features: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 128, 64]
        layers = []
        in_dim = n_features
        for out_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def cox_partial_log_likelihood(
    risk_scores: torch.Tensor,
    durations: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    """
    Breslow negative partial log-likelihood for Cox model training.

    For each event, log P(event at t_i | risk set at t_i):
      log[ h_i / Σ_{j: t_j >= t_i} h_j ]

    Where h_i = exp(risk_score_i)
    """
    # Sort by descending duration (standard for Cox partial likelihood)
    order = torch.argsort(durations, descending=True)
    risks = risk_scores[order]
    events_ord = events[order]

    # Log-sum-exp of cumulative risk set
    log_cumsum_hazard = torch.logcumsumexp(risks, dim=0)

    # Only sum over actual events
    loss = -torch.mean((risks - log_cumsum_hazard) * events_ord.float())
    return loss


class DeepSurvTrainer:
    """Training loop for DeepSurv."""

    def __init__(
        self,
        model: DeepSurvNet,
        device: str = "auto",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scaler = StandardScaler()
        self.history: list[dict] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        durations_train: pd.Series,
        events_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        durations_val: Optional[pd.Series] = None,
        events_val: Optional[pd.Series] = None,
        n_epochs: int = 100,
        batch_size: int = 512,
        patience: int = 15,
    ) -> "DeepSurvTrainer":
        X_scaled = self.scaler.fit_transform(X_train.fillna(0).values).astype(np.float32)

        best_c_index = -np.inf
        patience_counter = 0

        for epoch in range(n_epochs):
            self.model.train()
            indices = np.random.permutation(len(X_scaled))
            epoch_loss = 0.0

            for start in range(0, len(X_scaled), batch_size):
                idx = indices[start: start + batch_size]
                x_t = torch.FloatTensor(X_scaled[idx]).to(self.device)
                d_t = torch.FloatTensor(durations_train.values[idx]).to(self.device)
                e_t = torch.FloatTensor(events_train.values[idx]).to(self.device)

                self.optimizer.zero_grad()
                risks = self.model(x_t)
                loss = cox_partial_log_likelihood(risks, d_t, e_t)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                epoch_loss += loss.item()

            if X_val is not None and epoch % 5 == 0:
                c_index = self._compute_c_index(
                    X_val, durations_val, events_val
                )
                logger.debug(
                    f"Epoch {epoch:3d} | loss={epoch_loss:.4f} | val C={c_index:.4f}"
                )
                self.history.append({"epoch": epoch, "c_index": c_index})

                if c_index > best_c_index:
                    best_c_index = c_index
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(
                            f"Early stopping at epoch {epoch} "
                            f"(best C-index: {best_c_index:.4f})"
                        )
                        break

        return self

    @torch.no_grad()
    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Higher risk score → trial terminates sooner."""
        self.model.eval()
        X_scaled = self.scaler.transform(X.fillna(0).values).astype(np.float32)
        x_t = torch.FloatTensor(X_scaled).to(self.device)
        return self.model(x_t).cpu().numpy()

    def _compute_c_index(
        self,
        X: pd.DataFrame,
        durations: pd.Series,
        events: pd.Series,
    ) -> float:
        """Harrell's concordance index."""
        from lifelines.utils import concordance_index
        risks = self.predict_risk(X)
        return concordance_index(
            durations.values, -risks, events.values
        )

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "DeepSurvTrainer":
        with open(path, "rb") as f:
            return pickle.load(f)


# ─── Kaplan-Meier utilities ───────────────────────────────────────────────────

def plot_km_by_phase(
    df: pd.DataFrame,
    duration_col: str = "trial_duration_months",
    event_col: str = "completion_event",
    output_path: str = "km_by_phase.png",
) -> None:
    """
    Kaplan-Meier survival curves stratified by trial phase.

    Typically Phase III trials have longer durations before completion;
    Phase I trials are faster but have a different event definition.
    """
    if not HAS_LIFELINES:
        raise ImportError("lifelines required")

    phases = ["1", "2", "3"]
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(10, 6))

    p_values = {}
    for phase, color in zip(phases, colors):
        mask = df["phase_category"].str.contains(phase, na=False)
        if mask.sum() < 50:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(
            df.loc[mask, duration_col].dropna(),
            df.loc[mask, event_col].dropna(),
            label=f"Phase {phase} (n={mask.sum():,})",
        )
        kmf.plot_survival_function(ax=ax, color=color, ci_show=True)

    ax.set_xlabel("Duration (months)", fontsize=12)
    ax.set_ylabel("P(Trial still active)", fontsize=12)
    ax.set_title("Trial Duration Distribution by Phase (Kaplan-Meier)", fontsize=13)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"KM by phase saved: {output_path}")


def plot_km_by_therapeutic_area(
    df: pd.DataFrame,
    duration_col: str = "trial_duration_months",
    event_col: str = "completion_event",
    top_n: int = 6,
    output_path: str = "km_by_ta.png",
) -> None:
    """
    Kaplan-Meier curves for the top-n therapeutic areas.

    Different TAs have dramatically different timeline distributions —
    oncology trials tend to be long; infectious disease trials shorter.
    """
    if not HAS_LIFELINES:
        raise ImportError("lifelines required")

    top_tas = df["therapeutic_area"].value_counts().head(top_n).index.tolist()
    colors = plt.cm.tab10.colors[:top_n]

    fig, ax = plt.subplots(figsize=(11, 7))

    for ta, color in zip(top_tas, colors):
        mask = df["therapeutic_area"] == ta
        if mask.sum() < 30:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(
            df.loc[mask, duration_col].dropna(),
            df.loc[mask, event_col].dropna(),
            label=f"{ta.replace('_', ' ').title()} (n={mask.sum():,})",
        )
        kmf.plot_survival_function(ax=ax, color=color, ci_show=False)

    ax.set_xlabel("Duration (months)", fontsize=12)
    ax.set_ylabel("P(Trial still active)", fontsize=12)
    ax.set_title("Trial Duration by Therapeutic Area (Kaplan-Meier)", fontsize=13)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"KM by TA saved: {output_path}")
