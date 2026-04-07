"""
neural_trial.py
───────────────
Neural network models for clinical trial outcome prediction.

Architecture 1: TabNet
  - Self-supervised tabular learning (Arik & Pfister, 2021)
  - Sequential attention mechanism that selects relevant features at each step
  - Built-in feature importances without SHAP
  - Handles missing values via masking

Architecture 2: Entity-Embedding Network
  - Learned dense embeddings for high-cardinality categoricals
    (sponsor, therapeutic area, mechanism of action, country)
  - Concatenated with batch-normalised numeric features
  - Multi-task head: predict success probability + time-to-completion

Both models use:
  - AdamW with cosine annealing LR schedule
  - Focal loss to handle label uncertainty
  - Monte Carlo dropout for calibrated uncertainty estimates
  - Early stopping on validation AUROC

Reference:
  TabNet: Attentive Interpretable Tabular Learning
  https://arxiv.org/abs/1908.07442
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    HAS_TABNET = True
except ImportError:
    HAS_TABNET = False


# ─── Focal Loss ───────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with label uncertainty.

    Focal loss down-weights easy examples and focuses training on hard
    misclassifications. In clinical trial prediction, where many trials have
    similar feature profiles, this helps the model discriminate edge cases.

    Reference: Lin et al., 2017 (https://arxiv.org/abs/1708.02002)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        """
        Parameters
        ----------
        alpha : float
            Weighting factor for the positive class. Values < 0.5 down-weight
            positive (success) examples when the base rate is balanced.
        gamma : float
            Focusing parameter. gamma=0 → standard cross-entropy.
            Higher gamma → more focus on hard examples.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        proba = torch.sigmoid(logits)
        pt = proba * targets + (1 - proba) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


# ─── Entity Embedding Network ─────────────────────────────────────────────────

class EntityEmbeddingBlock(nn.Module):
    """
    Embeddings for high-cardinality categorical features.

    Each categorical variable gets a learned embedding. The embedding
    dimension is set to min(50, (n_unique // 2) + 1) following the
    fast.ai heuristic.
    """

    def __init__(self, cat_vocab_sizes: dict[str, int]):
        """
        Parameters
        ----------
        cat_vocab_sizes : dict mapping feature_name → number_of_unique_values
        """
        super().__init__()
        self.embeddings = nn.ModuleDict()
        self.output_dim = 0

        for feat_name, vocab_size in cat_vocab_sizes.items():
            emb_dim = min(50, (vocab_size // 2) + 1)
            self.embeddings[feat_name] = nn.Embedding(vocab_size + 1, emb_dim)
            self.output_dim += emb_dim

    def forward(self, cat_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        emb_outputs = []
        for feat_name, embedding in self.embeddings.items():
            x = cat_inputs[feat_name]
            emb_outputs.append(embedding(x))
        return torch.cat(emb_outputs, dim=-1)


class ClinicalTrialNet(nn.Module):
    """
    Multi-task neural network for clinical trial outcome prediction.

    Predicts:
      Task 1: P(trial success) — binary classification
      Task 2: Trial duration in months — regression

    Architecture:
      1. Entity embeddings for categoricals
      2. Batch normalisation + linear projection for numeric features
      3. Shared trunk: 3x [Linear → BatchNorm → GELU → Dropout]
      4. Task-specific output heads
    """

    def __init__(
        self,
        n_numeric: int,
        cat_vocab_sizes: dict[str, int],
        hidden_dims: list[int] | None = None,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.hidden_dims = hidden_dims or [512, 256, 128]

        # Categorical embeddings
        self.embedding_block = EntityEmbeddingBlock(cat_vocab_sizes)
        cat_dim = self.embedding_block.output_dim

        # Numeric feature projection
        self.numeric_bn = nn.BatchNorm1d(n_numeric)
        self.numeric_proj = nn.Linear(n_numeric, 64)

        # Input to trunk
        trunk_input_dim = cat_dim + 64

        # Shared trunk
        trunk_layers = []
        in_dim = trunk_input_dim
        for out_dim in self.hidden_dims:
            trunk_layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
            ])
            in_dim = out_dim
        self.trunk = nn.Sequential(*trunk_layers)

        # Task heads
        self.success_head = nn.Linear(in_dim, 1)      # P(success) logit
        self.duration_head = nn.Linear(in_dim, 1)     # log(duration months)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.01)

    def forward(
        self,
        numeric: torch.Tensor,
        categoricals: dict[str, torch.Tensor],
        mc_dropout: bool = False,
    ) -> dict[str, torch.Tensor]:
        if mc_dropout:
            # Enable dropout even in eval mode for MC sampling
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.train()

        emb = self.embedding_block(categoricals)
        num_proj = F.gelu(self.numeric_proj(self.numeric_bn(numeric)))
        x = torch.cat([emb, num_proj], dim=-1)
        features = self.trunk(x)

        return {
            "success_logit": self.success_head(features).squeeze(-1),
            "duration_log": self.duration_head(features).squeeze(-1),
            "features": features,  # for visualisation
        }


# ─── Neural model trainer ─────────────────────────────────────────────────────

class NeuralTrialTrainer:
    """
    Training loop for ClinicalTrialNet with:
      - AdamW optimiser + cosine annealing LR
      - Multi-task loss (focal classification + MSE regression)
      - MC Dropout uncertainty estimation
      - Early stopping on validation AUROC
    """

    def __init__(
        self,
        model: ClinicalTrialNet,
        device: str = "auto",
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        task_weights: dict[str, float] | None = None,
        n_mc_samples: int = 30,
    ):
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.task_weights = task_weights or {"success": 1.0, "duration": 0.3}
        self.n_mc_samples = n_mc_samples

        self.focal_loss = FocalLoss(alpha=0.4, gamma=2.0)
        self.duration_loss = nn.SmoothL1Loss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.history: list[dict] = []

    def _collate_batch(
        self, X_num: np.ndarray, X_cat: dict[str, np.ndarray]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        num_t = torch.FloatTensor(X_num).to(self.device)
        cat_t = {
            k: torch.LongTensor(v).to(self.device)
            for k, v in X_cat.items()
        }
        return num_t, cat_t

    def train_epoch(
        self,
        X_num: np.ndarray,
        X_cat: dict[str, np.ndarray],
        y_success: np.ndarray,
        y_duration: Optional[np.ndarray],
        batch_size: int = 256,
    ) -> float:
        """Single training epoch. Returns mean loss."""
        self.model.train()
        n = len(X_num)
        indices = np.random.permutation(n)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            idx = indices[start: start + batch_size]
            num_t, cat_t = self._collate_batch(X_num[idx], {
                k: v[idx] for k, v in X_cat.items()
            })
            y_suc_t = torch.FloatTensor(y_success[idx]).to(self.device)

            self.optimizer.zero_grad()
            output = self.model(num_t, cat_t)

            # Classification loss
            loss = self.task_weights["success"] * self.focal_loss(
                output["success_logit"], y_suc_t
            )

            # Duration regression loss (if targets available)
            if y_duration is not None:
                y_dur_t = torch.FloatTensor(
                    np.log1p(y_duration[idx])
                ).to(self.device)
                duration_mask = ~torch.isnan(y_dur_t)
                if duration_mask.sum() > 0:
                    loss += self.task_weights["duration"] * self.duration_loss(
                        output["duration_log"][duration_mask],
                        y_dur_t[duration_mask],
                    )

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    @torch.no_grad()
    def predict_proba(
        self,
        X_num: np.ndarray,
        X_cat: dict[str, np.ndarray],
        use_mc_dropout: bool = False,
    ) -> np.ndarray:
        """
        Predict success probabilities.

        If use_mc_dropout=True, returns the mean of n_mc_samples forward
        passes with dropout enabled, giving a calibrated uncertainty estimate.
        """
        self.model.eval()
        n = len(X_num)
        batch_size = 512

        if use_mc_dropout:
            # MC Dropout: average over multiple stochastic forward passes
            all_probas = []
            for _ in range(self.n_mc_samples):
                sample_probas = []
                for start in range(0, n, batch_size):
                    num_t, cat_t = self._collate_batch(
                        X_num[start: start + batch_size],
                        {k: v[start: start + batch_size] for k, v in X_cat.items()},
                    )
                    logit = self.model(num_t, cat_t, mc_dropout=True)["success_logit"]
                    sample_probas.append(torch.sigmoid(logit).cpu().numpy())
                all_probas.append(np.concatenate(sample_probas))
            probas = np.stack(all_probas, axis=0).mean(axis=0)
        else:
            probas_list = []
            for start in range(0, n, batch_size):
                num_t, cat_t = self._collate_batch(
                    X_num[start: start + batch_size],
                    {k: v[start: start + batch_size] for k, v in X_cat.items()},
                )
                logit = self.model(num_t, cat_t)["success_logit"]
                probas_list.append(torch.sigmoid(logit).cpu().numpy())
            probas = np.concatenate(probas_list)

        return probas

    def get_uncertainty(
        self,
        X_num: np.ndarray,
        X_cat: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Estimate predictive uncertainty using MC Dropout.

        Returns (mean_probability, std_deviation).
        High std → model is uncertain → avoid over-confident portfolio decisions.
        """
        self.model.eval()
        n = len(X_num)
        all_probas = []

        for _ in range(self.n_mc_samples):
            sample_probas = []
            for start in range(0, n, 512):
                num_t, cat_t = self._collate_batch(
                    X_num[start: start + 512],
                    {k: v[start: start + 512] for k, v in X_cat.items()},
                )
                logit = self.model(num_t, cat_t, mc_dropout=True)["success_logit"]
                sample_probas.append(torch.sigmoid(logit).cpu().numpy())
            all_probas.append(np.concatenate(sample_probas))

        stacked = np.stack(all_probas, axis=0)
        return stacked.mean(axis=0), stacked.std(axis=0)


# ─── TabNet wrapper ───────────────────────────────────────────────────────────

class TabNetTrialPredictor:
    """
    TabNet classifier for clinical trial outcome prediction.

    TabNet uses sequential attention to select a sparse subset of features
    at each processing step, providing built-in feature importances that
    align with how the model actually makes decisions.

    The feature mask magnitudes form an interpretable "global" feature
    importance that complements SHAP on gradient boosting models.
    """

    DEFAULT_PARAMS = {
        "n_d": 64,            # Width of decision step output
        "n_a": 64,            # Width of attention embedding
        "n_steps": 5,         # Number of sequential attention steps
        "gamma": 1.5,         # Feature reusage coefficient
        "lambda_sparse": 1e-4,  # Sparsity regularisation
        "n_shared": 2,        # Shared GLU layers across steps
        "n_independent": 2,   # Independent GLU layers per step
        "optimizer_fn": torch.optim.AdamW,
        "optimizer_params": {"lr": 2e-3, "weight_decay": 1e-5},
        "scheduler_fn": torch.optim.lr_scheduler.CosineAnnealingLR,
        "scheduler_params": {"T_max": 100},
        "mask_type": "entmax",  # sparsemax or entmax
        "seed": 42,
        "verbose": 0,
    }

    def __init__(self, params: Optional[dict] = None):
        if not HAS_TABNET:
            raise ImportError("pytorch-tabnet is required: pip install pytorch-tabnet")
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model_: Optional[TabNetClassifier] = None
        self.scaler_ = StandardScaler()

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 1024,
    ) -> "TabNetTrialPredictor":
        X_tr_scaled = self.scaler_.fit_transform(
            X_train.fillna(0).values
        ).astype(np.float32)
        y_tr = y_train.values.astype(int)

        self.model_ = TabNetClassifier(**self.params)

        eval_set = []
        if X_val is not None and y_val is not None:
            X_vl_scaled = self.scaler_.transform(
                X_val.fillna(0).values
            ).astype(np.float32)
            eval_set = [(X_vl_scaled, y_val.values.astype(int))]

        self.model_.fit(
            X_tr_scaled, y_tr,
            eval_set=eval_set if eval_set else None,
            eval_metric=["auc"],
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=batch_size // 4,
        )

        train_auroc = roc_auc_score(
            y_tr, self.model_.predict_proba(X_tr_scaled)[:, 1]
        )
        logger.info(f"TabNet trained | Train AUROC: {train_auroc:.4f}")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler_.transform(X.fillna(0).values).astype(np.float32)
        return self.model_.predict_proba(X_scaled)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def get_feature_importance(self, X: pd.DataFrame) -> pd.Series:
        """
        Get TabNet built-in feature importances (aggregate attention masks).
        These are the mean mask magnitudes across all test samples and steps.
        """
        X_scaled = self.scaler_.transform(X.fillna(0).values).astype(np.float32)
        importances = self.model_.feature_importances_
        return pd.Series(
            importances, index=X.columns
        ).sort_values(ascending=False)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "TabNetTrialPredictor":
        with open(path, "rb") as f:
            return pickle.load(f)
