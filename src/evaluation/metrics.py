"""
Evaluation metrics for multi-label chest X-ray classification.

AUC-ROC is the primary metric used in the chest X-ray literature because:
  1. The dataset is severely class-imbalanced — accuracy is misleading.
  2. Clinically, the ranking of cases (triage priority) matters more than
     a fixed threshold decision.
  3. Wang et al. (2017) and all subsequent benchmarks report per-pathology AUC.
"""

from __future__ import annotations

import warnings
from typing import List

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auc_roc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pathology_names: List[str],
) -> dict:
    """Compute per-pathology AUC-ROC and their mean.

    Args:
        y_true:          Ground-truth binary labels, shape (N, num_classes).
        y_pred:          Predicted probabilities (after sigmoid), shape (N, num_classes).
        pathology_names: List of pathology name strings, length num_classes.

    Returns:
        Dictionary with one key per pathology name (float AUC or NaN if
        the class has no positive samples) and an additional 'mean_auc'
        key computed as the mean over all valid (non-NaN) classes.

    Example:
        >>> metrics = compute_auc_roc(y_true, y_pred, ChestXray14Dataset.PATHOLOGIES)
        >>> print(metrics["mean_auc"])
        >>> print(metrics["Atelectasis"])
    """
    assert y_true.ndim == 2, f"Expected y_true shape (N, C), got {y_true.shape}"
    assert y_pred.ndim == 2, f"Expected y_pred shape (N, C), got {y_pred.shape}"
    assert y_true.shape == y_pred.shape, (
        f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
    )
    assert len(pathology_names) == y_true.shape[1], (
        f"len(pathology_names)={len(pathology_names)} != num_classes={y_true.shape[1]}"
    )

    results = {}
    valid_aucs = []

    for idx, name in enumerate(pathology_names):
        col_true = y_true[:, idx]
        col_pred = y_pred[:, idx]

        n_pos = int(col_true.sum())
        n_neg = int((1 - col_true).sum())

        if n_pos == 0 or n_neg == 0:
            # AUC is undefined when only one class is present
            results[name] = float("nan")
            warnings.warn(
                f"Pathology '{name}' has no {'positive' if n_pos == 0 else 'negative'} "
                f"samples in this split. AUC set to NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        try:
            auc = float(roc_auc_score(col_true, col_pred))
        except ValueError as exc:
            results[name] = float("nan")
            warnings.warn(
                f"roc_auc_score failed for '{name}': {exc}. AUC set to NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        results[name] = auc
        valid_aucs.append(auc)

    results["mean_auc"] = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    return results
