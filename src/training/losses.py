"""
Loss utilities for multi-label chest X-ray classification.

ChestX-ray14 is severely class-imbalanced: most pathologies appear in fewer
than 20% of images, and some (e.g. Hernia) in under 0.2%. Unweighted
BCEWithLogitsLoss would be dominated by the "no finding" signal.

We use PyTorch's built-in pos_weight mechanism: for each class,
    pos_weight[c] = (N - n_pos_c) / n_pos_c
This up-weights the positive (diseased) samples during training.
"""

from __future__ import annotations

import numpy as np
import torch


def compute_pos_weight(
    dataset,
    clamp_min: float = 1.0,
    clamp_max: float = 50.0,
) -> torch.Tensor:
    """Compute per-class positive weight for BCEWithLogitsLoss.

    For each pathology c:
        pos_weight[c] = (N - n_pos_c) / n_pos_c

    where N = total samples and n_pos_c = number of positive samples for c.
    The result is clamped to [clamp_min, clamp_max] to avoid numerical
    instability from pathologies with almost zero positive samples.

    Args:
        dataset:    A ChestXray14Dataset or DummyChestDataset instance.
                    Must expose a ``get_pos_fractions()`` method returning
                    a float32 array of shape (num_classes,).
        clamp_min:  Minimum weight (default 1.0 — never down-weight positives).
        clamp_max:  Maximum weight cap (default 50.0).

    Returns:
        torch.Tensor of shape (num_classes,) with dtype float32.
        Ready to be passed directly to BCEWithLogitsLoss(pos_weight=...).
    """
    pos_fractions = dataset.get_pos_fractions()   # shape (14,), values in [0, 1]

    # Avoid division by zero for classes with no positive examples
    pos_fractions = np.clip(pos_fractions, a_min=1e-6, a_max=1.0 - 1e-6)

    # pos_weight = (N - n_pos) / n_pos  = (1 - frac) / frac
    weights = (1.0 - pos_fractions) / pos_fractions

    weights = np.clip(weights, a_min=clamp_min, a_max=clamp_max)

    return torch.tensor(weights, dtype=torch.float32)
