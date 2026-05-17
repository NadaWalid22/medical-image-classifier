"""
Training loop for the chest X-ray multi-label classifier.

Features:
  - BCEWithLogitsLoss with per-class pos_weight for class imbalance
  - Adam optimizer with cosine annealing LR scheduler
  - Early stopping on validation mean AUC-ROC
  - Best-checkpoint saving
  - Optional Weights & Biases logging
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import compute_auc_roc
from src.training.losses import compute_pos_weight
from src.dataset import ChestXray14Dataset


class Trainer:
    """Manages the full training lifecycle for a multi-label X-ray classifier.

    Args:
        model:        nn.Module returning logits of shape (B, num_classes).
        train_loader: DataLoader for the training split.
        val_loader:   DataLoader for the validation split.
        config:       Dict loaded from training_config.yaml.
        device:       torch.device to run training on.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        # Resolve nested config keys with sensible defaults
        train_cfg = config.get("training", {})
        opt_cfg = config.get("optimizer", {})
        sched_cfg = config.get("scheduler", {})
        log_cfg = config.get("logging", {})
        ckpt_cfg = config.get("checkpoints", {})

        self.lr = train_cfg.get("learning_rate", 1e-4)
        self.weight_decay = train_cfg.get("weight_decay", 1e-4)
        self.patience = train_cfg.get("early_stopping_patience", 7)
        self.checkpoints_dir = Path(
            ckpt_cfg.get("checkpoints_dir", "results/checkpoints")
        )
        self.use_wandb = log_cfg.get("use_wandb", False)
        self.log_interval = log_cfg.get("log_interval", 10)

        model_name = config.get("model", {}).get("name", "model")
        self.model_name = model_name

        # Positive-weight tensor for BCEWithLogitsLoss
        self._pos_weight = self._build_pos_weight()

        # Loss, optimizer, scheduler
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=self._pos_weight.to(device)
        )
        self.optimizer = Adam(
            self.model.parameters(),
            lr=self.lr,
            betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
            eps=opt_cfg.get("eps", 1e-8),
            weight_decay=self.weight_decay,
        )

        n_epochs_for_scheduler = train_cfg.get("epochs", 30)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=sched_cfg.get("T_max", n_epochs_for_scheduler),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )

        # W&B (optional)
        self._wandb = None
        if self.use_wandb:
            self._init_wandb()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, n_epochs: int) -> dict:
        """Run the full training loop.

        Args:
            n_epochs: Number of epochs to train for.

        Returns:
            history dict with keys:
              'train_loss', 'val_loss', 'val_mean_auc',
              'val_auc_per_pathology', 'best_epoch', 'best_val_auc'
        """
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mean_auc": [],
            "val_auc_per_pathology": [],
        }

        best_val_auc = -1.0
        epochs_without_improvement = 0
        best_epoch = 0

        pathology_names = ChestXray14Dataset.PATHOLOGIES

        print(f"\n{'='*60}")
        print(f"  Training {self.model_name}  |  device: {self.device}")
        print(f"  Epochs: {n_epochs}  |  LR: {self.lr}  |  Patience: {self.patience}")
        print(f"{'='*60}\n")

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()

            train_loss = self._train_epoch(epoch)
            val_loss, val_metrics = self._val_epoch(pathology_names)

            val_mean_auc = val_metrics["mean_auc"]
            self.scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_mean_auc"].append(val_mean_auc)
            history["val_auc_per_pathology"].append(val_metrics)

            elapsed = time.time() - t0
            print(
                f"Epoch [{epoch:03d}/{n_epochs}]  "
                f"train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  "
                f"val_auc={val_mean_auc:.4f}  "
                f"lr={self.scheduler.get_last_lr()[0]:.2e}  "
                f"({elapsed:.1f}s)"
            )

            if self._wandb is not None:
                log_dict = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_mean_auc": val_mean_auc,
                    "lr": self.scheduler.get_last_lr()[0],
                }
                log_dict.update({
                    f"val_auc/{p}": val_metrics[p]
                    for p in pathology_names
                    if p in val_metrics
                })
                self._wandb.log(log_dict)

            # Early stopping / checkpoint
            if val_mean_auc > best_val_auc:
                best_val_auc = val_mean_auc
                best_epoch = epoch
                epochs_without_improvement = 0
                self._save_checkpoint(epoch, val_mean_auc)
                print(f"  --> New best checkpoint saved (val_auc={best_val_auc:.4f})")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    print(
                        f"\nEarly stopping triggered after {epoch} epochs "
                        f"(no improvement for {self.patience} epochs)."
                    )
                    break

        history["best_epoch"] = best_epoch
        history["best_val_auc"] = best_val_auc

        print(f"\nTraining complete. Best val AUC = {best_val_auc:.4f} at epoch {best_epoch}.")
        self._print_per_pathology_auc(history["val_auc_per_pathology"][best_epoch - 1])

        return history

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.train_loader)

        with tqdm(self.train_loader, desc=f"Train {epoch}", leave=False, unit="batch") as pbar:
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                self.optimizer.zero_grad()
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / n_batches

    @torch.no_grad()
    def _val_epoch(self, pathology_names: list) -> tuple:
        self.model.eval()
        total_loss = 0.0
        all_labels = []
        all_probs = []

        for images, labels in tqdm(self.val_loader, desc="Val", leave=False, unit="batch"):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_probs, axis=0)

        metrics = compute_auc_roc(y_true, y_pred, pathology_names)
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss, metrics

    def _build_pos_weight(self) -> torch.Tensor:
        """Compute pos_weight from the training DataLoader's dataset."""
        dataset = self.train_loader.dataset
        if hasattr(dataset, "get_pos_fractions"):
            return compute_pos_weight(dataset)
        # Fallback: uniform weight of 1 (no re-weighting)
        num_classes = self.config.get("model", {}).get("num_classes", 14)
        return torch.ones(num_classes)

    def _save_checkpoint(self, epoch: int, val_auc: float) -> None:
        path = self.checkpoints_dir / f"{self.model_name}_best.pth"
        torch.save(
            {
                "epoch": epoch,
                "val_auc": val_auc,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )

    def _init_wandb(self) -> None:
        try:
            import wandb

            log_cfg = self.config.get("logging", {})
            wandb.init(
                project=log_cfg.get("wandb_project", "chest-xray-classifier"),
                entity=log_cfg.get("wandb_entity", None),
                config=self.config,
                name=self.model_name,
            )
            self._wandb = wandb
        except ImportError:
            print("wandb not installed — disabling W&B logging. Run: pip install wandb")
            self.use_wandb = False

    @staticmethod
    def _print_per_pathology_auc(metrics: dict) -> None:
        print("\n  Per-pathology AUC-ROC (validation):")
        print(f"  {'Pathology':<22}  {'AUC':>6}")
        print(f"  {'-'*22}  {'-'*6}")
        pathologies = ChestXray14Dataset.PATHOLOGIES
        for p in pathologies:
            auc = metrics.get(p, float("nan"))
            marker = " *" if isinstance(auc, float) and not np.isnan(auc) and auc >= 0.80 else ""
            print(f"  {p:<22}  {auc:>6.4f}{marker}")
        print(f"  {'Mean AUC':<22}  {metrics.get('mean_auc', float('nan')):>6.4f}")
        print()
