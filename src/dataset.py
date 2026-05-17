"""
Dataset classes for NIH ChestX-ray14.

ChestXray14Dataset  — full dataset with patient-level splits
DummyChestDataset   — random noise dataset for demo/testing without real data
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class ChestXray14Dataset(Dataset):
    """Multi-label chest X-ray dataset based on NIH ChestX-ray14.

    Parses Data_Entry_2017.csv and performs patient-level splits to
    prevent data leakage between train / val / test sets.

    Args:
        data_dir:    Directory containing the .png image files.
        csv_path:    Path to Data_Entry_2017.csv.
        split:       One of 'train', 'val', 'test'.
        transform:   torchvision transforms applied to each image.
        train_ratio: Fraction of patients assigned to the training set.
        val_ratio:   Fraction of patients assigned to the validation set.
        seed:        Random seed for patient-level split reproducibility.
    """

    PATHOLOGIES = [
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",
        "Infiltration",
        "Mass",
        "Nodule",
        "Pneumonia",
        "Pneumothorax",
        "Consolidation",
        "Edema",
        "Emphysema",
        "Fibrosis",
        "Pleural_Thickening",
        "Hernia",
    ]

    def __init__(
        self,
        data_dir: str,
        csv_path: str,
        split: str = "train",
        transform=None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        assert train_ratio + val_ratio < 1.0, "train_ratio + val_ratio must be < 1."

        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform

        df = pd.read_csv(csv_path)
        self._validate_columns(df)

        # Build per-image binary label vectors
        df = self._parse_labels(df)

        # Patient-level split
        patient_ids = df["Patient ID"].unique()
        rng = np.random.default_rng(seed)
        rng.shuffle(patient_ids)

        n_total = len(patient_ids)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        if split == "train":
            selected = set(patient_ids[:n_train])
        elif split == "val":
            selected = set(patient_ids[n_train : n_train + n_val])
        else:  # test
            selected = set(patient_ids[n_train + n_val :])

        self.df = df[df["Patient ID"].isin(selected)].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_columns(self, df: pd.DataFrame) -> None:
        required = {"Image Index", "Finding Labels", "Patient ID"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"CSV is missing required columns: {missing}. "
                "Expected Data_Entry_2017.csv with columns: "
                "'Image Index', 'Finding Labels', 'Patient ID'."
            )

    def _parse_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add one binary column per pathology to the dataframe."""
        for pathology in self.PATHOLOGIES:
            df[pathology] = df["Finding Labels"].apply(
                lambda labels: 1.0 if pathology in str(labels).split("|") else 0.0
            )
        return df

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        image_path = self.data_dir / row["Image Index"]

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label_vector = torch.tensor(
            row[self.PATHOLOGIES].values.astype(np.float32),
            dtype=torch.float32,
        )

        return image, label_vector

    def get_label_counts(self) -> pd.Series:
        """Return total positive count per pathology in this split."""
        return self.df[self.PATHOLOGIES].sum().astype(int)

    def get_pos_fractions(self) -> np.ndarray:
        """Return fraction of positive samples per pathology, shape (14,)."""
        return self.df[self.PATHOLOGIES].mean().values.astype(np.float32)


class DummyChestDataset(Dataset):
    """Random noise dataset for demo purposes when real data is unavailable.

    Generates random 224x224 RGB tensors and random sparse binary label
    vectors that loosely mimic the sparsity of ChestX-ray14 labels.

    Args:
        n_samples: Number of samples to generate.
        image_size: Spatial size of the random images.
        label_prevalence: Approximate probability of each label being 1.
        seed: Random seed.
    """

    PATHOLOGIES = ChestXray14Dataset.PATHOLOGIES

    def __init__(
        self,
        n_samples: int = 200,
        image_size: int = 224,
        label_prevalence: float = 0.12,
        seed: int = 42,
    ):
        self.n_samples = n_samples
        self.image_size = image_size
        self.label_prevalence = label_prevalence

        rng = np.random.default_rng(seed)
        self.images = rng.random((n_samples, 3, image_size, image_size)).astype(
            np.float32
        )
        raw_labels = rng.random((n_samples, len(self.PATHOLOGIES)))
        self.labels = (raw_labels < label_prevalence).astype(np.float32)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = torch.tensor(self.images[idx])
        label = torch.tensor(self.labels[idx])
        return image, label

    def get_pos_fractions(self) -> np.ndarray:
        return self.labels.mean(axis=0)
