"""
Training entrypoint for the Medical Chest X-ray Classifier.

Usage:
    python train.py --model resnet50 --epochs 30 --batch-size 32
    python train.py --model efficientnet --epochs 30
    python train.py --model all

CLI arguments override values in configs/training_config.yaml.
A summary table (mean AUC per model) is printed at the end.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.dataset import ChestXray14Dataset, DummyChestDataset
from src.models import build_model
from src.preprocessing import get_transforms
from src.training import Trainer
from torch.utils.data import DataLoader


CONFIG_PATH = ROOT / "configs" / "training_config.yaml"
SUPPORTED_MODELS = ["resnet50", "efficientnet", "all"]


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train chest X-ray multi-label classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=SUPPORTED_MODELS,
        help="Model architecture to train. Use 'all' to train both sequentially.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        dest="batch_size",
        help="Batch size (overrides config).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        dest="data_dir",
        help="Directory containing the image .png files (overrides config).",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        dest="csv_path",
        help="Path to Data_Entry_2017.csv (overrides config).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch (no ImageNet weights).",
    )
    parser.add_argument(
        "--dummy-data",
        action="store_true",
        help="Use DummyChestDataset (random noise) — no real data needed.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on: 'cpu', 'cuda', 'mps'. Auto-detected if not set.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Path to training_config.yaml.",
    )
    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Merge CLI arguments into the config dict (CLI wins)."""
    train_cfg = config.setdefault("training", {})
    data_cfg = config.setdefault("data", {})
    model_cfg = config.setdefault("model", {})

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
        config.setdefault("scheduler", {})["T_max"] = args.epochs

    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size

    if args.lr is not None:
        train_cfg["learning_rate"] = args.lr

    if args.data_dir is not None:
        data_cfg["data_dir"] = args.data_dir

    if args.csv_path is not None:
        data_cfg["csv_path"] = args.csv_path

    if args.no_pretrained:
        model_cfg["pretrained"] = False

    return config


def get_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_dataloaders(config: dict, use_dummy: bool):
    """Build train and val DataLoaders from config."""
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    image_size = train_cfg.get("image_size", 224)
    batch_size = train_cfg.get("batch_size", 32)
    num_workers = data_cfg.get("num_workers", 4)
    seed = config.get("seed", 42)

    if use_dummy:
        train_ds = DummyChestDataset(n_samples=200, image_size=image_size, seed=seed)
        val_ds = DummyChestDataset(n_samples=60, image_size=image_size, seed=seed + 1)
        print("[INFO] Using DummyChestDataset (random noise — no real data loaded).")
    else:
        data_dir = data_cfg.get("data_dir", "data/images")
        csv_path = data_cfg.get("csv_path", "data/Data_Entry_2017.csv")
        train_ratio = data_cfg.get("train_ratio", 0.70)
        val_ratio = data_cfg.get("val_ratio", 0.15)

        common_kwargs = dict(
            data_dir=data_dir,
            csv_path=csv_path,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

        train_ds = ChestXray14Dataset(
            **common_kwargs, split="train", transform=get_transforms("train", image_size)
        )
        val_ds = ChestXray14Dataset(
            **common_kwargs, split="val", transform=get_transforms("val", image_size)
        )

        print(f"[INFO] Train: {len(train_ds)} images | Val: {len(val_ds)} images")

    # Dummy datasets already return tensors — no transform needed
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers if not use_dummy else 0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if not use_dummy else 0,
        pin_memory=True,
    )

    return train_loader, val_loader


def train_single_model(model_name: str, config: dict, device: torch.device, use_dummy: bool) -> dict:
    """Train one model and return its history dict."""
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    config["model"]["name"] = model_name

    print(f"\n{'='*60}")
    print(f"  Building model: {model_name}")
    print(f"{'='*60}")

    model = build_model(
        model_name,
        num_classes=model_cfg.get("num_classes", 14),
        pretrained=model_cfg.get("pretrained", True),
        dropout=model_cfg.get("dropout", 0.5),
    )
    print(model)

    train_loader, val_loader = build_dataloaders(config, use_dummy)
    n_epochs = train_cfg.get("epochs", 30)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )

    history = trainer.train(n_epochs)
    return history


def print_summary(results: dict[str, dict]) -> None:
    """Print a final summary table of best val AUC per model."""
    print("\n" + "=" * 50)
    print("  TRAINING SUMMARY")
    print("=" * 50)
    print(f"  {'Model':<20}  {'Best Val AUC':>12}  {'Best Epoch':>10}")
    print(f"  {'-'*20}  {'-'*12}  {'-'*10}")
    for model_name, history in results.items():
        best_auc = history.get("best_val_auc", float("nan"))
        best_epoch = history.get("best_epoch", -1)
        print(f"  {model_name:<20}  {best_auc:>12.4f}  {best_epoch:>10}")
    print("=" * 50 + "\n")


def main():
    args = parse_args()
    config = load_config(args.config)
    config = apply_cli_overrides(config, args)
    device = get_device(args.device)

    print(f"\n[INFO] Device: {device}")
    print(f"[INFO] Config: {args.config}")

    if args.model == "all":
        models_to_train = ["resnet50", "efficientnet"]
    else:
        models_to_train = [args.model]

    all_results = {}
    total_t0 = time.time()

    for model_name in models_to_train:
        t0 = time.time()
        history = train_single_model(model_name, config, device, args.dummy_data)
        elapsed = time.time() - t0
        print(f"[INFO] {model_name} training time: {elapsed/60:.1f} min")
        all_results[model_name] = history

    print_summary(all_results)
    print(f"[INFO] Total wall time: {(time.time() - total_t0)/60:.1f} min")


if __name__ == "__main__":
    main()
