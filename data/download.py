"""
Data download utilities for the NIH ChestX-ray14 dataset.

Usage:
    python data/download.py --instructions   # Print download instructions
    python data/download.py --dummy          # Generate a tiny dummy dataset for demo
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def print_instructions():
    """Print NIH ChestX-ray14 full dataset download instructions."""
    print("""
===========================================================
  NIH ChestX-ray14 Dataset — Download Instructions
===========================================================

The full NIH ChestX-ray14 dataset contains 112,120 frontal-view
chest X-ray images from 30,805 unique patients, annotated with
14 disease labels via NLP mining of radiology reports.

Size: ~42 GB (images + metadata)

Official NIH download page:
  https://nihcc.app.box.com/v/ChestXray-NIHCC

Direct NIH Clinical Center page:
  https://www.nih.gov/news-events/news-releases/nih-clinical-center-provides-one-largest-publicly-available-chest-x-ray-datasets-scientific-community

Steps:
  1. Visit the Box link above.
  2. Download all 12 zip archives (images_001.tar.gz ... images_012.tar.gz).
  3. Download Data_Entry_2017.csv (label metadata).
  4. Extract all archives into data/images/:
       for f in images_*.tar.gz; do tar -xf "$f" -C data/images/; done
  5. Confirm data/images/ contains ~112,120 .png files.

Expected directory structure after extraction:
  medical-image-classifier/
    data/
      images/
        00000001_000.png
        00000001_001.png
        ...
      Data_Entry_2017.csv

Kaggle mirror (easier download, same images):
  https://www.kaggle.com/datasets/nih-chest-xrays/data
  kaggle datasets download -d nih-chest-xrays/data

Note: The Kaggle version mirrors the official NIH release. You
will need a Kaggle account and the Kaggle CLI installed.

===========================================================
""")


def generate_dummy(output_dir: Path = None, n_images: int = 50, seed: int = 42):
    """
    Generate a tiny dummy dataset for demo/testing purposes.

    Creates n_images random grayscale 224x224 PNGs and a matching
    Data_Entry_2017.csv so the pipeline can run end-to-end without
    real data.

    Args:
        output_dir: Root of the project. Defaults to repo root.
        n_images: Number of dummy images to generate.
        seed: Random seed for reproducibility.
    """
    try:
        from PIL import Image
    except ImportError:
        print("Pillow is required to generate dummy data. Run: pip install Pillow")
        sys.exit(1)

    try:
        import pandas as pd
    except ImportError:
        print("pandas is required to generate dummy data. Run: pip install pandas")
        sys.exit(1)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    if output_dir is None:
        output_dir = ROOT

    images_dir = output_dir / "data" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    pathologies = [
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
        "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
        "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
    ]

    rows = []
    print(f"Generating {n_images} dummy chest X-ray images...")

    for i in range(n_images):
        patient_id = i // 3 + 1          # ~3 images per patient
        image_name = f"{patient_id:08d}_{i:03d}.png"
        image_path = images_dir / image_name

        # Random grayscale image (lung-like: slightly brighter center)
        base = np_rng.integers(30, 80, size=(224, 224), dtype=np.uint8)
        cx, cy = 112, 112
        yy, xx = np.ogrid[:224, :224]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        lung_mask = (dist < 80).astype(np.uint8) * np_rng.integers(20, 60)
        pixel_data = np.clip(base + lung_mask, 0, 255).astype(np.uint8)

        img = Image.fromarray(pixel_data, mode="L").convert("RGB")
        img.save(image_path)

        # Random multi-label assignment (sparse, reflecting real label rate ~10-20%)
        present = [p for p in pathologies if rng.random() < 0.15]
        finding_labels = "|".join(present) if present else "No Finding"

        rows.append({
            "Image Index": image_name,
            "Finding Labels": finding_labels,
            "Follow-up #": 0,
            "Patient ID": patient_id,
            "Patient Age": rng.randint(18, 85),
            "Patient Gender": rng.choice(["M", "F"]),
            "View Position": "PA",
            "OriginalImage[Width": 1024,
            "Height]": 1024,
            "OriginalImagePixelSpacing[x": 0.143,
            "y]": 0.143,
        })

    csv_path = output_dir / "data" / "Data_Entry_2017.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"Done. Generated files:")
    print(f"  Images : {images_dir}  ({n_images} files)")
    print(f"  CSV    : {csv_path}")
    print()
    print("You can now run the demo or train with --data-dir data/images.")


def main():
    parser = argparse.ArgumentParser(
        description="Dataset utilities for NIH ChestX-ray14",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--instructions",
        action="store_true",
        help="Print full dataset download instructions (42 GB, NIH).",
    )
    group.add_argument(
        "--dummy",
        action="store_true",
        help="Generate a tiny dummy dataset (50 images) for demo purposes.",
    )
    group.add_argument(
        "--sample",
        action="store_true",
        help=(
            "Print instructions for downloading a small Kaggle sample subset "
            "(~1000 images). Useful for quick experimentation."
        ),
    )

    parser.add_argument(
        "--n-images",
        type=int,
        default=50,
        help="Number of dummy images to generate (only with --dummy). Default: 50.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dummy generation. Default: 42.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Project root directory. Defaults to repo root.",
    )

    args = parser.parse_args()

    if args.instructions:
        print_instructions()

    elif args.sample:
        print("""
===========================================================
  NIH ChestX-ray14 — Small Sample Subset (Kaggle)
===========================================================

A commonly used ~1000-image sample is available on Kaggle:

  Dataset: https://www.kaggle.com/datasets/nih-chest-xrays/sample

  Install Kaggle CLI:
    pip install kaggle

  Download:
    kaggle datasets download -d nih-chest-xrays/sample
    unzip sample.zip -d data/

  This gives you:
    data/sample/images/  (~1000 PNG files)
    data/sample/sample_labels.csv

  Note: The sample CSV uses slightly different column names.
  The dataset.py loader expects Data_Entry_2017.csv format.
  You may need to rename the CSV or adjust the csv_path config.

For full results matching published benchmarks, use the
complete 112,120-image dataset (--instructions flag).

===========================================================
""")

    elif args.dummy:
        generate_dummy(
            output_dir=args.output_dir,
            n_images=args.n_images,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
