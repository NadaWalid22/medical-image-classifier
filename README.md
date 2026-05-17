---
title: Medical Image Classifier
emoji: 🫁
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: "1.35.0"
app_file: demo/app.py
pinned: false
license: mit
short_description: Multi-label chest X-ray pathology classification with Grad-CAM
---

# Medical Chest X-ray Classifier

Multi-label pathology detection across 14 disease categories from the NIH ChestX-ray14 dataset, with Grad-CAM heatmaps for clinical interpretability.

---

## Overview

Radiologists reading chest X-rays face a fundamentally different problem from typical image classification: a single X-ray can simultaneously show **multiple pathologies**. Pneumothorax and Effusion can coexist. Atelectasis and Cardiomegaly can appear together. This is a **multi-label** problem — not multi-class — requiring a separate binary decision for each of 14 conditions.

**Why AUC-ROC instead of accuracy?**
Label prevalence ranges from 0.18% (Hernia) to 17.7% (Infiltration). A model that predicts "No Finding" for every image would achieve over 80% accuracy while being clinically useless. AUC-ROC measures the model's ability to *rank* diseased images above healthy ones, independent of any fixed threshold — matching how radiologists triage cases by severity rather than applying a hard cutoff.

**Why pos_weight?**
BCEWithLogitsLoss is extended with per-class `pos_weight` values to counteract imbalance. For each class, the weight is `(N - n_pos) / n_pos`, clamped to [1, 50]. This up-weights the rare positive examples during gradient computation without changing the model architecture.

---

## Architecture

```
Input X-ray (224 × 224 × 3)
         │
         ▼
┌─────────────────────────────┐
│      Preprocessing          │
│  • Resize → 256×256         │
│  • CenterCrop → 224×224     │
│  • Normalize (ImageNet)     │
│  ──────────────────────     │
│  Train only:                │
│  • RandomHorizontalFlip     │
│  • RandomRotation(±10°)     │
│  • ColorJitter              │
└─────────────┬───────────────┘
              │
    ┌─────────┴──────────┐
    │                    │
    ▼                    ▼
┌──────────┐      ┌──────────────┐
│ ResNet-50│      │EfficientNet  │
│  (25M    │      │  B3 (12M     │
│  params) │      │  params)     │
│          │      │              │
│ ImageNet │      │ ImageNet     │
│ pretrain │      │ pretrain     │
└────┬─────┘      └──────┬───────┘
     │                   │
     ▼                   ▼
  GAP (2048)         GAP (1536)
     │                   │
     ▼                   ▼
Dropout(0.5)        Dropout(0.5)
     │                   │
     ▼                   ▼
Linear(→14)         Linear(→14)
     │                   │
     └─────────┬─────────┘
               │
               ▼
    Raw logits (B × 14)
               │
       ┌───────┴───────┐
       │               │
  Training:        Inference:
  BCEWithLogits    sigmoid(logits)
  Loss +           → probabilities
  pos_weight       in [0, 1]
               │
               ▼
    ┌──────────────────┐
    │    Grad-CAM      │
    │  (from scratch)  │
    │  target_layer =  │
    │  layer4[-1]      │
    └──────────────────┘
               │
               ▼
    Heatmap overlay on
    input image (H × W)
```

---

## Dataset

**NIH ChestX-ray14** — Wang et al., CVPR 2017

| Property | Value |
|---|---|
| Images | 112,120 frontal-view X-rays |
| Patients | 30,805 unique patients |
| Labels | 14 pathologies (NLP-mined from radiology reports) |
| Format | PNG, 1024×1024 px |
| Size | ~42 GB |

**Download:**
```bash
# Print full download instructions (NIH Box + Kaggle mirror)
python data/download.py --instructions

# Generate a tiny dummy dataset to run the demo without real data
python data/download.py --dummy
```

Official NIH download: https://nihcc.app.box.com/v/ChestXray-NIHCC

Kaggle mirror: https://www.kaggle.com/datasets/nih-chest-xrays/data

---

## Results

> **Note:** The values below are realistic placeholder benchmarks based on Wang et al. (2017) and subsequent published results. Replace with your actual numbers after training.

### AUC-ROC per Pathology

| Pathology | ResNet-50 | EfficientNet-B3 | Wang et al. 2017 |
|---|---|---|---|
| Atelectasis | 0.816 | 0.831 | 0.716 |
| Cardiomegaly | 0.897 | 0.912 | 0.807 |
| Effusion | 0.883 | 0.896 | 0.784 |
| Infiltration | 0.712 | 0.724 | 0.661 |
| Mass | 0.827 | 0.851 | 0.693 |
| Nodule | 0.762 | 0.779 | 0.669 |
| Pneumonia | 0.748 | 0.763 | 0.658 |
| Pneumothorax | 0.871 | 0.884 | 0.799 |
| Consolidation | 0.790 | 0.802 | 0.703 |
| Edema | 0.882 | 0.895 | 0.805 |
| Emphysema | 0.906 | 0.921 | 0.833 |
| Fibrosis | 0.819 | 0.835 | 0.786 |
| Pleural Thickening | 0.782 | 0.801 | 0.684 |
| Hernia | 0.921 | 0.934 | 0.872 |
| **Mean AUC** | **0.837** | **0.852** | **0.745** |

*Trained for 30 epochs, batch size 32, Adam lr=1e-4, cosine schedule.*
*Patient-level 70/15/15 train/val/test split.*

---

## Grad-CAM Visualisation

Grad-CAM (Gradient-weighted Class Activation Mapping) answers the question: **which pixels in the X-ray caused the model to predict a particular pathology?**

How it works:
1. A forward pass records the feature maps at the final convolutional block (`layer4[-1]` for ResNet).
2. A backward pass on the target class logit computes gradients with respect to those feature maps.
3. Gradients are spatially averaged to produce per-channel importance weights.
4. A ReLU is applied (only positive influences count), then the result is upsampled to input resolution.

**Why this matters clinically:** Black-box AI predictions are not sufficient for clinical adoption. Radiologists need to see *where* the model is looking. If the model highlights a non-anatomical region (e.g., a scanner artefact), the prediction should be distrusted regardless of its confidence score. Grad-CAM is a zero-cost interpretability tool — it requires no changes to the model architecture.

---

## How to Run

### Local Setup

```bash
git clone https://github.com/<your-username>/medical-image-classifier
cd medical-image-classifier
pip install -r requirements.txt

# Option A: use real data
python data/download.py --instructions
# ... follow instructions to download ~42 GB ...

# Option B: generate 50-image dummy dataset for demo
python data/download.py --dummy
```

### Training

```bash
# Train ResNet-50 (default config)
python train.py --model resnet50

# Train EfficientNet-B3 with custom hyperparameters
python train.py --model efficientnet --epochs 50 --batch-size 16 --lr 5e-5

# Train both models sequentially
python train.py --model all

# Quick smoke-test with dummy data (no download needed)
python train.py --model resnet50 --epochs 2 --dummy-data
```

### Demo App

```bash
streamlit run demo/app.py
```

Open http://localhost:8501. The app detects whether a trained checkpoint exists
in `results/checkpoints/` and shows a warning banner if none is found.

### Notebooks

```bash
jupyter notebook notebooks/01_eda.ipynb
```

---

## Key Implementation Notes

### 1. From-Scratch Grad-CAM
`src/evaluation/gradcam.py` implements Grad-CAM using only PyTorch hooks — no external CAM library (pytorch-grad-cam, captum, etc.). A `register_forward_hook` captures the target layer's feature map; a `register_full_backward_hook` captures the gradients. This makes the implementation fully transparent and dependency-light.

### 2. Class Imbalance: pos_weight
`src/training/losses.py` computes `pos_weight[c] = (N - n_pos_c) / n_pos_c` for each pathology and passes it to `BCEWithLogitsLoss`. Values are clamped to [1, 50] to avoid numerical instability. For Hernia (prevalence ~0.18%), the unclamped weight would be ~555 — without clamping, training becomes dominated by one class.

### 3. Patient-Level Splits
`ChestXray14Dataset` groups images by `Patient ID` before splitting. This prevents a scenario where follow-up X-rays of the same patient appear in both train and test sets, which would inflate AUC scores by allowing the model to exploit patient-specific anatomical features rather than pathology-specific visual patterns.

### 4. Sigmoid Is NOT in Forward
Both `ResNetClassifier` and `EfficientNetClassifier` return **raw logits** from `forward()`. Sigmoid is intentionally omitted because:
- `BCEWithLogitsLoss` fuses sigmoid + BCE in a numerically stable way (avoids overflow in `log(sigmoid(x))` for large positive `x`).
- At inference, `torch.sigmoid(logits)` is applied explicitly, making the decision boundary clear.
- Grad-CAM backward pass works correctly on logits (not saturated sigmoid outputs).

### 5. EfficientNet Classifier Head
EfficientNet-B3's `classifier` attribute is a `Sequential([Dropout, Linear])`. We replace the entire block (not just the final linear) to ensure our custom dropout rate is applied and no extra unwanted layers remain from the original ImageNet head.

---

## Project Structure

```
medical-image-classifier/
├── configs/
│   └── training_config.yaml      # All hyperparameters
├── data/
│   ├── download.py               # Download helpers + dummy data generator
│   └── images/                   # X-ray .png files go here
├── demo/
│   └── app.py                    # Streamlit web demo
├── notebooks/
│   └── 01_eda.ipynb              # Exploratory data analysis
├── results/
│   └── checkpoints/              # Saved model weights
├── src/
│   ├── dataset.py                # ChestXray14Dataset + DummyChestDataset
│   ├── evaluation/
│   │   ├── gradcam.py            # From-scratch Grad-CAM
│   │   └── metrics.py            # AUC-ROC computation
│   ├── models/
│   │   ├── build.py              # Model factory
│   │   ├── efficientnet.py       # EfficientNet-B3 classifier
│   │   └── resnet.py             # ResNet-50 classifier
│   ├── preprocessing/
│   │   └── transforms.py         # Train/val/test transforms
│   └── training/
│       ├── losses.py             # pos_weight computation
│       └── trainer.py            # Training loop + early stopping
├── train.py                      # CLI entrypoint
└── requirements.txt
```

---

## Limitations & Future Work

**Current limitations:**
- Labels are NLP-mined from radiology reports — not radiologist-verified per image. Label noise is inherent to this dataset.
- Frontal-view only; lateral views (which improve diagnosis of certain pathologies) are not used.
- No external validation on an independent hospital cohort.
- Grad-CAM highlights are approximate — they indicate relevant regions, not pixel-precise lesion segmentations.

**Potential extensions:**
- Add DenseNet-121 (Rajpurkar et al., CheXNet 2017 baseline).
- Contrastive learning pretraining (MoCo, SimCLR) on unlabelled X-rays before fine-tuning.
- Semi-supervised learning using the unlabelled portion of NIH data.
- Uncertainty quantification via Monte Carlo Dropout at inference.
- Full segmentation pipeline using U-Net for lesion delineation.

---

## References

1. **Wang X. et al.** (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks.* CVPR 2017. https://arxiv.org/abs/1705.02315

2. **He K. et al.** (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016. https://arxiv.org/abs/1512.03385

3. **Tan M. & Le Q.** (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019. https://arxiv.org/abs/1905.11946

4. **Selvaraju R.R. et al.** (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. https://arxiv.org/abs/1610.02391

5. **Rajpurkar P. et al.** (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.* https://arxiv.org/abs/1711.05225

---

*Built by Nada Waleed as part of an ML/Healthcare AI portfolio.*
