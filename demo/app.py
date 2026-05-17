"""
Streamlit demo for the Medical Chest X-ray Classifier.

Run:
    streamlit run demo/app.py

Features:
  - Model selector: ResNet-50 / EfficientNet-B3
  - Sample X-ray selector or file upload
  - Top-5 pathology probabilities (Plotly dark bar chart)
  - Grad-CAM heatmap overlay for the top prediction
  - Graceful fallback to untrained model + DummyChestDataset
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# Allow imports from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import io
import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

from src.dataset import ChestXray14Dataset, DummyChestDataset
from src.evaluation.gradcam import GradCAM, overlay_heatmap
from src.models import build_model
from src.preprocessing import get_transforms

# ------------------------------------------------------------------
# Page config — must be first Streamlit call
# ------------------------------------------------------------------

st.set_page_config(
    page_title="Chest X-ray Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Dark-theme CSS (matches GlucoSense AI style)
# ------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* ---- global background ---- */
    .stApp { background-color: #0e1117; color: #e0e0e0; }
    section[data-testid="stSidebar"] { background-color: #161b22; }

    /* ---- headings ---- */
    h1, h2, h3, h4 { color: #58a6ff; }

    /* ---- metric cards ---- */
    div[data-testid="metric-container"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 16px;
    }

    /* ---- info / warning / success boxes ---- */
    .stAlert { border-radius: 8px; }

    /* ---- buttons ---- */
    .stButton > button {
        background-color: #238636;
        color: white;
        border-radius: 6px;
        border: none;
        font-weight: 600;
    }
    .stButton > button:hover { background-color: #2ea043; }

    /* ---- tab styling ---- */
    button[data-baseweb="tab"] { color: #8b949e; font-weight: 600; }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #58a6ff;
        border-bottom: 2px solid #58a6ff;
    }

    /* ---- warning banner ---- */
    .demo-warning {
        background-color: #3d2c00;
        border: 1px solid #d29922;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 16px;
        color: #f0c040;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

PATHOLOGIES = ChestXray14Dataset.PATHOLOGIES
CHECKPOINTS_DIR = ROOT / "results" / "checkpoints"
DEVICE = torch.device("cpu")  # demo always runs on CPU for portability

MODEL_OPTIONS = {
    "ResNet-50": "resnet50",
    "EfficientNet-B3": "efficientnet",
}

CHECKPOINT_NAMES = {
    "resnet50": "resnet50_best.pth",
    "efficientnet": "efficientnet_best.pth",
}

# Sample images: look for any .png files in data/images/
SAMPLE_IMAGES_DIR = ROOT / "data" / "images"


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def load_model(model_key: str) -> tuple[torch.nn.Module, bool]:
    """Load model from checkpoint if available, else return untrained model.

    Returns:
        (model, checkpoint_loaded) tuple.
    """
    model = build_model(model_key, num_classes=14, pretrained=False, dropout=0.0)
    model.eval()

    ckpt_path = CHECKPOINTS_DIR / CHECKPOINT_NAMES[model_key]
    if ckpt_path.exists():
        try:
            checkpoint = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])
            return model, True
        except Exception as e:
            st.warning(f"Could not load checkpoint ({e}). Using untrained model.")
            return model, False

    return model, False


def get_sample_image_paths(max_samples: int = 10) -> list[Path]:
    """Find sample X-ray images from data/images/."""
    if not SAMPLE_IMAGES_DIR.exists():
        return []
    paths = sorted(SAMPLE_IMAGES_DIR.glob("*.png"))[:max_samples]
    return paths


def preprocess_image(pil_image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Apply val transforms and return a (1, 3, H, W) tensor."""
    transform = get_transforms("val", image_size)
    tensor = transform(pil_image.convert("RGB"))
    return tensor.unsqueeze(0)


@torch.no_grad()
def run_inference(model: torch.nn.Module, image_tensor: torch.Tensor) -> np.ndarray:
    """Return sigmoid probabilities, shape (14,)."""
    model.eval()
    logits = model(image_tensor.to(DEVICE))
    probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    return probs


def run_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    class_idx: int,
    original_image_np: np.ndarray,
) -> np.ndarray:
    """Generate and overlay a Grad-CAM heatmap."""
    cam = GradCAM(model, target_layer=model.get_cam_layer())
    try:
        heatmap = cam.generate(image_tensor, class_idx=class_idx)
        overlay = overlay_heatmap(original_image_np, heatmap, alpha=0.45)
    finally:
        cam.remove_hooks()
    return overlay


def build_bar_chart(probs: np.ndarray, top_k: int = 5) -> go.Figure:
    """Build a horizontal dark-theme Plotly bar chart for the top-k predictions."""
    top_indices = np.argsort(probs)[::-1][:top_k]
    top_labels = [PATHOLOGIES[i] for i in top_indices]
    top_probs = [float(probs[i]) for i in top_indices]

    # Colour by probability: high=red, low=teal
    colors = [
        f"rgba({int(255 * p)}, {int(80 + 80 * (1-p))}, {int(120 * (1-p))}, 0.85)"
        for p in top_probs
    ]

    fig = go.Figure(
        go.Bar(
            x=top_probs,
            y=top_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#30363d", width=1)),
            text=[f"{p:.1%}" for p in top_probs],
            textposition="outside",
            textfont=dict(color="#e0e0e0", size=13),
        )
    )

    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(color="#e0e0e0"),
        xaxis=dict(
            range=[0, 1.1],
            tickformat=".0%",
            gridcolor="#30363d",
            title="Probability",
        ),
        yaxis=dict(autorange="reversed", gridcolor="#30363d"),
        margin=dict(l=10, r=60, t=30, b=30),
        height=320,
    )

    return fig


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🫁 Chest X-ray AI")
    st.markdown("Multi-label pathology detection using deep learning.")
    st.divider()

    model_display = st.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)
    model_key = MODEL_OPTIONS[model_display]

    st.divider()
    st.markdown("**Image Input**")
    input_mode = st.radio("Source", ["Sample image", "Upload your own"], index=0)

    selected_image_path = None
    uploaded_file = None

    sample_paths = get_sample_image_paths(max_samples=10)

    if input_mode == "Sample image":
        if sample_paths:
            sample_names = [p.name for p in sample_paths]
            chosen_name = st.selectbox("Select sample", sample_names)
            selected_image_path = SAMPLE_IMAGES_DIR / chosen_name
        else:
            st.info("No sample images found. Generate dummy data first:\n\n`python data/download.py --dummy`")
    else:
        uploaded_file = st.file_uploader(
            "Upload chest X-ray (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
        )

    st.divider()
    st.markdown(
        "<small style='color:#8b949e;'>"
        "For educational purposes only.<br>"
        "Not a medical device."
        "</small>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Main content
# ------------------------------------------------------------------

st.title("Medical Chest X-ray Classifier")
st.markdown(
    "Multi-label pathology detection across 14 disease categories "
    "from the NIH ChestX-ray14 dataset."
)

# Load model
model, checkpoint_loaded = load_model(model_key)

if not checkpoint_loaded:
    st.markdown(
        '<div class="demo-warning">'
        "⚠️  <strong>Demo mode</strong> — No trained checkpoint found for "
        f"<strong>{model_display}</strong>. "
        "Predictions are from an <em>untrained</em> model and are meaningless. "
        "Train with <code>python train.py --model " + model_key + "</code> to get real results."
        "</div>",
        unsafe_allow_html=True,
    )

# Resolve the image to display
pil_image = None

if input_mode == "Sample image" and selected_image_path is not None:
    pil_image = Image.open(selected_image_path).convert("RGB")
elif input_mode == "Upload your own" and uploaded_file is not None:
    pil_image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")

if pil_image is None:
    st.info("Select a sample image or upload an X-ray to begin.")
    st.stop()

# ------------------------------------------------------------------
# Inference
# ------------------------------------------------------------------

image_tensor = preprocess_image(pil_image)
probs = run_inference(model, image_tensor)
top_idx = int(np.argmax(probs))
top_pathology = PATHOLOGIES[top_idx]
top_prob = float(probs[top_idx])

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------

tab_diag, tab_cam, tab_about = st.tabs(["Diagnosis", "Grad-CAM", "About"])

# ---- Tab 1: Diagnosis ----
with tab_diag:
    col_img, col_chart = st.columns([1, 1.6], gap="large")

    with col_img:
        st.markdown("**Input X-ray**")
        st.image(pil_image, use_column_width=True, clamp=True)

    with col_chart:
        st.markdown("**Top-5 Predicted Pathologies**")
        fig = build_bar_chart(probs, top_k=5)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Top prediction**")
        c1, c2 = st.columns(2)
        c1.metric("Pathology", top_pathology)
        c2.metric("Confidence", f"{top_prob:.1%}")

    st.divider()
    st.markdown("**All 14 pathology scores**")
    cols = st.columns(4)
    for i, (path, prob) in enumerate(zip(PATHOLOGIES, probs)):
        with cols[i % 4]:
            delta_color = "normal" if prob >= 0.5 else "off"
            st.metric(
                label=path,
                value=f"{prob:.3f}",
                delta="Positive" if prob >= 0.5 else "Negative",
                delta_color=delta_color,
            )

# ---- Tab 2: Grad-CAM ----
with tab_cam:
    st.markdown("### Grad-CAM Activation Map")
    st.markdown(
        f"Highlighting regions the model uses to predict **{top_pathology}** "
        f"(confidence: {top_prob:.1%})."
    )

    with st.spinner("Computing Grad-CAM..."):
        try:
            img_np = np.array(pil_image.resize((224, 224))).astype(np.uint8)
            # Grad-CAM needs gradients — temporarily re-enable
            with torch.enable_grad():
                cam_overlay = run_gradcam(model, image_tensor, top_idx, img_np)

            col_orig, col_cam = st.columns(2)
            with col_orig:
                st.markdown("**Original**")
                st.image(img_np, use_column_width=True)
            with col_cam:
                st.markdown(f"**Grad-CAM — {top_pathology}**")
                st.image(cam_overlay, use_column_width=True)

            st.markdown(
                "<small style='color:#8b949e;'>"
                "Red/warm regions contributed most strongly to the predicted class. "
                "Blue/cool regions had little influence."
                "</small>",
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.warning(f"Grad-CAM failed: {e}. This can happen with untrained models.")

# ---- Tab 3: About ----
with tab_about:
    st.markdown("### About This Model")

    st.markdown(
        """
        **Architecture**

        Two backbone options are available:
        - **ResNet-50** (He et al., 2016) — 25M parameters, strong baseline for medical imaging.
        - **EfficientNet-B3** (Tan & Le, 2019) — 12M parameters, compound scaling for accuracy/efficiency.

        Both models replace the ImageNet classification head with a **14-way multi-label head**
        (linear layer with no sigmoid — sigmoid is applied at inference for probabilities).

        ---

        **Dataset**

        Trained on [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC):
        - 112,120 frontal-view X-rays from 30,805 patients
        - 14 pathology labels mined via NLP from radiology reports
        - Patient-level train/val/test splits to prevent data leakage

        ---

        **Why AUC-ROC?**

        Label prevalence ranges from 0.18% (Hernia) to 17.7% (Infiltration). Accuracy is
        a misleading metric under such imbalance. AUC-ROC measures ranking quality and is
        independent of the classification threshold, matching clinical usage.

        ---

        **Grad-CAM**

        Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017) identifies the
        spatial regions that most influenced the model's prediction. Warm colours indicate
        high activation. Clinical trust in AI systems requires this kind of visual explanation.

        ---

        **Limitations**

        - Labels are NLP-mined — not radiologist-verified for each image.
        - Frontal-view only; no lateral views.
        - Not validated for clinical deployment.
        - Demo mode uses random weights if no checkpoint is available.
        """
    )
