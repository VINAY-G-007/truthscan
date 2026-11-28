"""TruthScan AI — Explainable AI-Generated Image Detection (Streamlit App)."""

import gc
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from src.explain import gradcam, overlay, vit_rollout
from src.model import FreqBranch, TruthScan

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "truthscan.pt"
RESULTS_PATH = ROOT / "results.json"
LABELS = ["Real", "AI-generated"]
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

st.set_page_config(
    page_title="TruthScan AI — Explainable Image Forensics",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_model() -> TruthScan:
    """Load trained TruthScan fusion weights once per server process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")
    torch.set_num_threads(2)
    net = TruthScan("fusion", pretrained=False)
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return net


@st.cache_data
def load_results():
    """Load held-out CIFAKE evaluation metrics if present."""
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return None


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] image array to uint8."""
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def preprocess_image(img: Image.Image) -> torch.Tensor:
    """Match Kaggle CIFAKE training preprocessing: 32x32 Lanczos -> 224x224 bicubic."""
    small = np.asarray(img.resize((32, 32), Image.LANCZOS), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0)
    return F.interpolate(
        tensor, size=224, mode="bicubic", align_corners=False
    ).clamp(0, 1)


with st.sidebar:
    st.header("TruthScan AI")
    st.write(
        "Tri-branch explainable image forensics combining **EfficientNet-B0**, "
        "**ViT-Tiny**, and a **2D FFT** frequency CNN."
    )
    st.markdown("**Dataset:** CIFAKE (Real CIFAR-10 vs. Stable Diffusion)")
    st.markdown("**Input pipeline:** 32×32 resize → 224×224 bicubic")
    #st.markdown("**Portfolio:** [vinayg.in/projects/truthscan](https://vinayg.in/projects/truthscan/)")
    st.divider()
    st.caption(
        "Limitations: Trained on 32×32 CIFAKE imagery. Outputs serve as forensic "
        "indicators for similar imagery rather than definitive proof."
    )

st.title("TruthScan AI — Explainable Image Forensics")
st.caption(
    "Upload an image to classify whether it is Real or AI-generated and inspect "
    "Grad-CAM, ViT attention rollout, and 2D FFT spectral explanations."
)

uploaded = st.file_uploader(
    "Choose an image (PNG, JPG, JPEG, WEBP — max 5 MB)",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        st.error("Image exceeds the 5 MB upload limit. Please upload a smaller image.")
        st.stop()

    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("Could not decode the uploaded file as a valid image.")
        st.stop()

    col_prev, col_ctrl = st.columns([1, 2])
    with col_prev:
        st.image(image, caption="Uploaded image", width=220)
    with col_ctrl:
        st.write(f"**Resolution:** {image.width} × {image.height} px")
        st.write("**Pipeline:** 32×32 Lanczos → 224×224 Bicubic → Tri-branch Fusion")
        analyze = st.button("Analyse image", type="primary")

    if analyze:
        with st.spinner("Running CNN + ViT + FFT inference and generating forensic maps..."):
            net = load_model()
            x = preprocess_image(image)
            with torch.no_grad():
                probs = net(x).softmax(1)[0]
            cls = int(probs.argmax())
            confidence = float(probs[cls])
            real_prob = float(probs[0])
            ai_prob = float(probs[1])

            base = x[0].permute(1, 2, 0).numpy()
            cam_map = to_uint8(overlay(base, gradcam(net, x, cls)))
            att_map = to_uint8(overlay(base, vit_rollout(net, x)))
            spec = FreqBranch.spectrum(x)[0, 0].numpy()
            spec_img = to_uint8((spec - spec.min()) / (spec.max() - spec.min() + 1e-8))
            gc.collect()

        st.subheader("Forensic Report")
        if LABELS[cls] == "AI-generated":
            st.error(f"**Verdict: Likely AI-generated** ({confidence * 100:.1f}% confidence)")
        else:
            st.success(f"**Verdict: Likely Real** ({confidence * 100:.1f}% confidence)")

        st.progress(confidence)
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", LABELS[cls])
        m2.metric("Real Probability", f"{real_prob * 100:.1f}%")
        m3.metric("AI-generated Probability", f"{ai_prob * 100:.1f}%")

        st.subheader("Visual Explanations")
        v1, v2, v3 = st.columns(3)
        v1.image(cam_map, caption="Grad-CAM (EfficientNet-B0 CNN)", width="stretch")
        v2.image(att_map, caption="ViT Attention Rollout (Global Context)", width="stretch")
        v3.image(spec_img, caption="2D FFT Log-Magnitude Spectrum", width="stretch")

results = load_results()
if results:
    st.divider()
    st.subheader("Held-out CIFAKE Test Benchmark")
    names = {
        "fusion": "CNN + ViT + FFT (Fusion)",
        "cnn": "CNN only (EfficientNet-B0)",
        "vit": "ViT only (ViT-Tiny)",
        "freq": "FFT only (FreqBranch)",
    }
    table_lines = [
        "| Model | Accuracy | F1 Score | ROC-AUC |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k in names:
        if k in results:
            acc = f"{results[k]['acc'] * 100:.2f}%"
            f1 = f"{results[k]['f1'] * 100:.2f}%"
            auc = f"{results[k]['auc'] * 100:.2f}%"
            label = f"**{names[k]}**" if k == "fusion" else names[k]
            table_lines.append(f"| {label} | {acc} | {f1} | {auc} |")
    st.markdown("\n".join(table_lines))
