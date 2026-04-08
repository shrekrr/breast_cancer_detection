"""
app/pages/1_Analyze.py
─────────────────────────────────────────────────────────────────────────────
Single mammogram analysis page.

Features:
  - Upload PGM / PNG / JPG mammogram
  - CLAHE preprocessing + ROI extraction toggles
  - Backbone selector + checkpoint loader
  - Grad-CAM / Grad-CAM++ method selector
  - Prediction card: class, confidence, BI-RADS equivalent
  - Three-panel view: Enhanced | Heatmap | Overlay
  - Probability bar chart
  - Download Grad-CAM image
─────────────────────────────────────────────────────────────────────────────
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import io
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn.functional as F

from src.utils.helpers       import load_config
from src.utils.logger        import get_logger
from src.data.augmentations  import get_transforms
from src.data.preprocessing  import preprocess_mammogram, overlay_gradcam
from src.models              import build_model, EnsembleModel
from src.explainability.gradcam import GradCAMPlusPlus, GradCAM, overlay_cam

logger = get_logger("Analyze", log_dir="./logs")

cfg = load_config("configs/config.yaml")
NUM_CLASSES = cfg.get("model", {}).get("num_classes", 3)
HIDDEN_DIM  = cfg.get("model", {}).get("hidden_dim", 256)

if NUM_CLASSES == 2:
    CLASS_NAMES  = ["Normal", "Abnormal"]
    CLASS_ICONS  = {0: "✅", 1: "🚨"}
    BIRADS       = {
        "Normal":    "BI-RADS 1 — Negative",
        "Abnormal":  "BI-RADS 4/5 — Suspicious / Highly Suggestive",
    }
    GUIDANCE     = {
        "Normal":    "No suspicious findings detected. Routine annual screening recommended.",
        "Abnormal":  "Suspicious features identified. Immediate radiologist review required. Biopsy workup strongly recommended.",
    }
    CARD_COLORS  = {
        "Normal":    ("#052e16", "#4ade80", "#166534"),
        "Abnormal":  ("#450a0a", "#f87171", "#991b1b"),
    }
else:
    CLASS_NAMES  = ["Normal", "Benign", "Malignant"]
    CLASS_ICONS  = {0: "✅", 1: "⚠️", 2: "🚨"}
    BIRADS       = {
        "Normal":    "BI-RADS 1 — Negative",
        "Benign":    "BI-RADS 3 — Probably Benign",
        "Malignant": "BI-RADS 4/5 — Suspicious / Highly Suggestive",
    }
    GUIDANCE     = {
        "Normal":    "No suspicious findings detected. Routine annual screening recommended.",
        "Benign":    "Non-cancerous findings. Short-interval follow-up (6 months) advised. Ultrasound correlation may be useful.",
        "Malignant": "Suspicious malignant features identified. Immediate radiologist review required. Biopsy workup strongly recommended.",
    }
    CARD_COLORS  = {
        "Normal":    ("#052e16", "#4ade80", "#166534"),
        "Benign":    ("#422006", "#fbbf24", "#92400e"),
        "Malignant": ("#450a0a", "#f87171", "#991b1b"),
    }

st.set_page_config(page_title="Analyze | Mammogram", page_icon="🔬", layout="wide")

# ── Shared dark CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background:#0f172a; color:#e2e8f0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#1e293b,#0f172a); }
[data-testid="stSidebar"] * { color:#cbd5e1 !important; }
[data-testid="stSidebarNav"] { display: none !important; }
.result-card {
    border-radius: 14px;
    padding: 20px 28px;
    text-align: center;
    margin-bottom: 18px;
}
.pred-class   { font-size:2.2rem; font-weight:900; }
.pred-conf    { font-size:1.1rem; font-weight:600; margin-top:4px; opacity:0.85; }
.birads-label { font-size:0.88rem; margin-top:6px; opacity:0.7; font-style:italic; }
.guidance-box {
    background:#1e293b;
    border:1px solid #334155;
    border-radius:10px;
    padding:14px 18px;
    font-size:0.88rem;
    color:#cbd5e1;
    line-height:1.7;
}
.img-label {
    text-align:center;
    font-size:0.82rem;
    color:#64748b;
    margin-top:5px;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar controls ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
        <div style='font-size:2.8rem;'>🔬</div>
        <div style='font-size:1.2rem; font-weight:800; color:#f1f5f9;'>Mammogram</div>
        <div style='font-size:0.75rem; color:#64748b; margin-top:2px;'>v2.0 — Research Edition</div>
    </div>
    <hr style='border-color:#334155; margin: 12px 0;'>
    """, unsafe_allow_html=True)

    st.markdown("#### 🗺️ Navigation")
    st.page_link("main.py",                     label="🏠  Home")
    st.page_link("pages/1_Analyze.py",           label="🔬  Analyze Image")
    st.page_link("pages/2_Batch_Analysis.py",    label="📊  Batch Screening")
    st.page_link("pages/3_Model_Performance.py", label="📈  Performance")

    st.markdown("<hr style='border-color:#334155;'>", unsafe_allow_html=True)

    st.markdown("## 🔧 Settings")
    st.markdown("---")

    st.markdown("#### Model")
    checkpoint = st.text_input("Checkpoint path", "checkpoints/best_model.pth")
    backbone   = st.selectbox("Backbone", ["efficientnet_b0", "resnet50", "densenet121"])
    cam_method = st.radio("CAM method", ["Grad-CAM++", "Grad-CAM"])

    st.markdown("#### Preprocessing")
    apply_clahe = st.checkbox("CLAHE enhancement", value=True)
    extract_roi = st.checkbox("ROI extraction",    value=True)
    cam_alpha   = st.slider("Heatmap opacity", 0.1, 0.9, 0.45, 0.05)
    image_size  = st.selectbox("Input size", [224, 256, 320], index=0)

    st.markdown("---")
    st.caption("Tip: Toggle CLAHE off to see raw mammogram predictions.")


# ── Model loading ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_model_cached(ckpt_path: str, bb: str) -> tuple:
    loaded = False
    if os.path.exists(ckpt_path):
        try:
            ckpt  = torch.load(ckpt_path, map_location="cpu")
            state = ckpt.get("model", ckpt)
            # Auto-detect ensemble checkpoint
            if any(k.startswith("models.") for k in state.keys()):
                from src.models import EnsembleModel
                model = EnsembleModel(
                    model_names=["efficientnet_b0", "resnet50", "densenet121"],
                    weights=[0.4, 0.3, 0.3],
                    num_classes=NUM_CLASSES, pretrained=False, dropout=0.3,
                    hidden_dim=HIDDEN_DIM,
                )
            else:
                model = build_model(bb, num_classes=NUM_CLASSES, pretrained=False, dropout=0.0, hidden_dim=HIDDEN_DIM)
            model.load_state_dict(state)
            loaded = True
        except Exception as e:
            st.warning(f"Checkpoint load failed: {e}")
            model = build_model(bb, num_classes=NUM_CLASSES, pretrained=False, dropout=0.0, hidden_dim=HIDDEN_DIM)
    else:
        model = build_model(bb, num_classes=NUM_CLASSES, pretrained=False, dropout=0.0, hidden_dim=HIDDEN_DIM)
    return model.eval(), loaded


model, model_loaded = load_model_cached(checkpoint, backbone)

if not model_loaded:
    st.warning(
        "⚠️ No valid checkpoint found. "
        "Running with random weights — predictions will not be meaningful. "
        "Train a model first with `python scripts/train.py`."
    )


# ── Page header ───────────────────────────────────────────────────────────
st.title("🔬 Mammogram Analysis")
st.caption("Upload a mammogram image to generate an AI-powered classification with visual explanation.")


# ── File uploader ─────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Drop a mammogram image here (.pgm, .png, .jpg, .jpeg)",
    type=["pgm", "png", "jpg", "jpeg"],
    help="Supports Mini-MIAS .pgm files and standard image formats.",
)

if not uploaded:
    # Placeholder instructions
    st.info("📤 Upload a mammogram above to begin analysis.")
    st.markdown("""
    **Supported formats:**
    - `.pgm` — Native Mini-MIAS format (1024×1024, 8-bit or 16-bit grayscale)
    - `.png` / `.jpg` / `.jpeg` — Standard image formats

    **What you'll get:**
    - Predicted class (Normal / Benign / Malignant)
    - Confidence score and probability distribution
    - Grad-CAM++ heatmap highlighting suspicious regions
    - BI-RADS equivalent classification
    - Clinical guidance notes
    """)
    st.stop()


# ── Load and preprocess image ─────────────────────────────────────────────
try:
    pil_img = Image.open(uploaded)
    if pil_img.mode in ("I;16", "I"):
        arr     = np.array(pil_img, dtype=np.float32)
        arr     = (arr / arr.max() * 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
    original_np = np.array(pil_img.convert("RGB"), dtype=np.uint8)
except Exception as e:
    st.error(f"Failed to load image: {e}")
    st.stop()

with st.spinner("Preprocessing mammogram..."):
    try:
        processed_np = preprocess_mammogram(
            original_np,
            apply_clahe = apply_clahe,
            extract_roi = extract_roi,
        )
    except Exception as e:
        st.warning(f"Preprocessing partial failure: {e}. Using resized original.")
        processed_np = cv2.resize(original_np, (512, 512))

transform = get_transforms("val", image_size=image_size)
tensor    = transform(image=processed_np)["image"].unsqueeze(0)


# ── Inference ─────────────────────────────────────────────────────────────
with st.spinner("Running inference..."):
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].numpy()

pred_idx   = int(probs.argmax())
pred_class = CLASS_NAMES[pred_idx]
confidence = float(probs[pred_idx])


# ── Grad-CAM ──────────────────────────────────────────────────────────────
with st.spinner(f"Generating {cam_method} explanation..."):
    try:
        ExplainerClass = GradCAMPlusPlus if "++" in cam_method else GradCAM
        explainer      = ExplainerClass(model)
        cam, _         = explainer.generate(tensor.clone(), class_idx=pred_idx)
        explainer.remove_hooks()
        proc_224 = cv2.resize(processed_np, (224, 224))
        cam_overlay = overlay_cam(proc_224, cam, alpha=cam_alpha)
    except Exception as e:
        st.warning(f"{cam_method} failed: {e}")
        cam         = np.zeros((224, 224), dtype=np.float32)
        proc_224    = cv2.resize(processed_np, (224, 224))
        cam_overlay = proc_224.copy()


# ── Prediction card ───────────────────────────────────────────────────────
bg_color, text_color, border_color = CARD_COLORS[pred_class]
icon = CLASS_ICONS.get(pred_idx, "")

st.markdown(f"""
<div class='result-card' style='background:{bg_color}; border:2px solid {border_color};'>
    <div class='pred-class' style='color:{text_color};'>{icon} {pred_class.upper()}</div>
    <div class='pred-conf'  style='color:{text_color};'>Confidence: {confidence*100:.1f}%</div>
    <div class='birads-label' style='color:{text_color};'>{BIRADS[pred_class]}</div>
</div>
""", unsafe_allow_html=True)


# ── Image panels ──────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3, gap="small")

with col1:
    st.image(
        cv2.resize(processed_np, (224, 224)),
        use_container_width=True,
        caption="",
    )
    st.markdown("<div class='img-label'>CLAHE Enhanced</div>", unsafe_allow_html=True)

with col2:
    cam_uint8   = np.uint8(255 * np.clip(cam, 0, 1))
    cam_224     = cv2.resize(cam_uint8, (224, 224))
    heatmap_bgr = cv2.applyColorMap(cam_224, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    st.image(heatmap_rgb, use_container_width=True, caption="")
    st.markdown(f"<div class='img-label'>{cam_method} Heatmap</div>", unsafe_allow_html=True)

with col3:
    st.image(cam_overlay, use_container_width=True, caption="")
    st.markdown("<div class='img-label'>Overlay</div>", unsafe_allow_html=True)


# ── Probability chart + guidance ─────────────────────────────────────────
chart_col, guide_col = st.columns([1, 1], gap="medium")

with chart_col:
    st.markdown("#### Probability Distribution")
    fig, ax = plt.subplots(figsize=(5, 2.8), facecolor="#1e293b")
    ax.set_facecolor("#111827")

    bar_colors = ["#4ade80", "#fbbf24", "#f87171"][:NUM_CLASSES]
    bars = ax.barh(
        CLASS_NAMES,
        probs * 100,
        color   = bar_colors,

        height  = 0.52,
        edgecolor = "none",
    )
    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", color="#9ca3af", fontsize=9)
    ax.tick_params(colors="#9ca3af", labelsize=9)
    ax.spines[["top","right","left","bottom"]].set_visible(False)
    ax.set_facecolor("#111827")

    for bar, p in zip(bars, probs):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{p*100:.1f}%",
            va="center", fontsize=9, color="white",
        )

    fig.patch.set_facecolor("#1e293b")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with guide_col:
    st.markdown("#### Clinical Guidance")
    st.markdown(
        f"<div class='guidance-box'>"
        f"<strong style='color:{text_color};'>{BIRADS[pred_class]}</strong><br><br>"
        f"{GUIDANCE[pred_class]}"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.78rem; color:#475569; line-height:1.7;'>
        🔴 <b>Red/Yellow areas</b> = High activation (model focuses here)<br>
        🔵 <b>Blue areas</b> = Low activation<br>
        Warm colors indicate regions influencing the prediction most.
    </div>
    """, unsafe_allow_html=True)


# ── Download button ───────────────────────────────────────────────────────
st.markdown("---")
dl_col1, dl_col2, _ = st.columns([1, 1, 2])

# Convert overlay to bytes for download
with dl_col1:
    overlay_pil = Image.fromarray(cam_overlay)
    buf = io.BytesIO()
    overlay_pil.save(buf, format="PNG")
    st.download_button(
        label     = "⬇️ Download Overlay",
        data      = buf.getvalue(),
        file_name = f"{uploaded.name.split('.')[0]}_gradcam.png",
        mime      = "image/png",
    )

with dl_col2:
    # JSON report
    import json as _json
    probs_dict = {}
    for i, name in enumerate(CLASS_NAMES):
        probs_dict[name] = f"{probs[i]*100:.2f}%"

    report = {
        "filename":    uploaded.name,
        "prediction":  pred_class,
        "confidence":  f"{confidence*100:.2f}%",
        "birads":      BIRADS[pred_class],
        "probs":       probs_dict,
        "cam_method":  cam_method,
        "backbone":    backbone,
    }
    st.download_button(
        label     = "⬇️ Download Report (JSON)",
        data      = _json.dumps(report, indent=2),
        file_name = f"{uploaded.name.split('.')[0]}_report.json",
        mime      = "application/json",
    )

st.markdown(
    "<div style='font-size:0.76rem;color:#334155;text-align:center;margin-top:10px;'>"
    "⚠️ Research use only — not for clinical diagnosis."
    "</div>",
    unsafe_allow_html=True,
)