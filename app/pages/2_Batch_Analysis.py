"""
app/pages/2_Batch_Analysis.py
─────────────────────────────────────────────────────────────────────────────
Batch mammogram screening page.

Features:
  - Upload multiple images simultaneously
  - Progress bar during inference
  - Summary metrics: total, per-class counts, high-risk alerts
  - Per-image results table with sortable columns
  - Pie chart of class distribution
  - Downloadable CSV report
─────────────────────────────────────────────────────────────────────────────
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import io
import json
import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

from src.data.augmentations  import get_transforms
from src.data.preprocessing  import preprocess_mammogram
from src.models              import build_model
from src.utils.helpers       import load_config

cfg = load_config("configs/config.yaml")
NUM_CLASSES = cfg.get("model", {}).get("num_classes", 3)
HIDDEN_DIM  = cfg.get("model", {}).get("hidden_dim", 256)

if NUM_CLASSES == 2:
    CLASS_NAMES = ["Normal", "Abnormal"]
    CLASS_ICONS = {"Normal": "🟢", "Abnormal": "🔴"}
else:
    CLASS_NAMES = ["Normal", "Benign", "Malignant"]
    CLASS_ICONS = {"Normal": "🟢", "Benign": "🟡", "Malignant": "🔴"}

st.set_page_config(page_title="Batch | Mammogram", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp { background:#0f172a; color:#e2e8f0; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#1e293b,#0f172a); }
[data-testid="stSidebar"] * { color:#cbd5e1 !important; }
[data-testid="stSidebarNav"] { display: none !important; }
[data-testid="metric-container"] {
    background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px 16px;
}
[data-testid="stDataFrame"] { background:#1e293b; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────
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

    st.markdown("## ⚙️ Settings")
    checkpoint = st.text_input("Checkpoint", "checkpoints/best_model.pth")
    backbone   = st.selectbox("Backbone", ["efficientnet_b0", "resnet50", "densenet121"])
    threshold  = st.slider("High-risk threshold (%)", 30, 90, 50, 5,
                           help="Predictions above this confidence are flagged as high risk")
    apply_clahe = st.checkbox("CLAHE", value=True)
    extract_roi = st.checkbox("ROI extraction", value=True)
    st.markdown("---")
    st.caption("High-risk flagging applies to Malignant predictions above threshold.")


# ── Model loading ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_model_cached(ckpt: str, bb: str):
    loaded = False
    if os.path.exists(ckpt):
        try:
            state_dict = torch.load(ckpt, map_location="cpu")
            state = state_dict.get("model", state_dict)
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
            st.warning(f"Checkpoint: {e}")
            model = build_model(bb, num_classes=NUM_CLASSES, pretrained=False, dropout=0.0, hidden_dim=HIDDEN_DIM)
    else:
        model = build_model(bb, num_classes=NUM_CLASSES, pretrained=False, dropout=0.0, hidden_dim=HIDDEN_DIM)
    return model.eval()


model     = load_model_cached(checkpoint, backbone)
transform = get_transforms("val", image_size=224)


# ── Page header ───────────────────────────────────────────────────────────
st.title("📊 Batch Mammogram Screening")
st.caption("Upload multiple mammograms for bulk AI-powered classification and risk stratification.")

# ── File uploader ─────────────────────────────────────────────────────────
files = st.file_uploader(
    "Upload mammograms (multiple files)",
    type=["pgm", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
    help="Upload multiple images for batch processing.",
)

if not files:
    st.info("📤 Upload one or more mammogram images above to begin batch analysis.")
    st.markdown("""
    **Batch analysis provides:**
    - Per-image predictions with confidence scores
    - High-risk flags for Malignant predictions above threshold
    - Class distribution summary chart
    - Downloadable CSV report for record-keeping
    """)
    st.stop()

st.markdown(f"**{len(files)} image(s) ready for analysis.**")

run_btn = st.button("🔍 Run Batch Analysis", type="primary", use_container_width=False)

if not run_btn:
    st.info("Click **Run Batch Analysis** to start processing all uploaded images.")
    st.stop()


# ── Batch inference ───────────────────────────────────────────────────────
results     = []
progress_bar = st.progress(0, text="Starting analysis...")
status_text  = st.empty()
total = len(files)

for i, f in enumerate(files):
    status_text.text(f"Analyzing {f.name}  ({i+1}/{total})")

    try:
        pil_img = Image.open(f)
        if pil_img.mode in ("I;16", "I"):
            arr = np.array(pil_img, dtype=np.float32)
            arr = (arr / arr.max() * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
        img_np = np.array(pil_img.convert("RGB"), dtype=np.uint8)

        proc = preprocess_mammogram(
            img_np,
            apply_clahe = apply_clahe,
            extract_roi = extract_roi,
        )
        tensor = transform(image=proc)["image"].unsqueeze(0)

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)[0].numpy()

        pred_idx   = int(probs.argmax())
        pred_class = CLASS_NAMES[pred_idx]
        conf       = float(probs[pred_idx])
        flag       = (pred_class in ["Malignant", "Abnormal"] and conf * 100 >= threshold)

        res_dict = {
            "File":          f.name,
            "Prediction":    pred_class,
            "Confidence %":  round(conf * 100, 2),
        }
        for j, name in enumerate(CLASS_NAMES):
            res_dict[f"P({name}) %"] = round(probs[j] * 100, 2)
            
        res_dict["High Risk"] = "⚠️ YES" if flag else "NO"
        results.append(res_dict)

    except Exception as e:
        err_dict = {
            "File": f.name, "Prediction": "ERROR",
            "Confidence %": 0,
        }
        for name in CLASS_NAMES:
             err_dict[f"P({name}) %"] = 0
             
        err_dict["High Risk"] = "UNKNOWN"
        results.append(err_dict)

    progress_bar.progress((i + 1) / total, text=f"Processed {i+1}/{total}")

progress_bar.empty()
status_text.empty()

df = pd.DataFrame(results)


# ── Summary metrics ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Summary")

valid = df[df["Prediction"] != "ERROR"]
n_total     = len(df)
n_normal    = (valid["Prediction"] == "Normal").sum()
n_benign    = (valid["Prediction"] == "Benign").sum()
n_malignant = (valid["Prediction"] == "Malignant").sum()
n_highrisk  = (valid["High Risk"] == "⚠️ YES").sum()
n_error     = (df["Prediction"] == "ERROR").sum()

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("📷 Total",     n_total)
c2.metric("🟢 Normal",    n_normal)
c3.metric("🟡 Benign",    n_benign)
c4.metric("🔴 Malignant", n_malignant)
c5.metric("⚠️ High Risk", n_highrisk)
c6.metric("❌ Errors",    n_error)

st.markdown("---")


# ── Charts ────────────────────────────────────────────────────────────────
chart_col, table_col = st.columns([1, 2], gap="large")

with chart_col:
    st.markdown("#### Class Distribution")
    if not valid.empty:
        counts = [(valid["Prediction"] == name).sum() for name in CLASS_NAMES]
        labels = CLASS_NAMES
        colors = ["#4ade80", "#fbbf24", "#f87171"][:NUM_CLASSES]
        explode = [0.03, 0.08] if NUM_CLASSES == 2 else [0.03, 0.03, 0.08]

        fig, ax = plt.subplots(figsize=(5, 5), facecolor="#1e293b")
        wedges, texts, autotexts = ax.pie(
            counts,
            labels   = labels,
            autopct  = lambda p: f"{p:.1f}%\n({int(round(p*n_total/100))})" if p > 0 else "",
            colors   = colors,
            explode  = explode,
            startangle = 140,
            textprops  = {"color": "white", "fontsize": 10},
            wedgeprops = {"linewidth": 2, "edgecolor": "#0f172a"},
        )
        for autotext in autotexts:
            autotext.set_fontsize(9)
            autotext.set_color("white")
        ax.set_facecolor("#1e293b")
        fig.patch.set_facecolor("#1e293b")
        ax.set_title("Prediction Distribution", color="white", fontsize=11, pad=14)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

with table_col:
    st.markdown("#### Results Table")

    # Color-code prediction column
    def style_prediction(val):
        color_map = {
            "Normal":    "color: #4ade80; font-weight:600;",
            "Benign":    "color: #fbbf24; font-weight:600;",
            "Malignant": "color: #f87171; font-weight:700;",
            "Abnormal":  "color: #f87171; font-weight:700;",
            "ERROR":     "color: #94a3b8;",
        }
        return color_map.get(val, "")

    def style_highrisk(val):
        if val == "⚠️ YES":
            return "background-color:#450a0a; color:#f87171; font-weight:700;"
        return ""

    styled = df.style.map(style_prediction, subset=["Prediction"])
    styled = styled.map(style_highrisk,     subset=["High Risk"])

    st.dataframe(
        styled,
        use_container_width = True,
        height              = 400,
    )


# ── Download ──────────────────────────────────────────────────────────────
st.markdown("---")
dl1, dl2, _ = st.columns([1, 1, 2])

with dl1:
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        label     = "⬇️ Download CSV",
        data      = csv_buf.getvalue(),
        file_name = "batch_predictions.csv",
        mime      = "text/csv",
    )

with dl2:
    summary = {
        "total": n_total, "normal": int(n_normal), "benign": int(n_benign),
        "malignant": int(n_malignant), "high_risk": int(n_highrisk),
        "threshold_pct": threshold,
    }
    st.download_button(
        label     = "⬇️ Download Summary (JSON)",
        data      = json.dumps(summary, indent=2),
        file_name = "batch_summary.json",
        mime      = "application/json",
    )

st.markdown(
    "<div style='font-size:0.76rem;color:#334155;text-align:center;margin-top:12px;'>"
    "⚠️ Research use only — not for clinical diagnosis."
    "</div>",
    unsafe_allow_html=True,
)