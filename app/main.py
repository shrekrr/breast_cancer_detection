"""
app/main.py
─────────────────────────────────────────────────────────────────────────────
Mammogram — Streamlit Application Entry Point

Multi-page Streamlit app for breast cancer detection from mammograms.

Pages:
    1. Home (this file)     — overview, quick stats, navigation
    2. Analyze              — single image classification + Grad-CAM
    3. Batch Analysis       — multi-image screening + CSV export
    4. Model Performance    — training metrics dashboard

Run:
    streamlit run app/main.py

─────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

# ── Page configuration — MUST be first Streamlit call ────────────────────
st.set_page_config(
    page_title     = "Mammogram",
    page_icon      = "🔬",
    layout         = "wide",
    initial_sidebar_state = "expanded",
    menu_items={
        "Get Help":    "https://github.com/yourusername/breast-cancer-detection",
        "Report a bug":"https://github.com/yourusername/breast-cancer-detection/issues",
        "About":       "Mammogram v2.0 — Research use only. Not for clinical diagnosis.",
    },
)

# ── Global CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>

/* ── Global page background ── */
.stApp {
    background-color: #0f172a;
    color: #e2e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
}
/* Hide Streamlit's auto-generated page navigation */
[data-testid="stSidebarNav"] {
    display: none !important;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="metric-container"] label {
    color: #94a3b8 !important;
    font-size: 0.82rem !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #f1f5f9 !important;
    font-size: 1.9rem !important;
    font-weight: 700 !important;
}

/* ── Feature cards ── */
.feature-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 24px 28px;
    margin: 8px 0;
    transition: border-color 0.2s;
}
.feature-card:hover {
    border-color: #6366f1;
}
.feature-card h3 {
    font-size: 1.15rem;
    font-weight: 700;
    margin-bottom: 8px;
    color: #f1f5f9;
}
.feature-card p {
    color: #94a3b8;
    font-size: 0.88rem;
    line-height: 1.6;
}

/* ── Hero section ── */
.hero-title {
    font-size: 3.0rem;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 6px;
}
.hero-subtitle {
    font-size: 1.1rem;
    color: #94a3b8;
    text-align: center;
    margin-bottom: 4px;
}
.hero-badge {
    display: inline-block;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    color: #64748b;
    margin: 0 4px;
}

/* ── Step cards (pipeline) ── */
.step-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}
.step-number {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    font-weight: 700;
    font-size: 1.0rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 10px;
}
.step-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 4px;
}
.step-desc {
    font-size: 0.80rem;
    color: #64748b;
    line-height: 1.5;
}

/* ── Disclaimer box ── */
.disclaimer {
    background: #1c1917;
    border: 1px solid #57534e;
    border-left: 4px solid #f59e0b;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    font-size: 0.82rem;
    color: #a8a29e;
    line-height: 1.6;
}
.disclaimer strong {
    color: #f59e0b;
}

/* ── Dividers ── */
hr {
    border: none;
    border-top: 1px solid #1e293b;
    margin: 24px 0;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.88;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Sidebar navigation
# ═══════════════════════════════════════════════════════════════════════════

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
    st.page_link("pages/1_Analyze.py",          label="🔬  Analyze Image")
    st.page_link("pages/2_Batch_Analysis.py",   label="📊  Batch Screening")
    st.page_link("pages/3_Model_Performance.py", label="📈  Performance")

    st.markdown("<hr style='border-color:#334155;'>", unsafe_allow_html=True)

    st.markdown("#### ℹ️ About")
    st.caption(
        "Mammogram uses EfficientNet-B0 with CBAM attention, "
        "trained on the Mini-MIAS mammography dataset."
    )

    st.markdown("<hr style='border-color:#334155;'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.72rem; color:#475569; text-align:center;'>"
        "⚠️ Research use only.<br>Not a clinical diagnostic tool."
        "</div>",
        unsafe_allow_html=True,
    )


from src.utils.helpers       import load_config
cfg = load_config("configs/config.yaml")
BINARY_MODE = cfg.get("data", {}).get("binary_mode", False)
NUM_CLASSES = 2 if BINARY_MODE else 3

# ═══════════════════════════════════════════════════════════════════════════
#  Hero section
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<div class="hero-title">🔬 Mammogram</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Deep Learning for Mammogram Classification</div>',
    unsafe_allow_html=True,
)
st.markdown(f"""
<div style='text-align:center; margin: 8px 0 24px 0;'>
    <span class='hero-badge'>EfficientNet-B0</span>
    <span class='hero-badge'>CBAM Attention</span>
    <span class='hero-badge'>Grad-CAM++</span>
    <span class='hero-badge'>Mini-MIAS Dataset</span>
    <span class='hero-badge'>{NUM_CLASSES}-Class Classification</span>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Quick stats
# ═══════════════════════════════════════════════════════════════════════════

def get_dataset_counts() -> dict:
    """Read class counts from organized data directory."""
    if BINARY_MODE:
        counts = {"Normal": 0, "Abnormal": 0}
        data_dir = "./data"
        cls_map  = {"normal": "Normal", "benign": "Abnormal", "malignant": "Abnormal"}
    else:
        counts = {"Normal": 0, "Benign": 0, "Malignant": 0}
        data_dir = "./data"
        cls_map  = {"normal": "Normal", "benign": "Benign", "malignant": "Malignant"}

    for cls_dir, cls_name in cls_map.items():
        folder = os.path.join(data_dir, cls_dir)
        if os.path.isdir(folder):
            count = len([
                f for f in os.listdir(folder)
                if f.lower().endswith((".pgm", ".png", ".jpg"))
            ])
            counts[cls_name] += count
    return counts


def get_checkpoint_info() -> dict:
    """Read best checkpoint metadata."""
    import torch
    ckpt_path = "./checkpoints/best_model.pth"
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            return {
                "exists":    True,
                "epoch":     ckpt.get("epoch",  "—"),
                "auc":       f"{ckpt.get('metric', 0):.4f}",
                "timestamp": ckpt.get("timestamp", "—"),
            }
        except Exception:
            pass
    return {"exists": False, "epoch": "—", "auc": "—", "timestamp": "—"}


dataset_counts = get_dataset_counts()
ckpt_info      = get_checkpoint_info()
total_images   = sum(dataset_counts.values())
ckpt_loaded    = "✓ Loaded" if ckpt_info["exists"] else "Not found"

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("📷 Total Images",  total_images if total_images > 0 else "—")
with col2:
    st.metric("🟢 Normal",   dataset_counts["Normal"]    or "—")
with col3:
    st.metric("🟡 Benign",   dataset_counts["Benign"]    or "—")
with col4:
    st.metric("🔴 Malignant", dataset_counts["Malignant"] or "—")
with col5:
    st.metric("🏆 Best AUC", ckpt_info["auc"])

st.markdown("<hr>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Feature cards
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("### 🛠️ Features")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown("""
    <div class='feature-card'>
        <h3>🔬 Single Image Analysis</h3>
        <p>
            Upload a PGM or PNG mammogram for instant AI-powered classification.
            Generates a Grad-CAM++ heatmap highlighting suspicious regions,
            probability bar chart, and BI-RADS equivalent guidance.
        </p>
        <p style='margin-top:12px;'><a href='/1_Analyze' style='color:#818cf8;'>→ Go to Analyze</a></p>
    </div>
    """, unsafe_allow_html=True)

with col_b:
    st.markdown("""
    <div class='feature-card'>
        <h3>📊 Batch Screening</h3>
        <p>
            Upload multiple mammograms simultaneously for bulk classification.
            Results include a summary dashboard, per-image predictions with
            confidence scores, high-risk flags, and a downloadable CSV report.
        </p>
        <p style='margin-top:12px;'><a href='/2_Batch_Analysis' style='color:#818cf8;'>→ Go to Batch</a></p>
    </div>
    """, unsafe_allow_html=True)

with col_c:
    st.markdown("""
    <div class='feature-card'>
        <h3>📈 Model Performance</h3>
        <p>
            View the complete model evaluation: ROC curves, confusion matrix,
            training history (loss, accuracy, AUC per epoch), sensitivity &
            specificity, and Grad-CAM examples per class.
        </p>
        <p style='margin-top:12px;'><a href='/3_Model_Performance' style='color:#818cf8;'>→ Go to Performance</a></p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Pipeline steps
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("### ⚙️ How It Works")

steps = [
    ("1", "📥 Input",          "Upload PGM or PNG mammogram from the MIAS dataset or clinical source"),
    ("2", "🔧 Preprocess",     "CLAHE contrast enhancement + breast ROI extraction + 224×224 resize"),
    ("3", "🧠 EfficientNet",   "EfficientNet-B0 with CBAM Channel+Spatial attention extracts features"),
    ("4", "🎯 Classify",       "Custom head: Dropout → Linear → BN → ReLU → Linear → Softmax (3 classes)"),
    ("5", "🗺️ Grad-CAM++",    "Second-order gradient CAM highlights suspicious regions on the image"),
    ("6", "📋 Report",         "BI-RADS equivalent label, probability chart, clinical guidance, download"),
]

cols = st.columns(len(steps))
for col, (num, title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"""
        <div class='step-card'>
            <div class='step-number'>{num}</div>
            <div class='step-title'>{title}</div>
            <div class='step-desc'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Model architecture table
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("### 🏗️ Model Architecture")

col_arch1, col_arch2 = st.columns(2)

with col_arch1:
    st.markdown("**EfficientNet-B0 + CBAM (Primary)**")
    st.table({
        "Component":  ["Backbone",         "Attention", "Head",                        "Loss",           "Optimizer",      "Scheduler"],
        "Detail":     ["EfficientNet-B0",   "CBAM",     "Dropout→Linear(1280→256)→BN→ReLU→Linear(256→3)", "Focal (γ=2.0)", "AdamW", "Warmup+Cosine"],
    })

with col_arch2:
    st.markdown("**Ensemble (Optional)**")
    st.table({
        "Model":   ["EfficientNet-B0", "ResNet-50",  "DenseNet-121"],
        "Weight":  ["40%",             "30%",        "30%"],
        "Params":  ["5.3M",            "23.5M",      "7.0M"],
        "Pretrained":["ImageNet",      "ImageNet",   "ImageNet"],
    })


# ═══════════════════════════════════════════════════════════════════════════
#  Setup instructions
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("### 🚀 Quick Start")

with st.expander("📋 Setup Instructions (click to expand)", expanded=False):
    st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up dataset
#    → Download from: https://www.kaggle.com/datasets/kmader/mias-mammography
#    → Extract archive.zip
#    → Copy .pgm files from all-mias/ → data/raw/
#    → Copy Info.txt → data/raw/Info.txt

# 3. Organize dataset
python scripts/setup_data.py

# 4. Verify and preview
python scripts/setup_data.py --verify
python scripts/setup_data.py --stats
python scripts/setup_data.py --preview

# 5. Train model
python scripts/train.py --backbone efficientnet_b0 --epochs 50

# 6. Evaluate
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth

# 7. Single image prediction
python scripts/predict.py --image data/raw/mdb001.pgm

# 8. Launch this app
streamlit run app/main.py
    """, language="bash")


# ═══════════════════════════════════════════════════════════════════════════
#  Checkpoint status
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("### 🗂️ System Status")

status_cols = st.columns(4)

# Dataset
dataset_ok = total_images > 0
with status_cols[0]:
    icon   = "✅" if dataset_ok else "❌"
    status = f"{total_images} images" if dataset_ok else "Not found"
    st.markdown(f"""
    <div style='background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center;'>
        <div style='font-size:1.8rem;'>{icon}</div>
        <div style='font-weight:700; color:#f1f5f9; font-size:0.9rem;'>Dataset</div>
        <div style='color:#64748b; font-size:0.78rem;'>{status}</div>
    </div>
    """, unsafe_allow_html=True)

# Checkpoint
with status_cols[1]:
    ckpt_ok = ckpt_info["exists"]
    icon    = "✅" if ckpt_ok else "⚠️"
    status  = f"Epoch {ckpt_info['epoch']} | AUC {ckpt_info['auc']}" if ckpt_ok else "Train first"
    st.markdown(f"""
    <div style='background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center;'>
        <div style='font-size:1.8rem;'>{icon}</div>
        <div style='font-weight:700; color:#f1f5f9; font-size:0.9rem;'>Checkpoint</div>
        <div style='color:#64748b; font-size:0.78rem;'>{status}</div>
    </div>
    """, unsafe_allow_html=True)

# GPU
import torch
gpu_available = torch.cuda.is_available()
with status_cols[2]:
    icon   = "✅" if gpu_available else "ℹ️"
    status = torch.cuda.get_device_name(0) if gpu_available else "CPU mode"
    st.markdown(f"""
    <div style='background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center;'>
        <div style='font-size:1.8rem;'>{icon}</div>
        <div style='font-weight:700; color:#f1f5f9; font-size:0.9rem;'>GPU</div>
        <div style='color:#64748b; font-size:0.78rem;'>{status}</div>
    </div>
    """, unsafe_allow_html=True)

# Reports
reports_ok = os.path.isdir("./reports") and len(os.listdir("./reports")) > 0
with status_cols[3]:
    n_reports = len(os.listdir("./reports")) if os.path.isdir("./reports") else 0
    icon   = "✅" if reports_ok else "ℹ️"
    status = f"{n_reports} files" if reports_ok else "Empty — train first"
    st.markdown(f"""
    <div style='background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center;'>
        <div style='font-size:1.8rem;'>{icon}</div>
        <div style='font-weight:700; color:#f1f5f9; font-size:0.9rem;'>Reports</div>
        <div style='color:#64748b; font-size:0.78rem;'>{status}</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Disclaimer
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div class='disclaimer'>
    <strong>⚠️ Clinical Disclaimer:</strong>
    Mammogram is a <strong>research prototype</strong> developed for educational
    and academic purposes using the publicly available Mini-MIAS dataset.
    It has <strong>not</strong> been validated for clinical use, regulatory approval,
    or patient care. Predictions from this system <strong>must not</strong> be used
    as a substitute for professional medical diagnosis by a qualified radiologist.
    All medical decisions should be made by licensed healthcare professionals.
</div>
""", unsafe_allow_html=True)

st.markdown(
    "<div style='text-align:center; color:#334155; font-size:0.72rem; margin-top:20px;'>"
    "Mammogram v2.0 | Built with PyTorch, Streamlit, EfficientNet-B0 | Mini-MIAS Dataset"
    "</div>",
    unsafe_allow_html=True,
)