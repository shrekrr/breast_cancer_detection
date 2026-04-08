"""
app/pages/3_Model_Performance.py
─────────────────────────────────────────────────────────────────────────────
Model performance dashboard page.

Shows:
  - Training history plots (loss, accuracy, AUC)
  - Confusion matrix (raw + normalized)
  - ROC curves
  - Test set metrics table
  - Architecture summary
  - Grad-CAM examples per class (from reports/)
─────────────────────────────────────────────────────────────────────────────
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
import numpy as np
import streamlit as st
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from src.utils.helpers import load_config
cfg = load_config("configs/config.yaml")
NUM_CLASSES = cfg.get("model", {}).get("num_classes", 3)

if NUM_CLASSES == 2:
    CLASS_NAMES = ["normal", "abnormal"]
    CLASS_NAMES_DISPLAY = ["Normal", "Abnormal"]
else:
    CLASS_NAMES = ["normal", "benign", "malignant"]
    CLASS_NAMES_DISPLAY = ["Normal", "Benign", "Malignant"]

st.set_page_config(
    page_title = "Performance | Mammogram",
    page_icon  = "📈",
    layout     = "wide",
)

st.markdown("""
<style>
.stApp { background:#0f172a; color:#e2e8f0; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#1e293b,#0f172a); }
[data-testid="stSidebar"] * { color:#cbd5e1 !important; }
[data-testid="stSidebarNav"] { display: none !important; }
[data-testid="metric-container"] {
    background:#1e293b;
    border:1px solid #334155;
    border-radius:10px;
    padding:12px 16px;
}
.arch-table { width:100%; border-collapse:collapse; font-size:0.88rem; }
.arch-table th {
    background:#1e293b;
    color:#94a3b8;
    padding:8px 12px;
    text-align:left;
    border-bottom:1px solid #334155;
}
.arch-table td {
    padding:8px 12px;
    color:#e2e8f0;
    border-bottom:1px solid #1e293b;
}
.arch-table tr:hover td { background:#1e293b; }
.no-report {
    background:#1e293b;
    border:1px solid #334155;
    border-radius:10px;
    padding:20px;
    text-align:center;
    color:#64748b;
    font-size:0.88rem;
}
</style>
""", unsafe_allow_html=True)

REPORTS_DIR = "reports"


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
    st.page_link("pages/1_Analyze.py",          label="🔬  Analyze Image")
    st.page_link("pages/2_Batch_Analysis.py",   label="📊  Batch Screening")
    st.page_link("pages/3_Model_Performance.py",label="📈  Performance")

    st.markdown("<hr style='border-color:#334155;'>", unsafe_allow_html=True)

# ── Helper: show image or placeholder ────────────────────────────────────
def show_report_image(path: str, caption: str, use_col_width: bool = True):
    """Display a report image if it exists, otherwise show a placeholder."""
    if os.path.exists(path):
        img = mpimg.imread(path)
        st.image(img, caption=caption, use_container_width=use_col_width)
    else:
        st.markdown(f"""
        <div class='no-report'>
            📊 <b>{caption}</b><br>
            <span style='font-size:0.80rem;'>Not yet generated. Run training first:</span><br>
            <code>python scripts/train.py</code>
        </div>
        """, unsafe_allow_html=True)


# ── Page header ───────────────────────────────────────────────────────────
st.title("📈 Model Performance Dashboard")
st.caption("Comprehensive evaluation of the trained breast cancer detection model.")


# ── Test metrics ──────────────────────────────────────────────────────────
metrics_path = os.path.join(REPORTS_DIR, "test_metrics.json")
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        test_metrics = json.load(f)

    st.markdown("### 🏆 Test Set Performance")

    # Top-level metrics
    acc  = test_metrics.get("test_accuracy",              0) * 100
    auc  = test_metrics.get("test_auc_ovr",              0)
    f1   = test_metrics.get("test_f1_macro",             0)
    sen  = test_metrics.get("test_sensitivity_malignant", 0) * 100
    spe  = test_metrics.get("test_specificity_malignant", 0) * 100
    mcc  = test_metrics.get("test_mcc",                  0)
    kap  = test_metrics.get("test_cohen_kappa",          0)
    bal  = test_metrics.get("test_balanced_accuracy",    0) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Accuracy",          f"{acc:.2f}%")
    c2.metric("📐 AUC (macro OvR)",   f"{auc:.4f}")
    c3.metric("⚖️ F1 (macro)",        f"{f1:.4f}")
    c4.metric("🔴 Sensitivity (Mal)", f"{sen:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("🟢 Specificity (Mal)", f"{spe:.2f}%")
    c6.metric("📊 MCC",              f"{mcc:.4f}")
    c7.metric("🤝 Cohen's κ",         f"{kap:.4f}")
    c8.metric("⚖️ Balanced Acc",      f"{bal:.2f}%")

    st.markdown("---")

    # Per-class metrics expandable table
    with st.expander("📋 Full Per-Class Metrics", expanded=False):
        rows = []
        for cls in CLASS_NAMES:
            rows.append({
                "Class":       cls.capitalize(),
                "F1":          f"{test_metrics.get(f'test_f1_{cls}',        0):.4f}",
                "Precision":   f"{test_metrics.get(f'test_precision_{cls}', 0):.4f}",
                "Recall":      f"{test_metrics.get(f'test_recall_{cls}',    0):.4f}",
                "Sensitivity": f"{test_metrics.get(f'test_sensitivity_{cls}',0):.4f}",
                "Specificity": f"{test_metrics.get(f'test_specificity_{cls}',0):.4f}",
                "AUC":         f"{test_metrics.get(f'test_auc_{cls}',       0):.4f}",
                "Avg Prec":    f"{test_metrics.get(f'test_avg_precision_{cls}',0):.4f}",
            })
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.info(
        "📊 No test metrics found yet. "
        "Train and evaluate the model first with: `python scripts/train.py`"
    )

st.markdown("---")


# ── Training history ──────────────────────────────────────────────────────
st.markdown("### 📉 Training History")
show_report_image(
    os.path.join(REPORTS_DIR, "training_history.png"),
    "Loss / Accuracy / AUC / Sensitivity over training epochs",
)

st.markdown("---")


# ── Confusion matrix ──────────────────────────────────────────────────────
st.markdown("### 🟦 Confusion Matrix")
show_report_image(
    os.path.join(REPORTS_DIR, "confusion_matrix.png"),
    "Raw counts (left) and row-normalized recall (right)",
)

st.markdown("---")


# ── ROC Curves ────────────────────────────────────────────────────────────
st.markdown("### 📈 ROC Curves")
show_report_image(
    os.path.join(REPORTS_DIR, "roc_curves.png"),
    "Per-class One-vs-Rest ROC curves with AUC scores",
)

st.markdown("---")


# ── Architecture summary ──────────────────────────────────────────────────
st.markdown("### 🏗️ Model Architecture")

col_arch1, col_arch2 = st.columns(2)

with col_arch1:
    st.markdown("**Primary Model: EfficientNet-B0 + CBAM**")
    st.markdown("""
    <table class='arch-table'>
        <tr><th>Component</th><th>Details</th></tr>
        <tr><td>Backbone</td><td>EfficientNet-B0 (pretrained ImageNet)</td></tr>
        <tr><td>Attention</td><td>CBAM (Channel + Spatial, kernel=7)</td></tr>
        <tr><td>Head</td><td>Dropout(0.3) → Linear(1280→256) → BN → ReLU → Dropout(0.15) → Linear(256→3)</td></tr>
        <tr><td>Activation</td><td>Softmax (inference) / Logits (training)</td></tr>
        <tr><td>Parameters</td><td>~5.3M total | ~5.3M trainable (full fine-tune)</td></tr>
        <tr><td>Input size</td><td>224×224×3 (normalized ImageNet stats)</td></tr>
    </table>
    """, unsafe_allow_html=True)

with col_arch2:
    st.markdown("**Training Configuration**")
    st.markdown("""
    <table class='arch-table'>
        <tr><th>Setting</th><th>Value</th></tr>
        <tr><td>Loss</td><td>Focal Loss (γ=2.0, α=[1.0, 2.0, 2.5])</td></tr>
        <tr><td>Optimizer</td><td>AdamW (lr=1e-4, wd=1e-4, betas=(0.9,0.999))</td></tr>
        <tr><td>Scheduler</td><td>Linear Warmup (5ep) + CosineAnnealing</td></tr>
        <tr><td>Batch size</td><td>16 (WeightedRandomSampler for class balance)</td></tr>
        <tr><td>Augmentation</td><td>Albumentations: flip, rotate, elastic, CLAHE, cutout</td></tr>
        <tr><td>Early stopping</td><td>Patience=10 on val AUC (max)</td></tr>
        <tr><td>Mixed precision</td><td>AMP (torch.cuda.amp) on CUDA</td></tr>
        <tr><td>Backbone freeze</td><td>First 3 epochs frozen, then full fine-tune</td></tr>
    </table>
    """, unsafe_allow_html=True)

st.markdown("---")


# ── Dataset info ──────────────────────────────────────────────────────────
st.markdown("### 📂 Dataset: Mini-MIAS")

col_d1, col_d2 = st.columns(2)

with col_d1:
    st.markdown("""
    <table class='arch-table'>
        <tr><th>Property</th><th>Value</th></tr>
        <tr><td>Name</td><td>Mammographic Image Analysis Society (MIAS)</td></tr>
        <tr><td>Total images</td><td>322 digitized mammograms</td></tr>
        <tr><td>Normal</td><td>208 (64.6%)</td></tr>
        <tr><td>Benign</td><td>63 (19.6%)</td></tr>
        <tr><td>Malignant</td><td>51 (15.8%)</td></tr>
        <tr><td>Binary Mode</td><td>Normal(208) vs Abnormal(114)</td></tr>
        <tr><td>Resolution</td><td>1024×1024 pixels, 8-bit grayscale PGM</td></tr>
        <tr><td>Source</td><td>University of Edinburgh / Kaggle</td></tr>
    </table>
    """, unsafe_allow_html=True)

with col_d2:
    # Class imbalance bar chart
    fig, ax = plt.subplots(figsize=(5, 3), facecolor="#1e293b")
    ax.set_facecolor("#111827")
    classes = CLASS_NAMES_DISPLAY
    if NUM_CLASSES == 2:
        counts  = [208, 114]
        colors  = ["#4ade80", "#f87171"]
    else:
        counts  = [208, 63, 51]
        colors  = ["#4ade80", "#fbbf24", "#f87171"]
        
    bars    = ax.bar(classes, counts, color=colors, edgecolor="#0f172a", linewidth=1.5)
    ax.set_ylabel("Count", color="#9ca3af", fontsize=9)
    ax.set_title("Class Distribution", color="white", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#9ca3af", labelsize=9)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_edgecolor("#374151")
    ax.set_facecolor("#111827")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(count), ha="center", va="bottom", fontsize=10,
                color="white", fontweight="600")
    fig.patch.set_facecolor("#1e293b")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.markdown("---")


# ── Explainability info ───────────────────────────────────────────────────
st.markdown("### 🗺️ Explainability Methods")

col_e1, col_e2 = st.columns(2)

with col_e1:
    st.markdown("**Grad-CAM++** (Primary)")
    st.markdown("""
    Grad-CAM++ improves on standard Grad-CAM by using second-order gradient
    weighting (α coefficients) rather than simple global average pooling.

    This gives **pixel-wise importance weights** per feature map channel,
    resulting in:
    - Better localization of small calcifications
    - More accurate highlighting when multiple lesions are present
    - Sharper boundaries around suspicious regions

    **Reference:** Chattopadhay et al., WACV 2018
    """)

with col_e2:
    st.markdown("**LIME** (Optional)")
    st.markdown("""
    LIME (Local Interpretable Model-agnostic Explanations) complements
    Grad-CAM by explaining predictions through superpixel perturbations:

    1. Divide image into superpixel segments (quickshift)
    2. Generate ~1000 perturbed images (mask random segments)
    3. Fit a linear model to perturbation–prediction pairs
    4. Identify which segments positively/negatively influence prediction

    LIME is model-agnostic and can detect spurious correlations.

    **Reference:** Ribeiro et al., KDD 2016
    """)

st.markdown("---")

st.markdown(
    "<div style='text-align:center; color:#334155; font-size:0.75rem;'>"
    "Mammogram v2.0 | "
    "EfficientNet-B0 + CBAM | "
    "Grad-CAM++ | "
    "Mini-MIAS Dataset | "
    "Research use only"
    "</div>",
    unsafe_allow_html=True,
)