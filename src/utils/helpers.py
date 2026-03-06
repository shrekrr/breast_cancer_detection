"""
src/utils/helpers.py
─────────────────────────────────────────────────────────────────────────────
General utility functions used across the project.

Provides:
  1. Config loading          — load_config(path) → flat dict
  2. Reproducibility         — set_seed(seed)
  3. Training history plots  — plot_training_history(history, path)
  4. Confusion matrix plots  — plot_confusion_matrix(cm, names, path)
  5. ROC curve plots         — plot_roc_curves(y_true, y_prob, names, path)
  6. Calibration plot        — plot_calibration_curve(y_true, y_prob, path)
  7. Model summary           — print_model_summary(model)
  8. Timing utility          — Timer context manager
  9. File utilities          — ensure_dir, get_timestamp
─────────────────────────────────────────────────────────────────────────────
"""

import os
import json
import time
import random
import hashlib
import contextlib
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

import torch


# ═══════════════════════════════════════════════════════════════════════════
#  1. Configuration loading
# ═══════════════════════════════════════════════════════════════════════════

def load_config(path: str = "configs/config.yaml") -> dict:
    """
    Load and flatten a nested YAML configuration file.

    The config file is organized in sections (data, model, training, etc.).
    This function flattens all sections into a single dict so callers
    can access any config value with a single key lookup.

    Conflict resolution: if the same key appears in multiple sections,
    later sections override earlier ones. Section names themselves are
    also included as top-level keys (e.g. cfg["data"] = {...}).

    Args:
        path : path to YAML config file

    Returns:
        Flattened dict with all config values

    Raises:
        FileNotFoundError : if config file doesn't exist
        yaml.YAMLError   : if config file has YAML syntax errors

    Example:
        cfg = load_config("configs/config.yaml")
        lr  = cfg["learning_rate"]
        bs  = cfg["batch_size"]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config file not found: {os.path.abspath(path)}\n"
            f"Make sure configs/config.yaml exists."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    if raw_cfg is None:
        raise ValueError(f"Config file is empty: {path}")

    flat_cfg = {}

    for section_name, section_values in raw_cfg.items():
        # Keep nested section accessible by name
        flat_cfg[section_name] = section_values

        # Flatten section values into top-level
        if isinstance(section_values, dict):
            for key, value in section_values.items():
                flat_cfg[key] = value
        else:
            # Scalar section value (uncommon but handle it)
            flat_cfg[section_name] = section_values

    return flat_cfg


def save_config(cfg: dict, path: str):
    """
    Save a config dict to a YAML file.
    Useful for saving the exact config used for a training run
    alongside the checkpoint.

    Args:
        cfg  : config dictionary
        path : output YAML path
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=True)


def merge_configs(base_cfg: dict, override_cfg: dict) -> dict:
    """
    Merge two config dicts, with override_cfg taking priority.

    Args:
        base_cfg     : base configuration
        override_cfg : values to override (typically from CLI args)

    Returns:
        Merged configuration dict
    """
    merged = base_cfg.copy()
    for key, value in override_cfg.items():
        if value is not None:
            merged[key] = value
    return merged


# ═══════════════════════════════════════════════════════════════════════════
#  2. Reproducibility
# ═══════════════════════════════════════════════════════════════════════════

def set_seed(seed: int = 42):
    """
    Set random seeds for full reproducibility across:
        - Python's random module
        - NumPy
        - PyTorch CPU
        - PyTorch CUDA (all GPUs)
        - cuDNN (deterministic mode)

    Note: Setting deterministic=True may slow down CUDA operations slightly.
          Disable if speed is more important than exact reproducibility.

    Args:
        seed : integer seed value (default 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)    # for multi-GPU

    # cuDNN reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    # Python hash seed (affects dict ordering in some Python versions)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ═══════════════════════════════════════════════════════════════════════════
#  3. Training history plots
# ═══════════════════════════════════════════════════════════════════════════

def plot_training_history(
    history:   dict,
    save_path: str,
    title:     str = "Training History",
    dpi:       int = 150,
):
    """
    Plot comprehensive training history dashboard.

    Panels:
        Row 1: Train/Val Loss | Train/Val Accuracy | Val AUC
        Row 2: Train/Val F1   | Learning Rate      | Gradient Norm

    Args:
        history   : dict from Trainer.fit() containing lists of per-epoch values
        save_path : output PNG path
        title     : figure super-title
        dpi       : output resolution

    Expected history keys:
        train_loss, val_loss, train_acc, val_acc, val_auc,
        train_f1, val_f1, lr, grad_norm
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    if not epochs:
        print("Warning: Empty training history — skipping plot.")
        return

    fig = plt.figure(figsize=(18, 10), facecolor="#111827")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.28)

    # Color palette
    TRAIN_COLOR = "#3b82f6"   # blue
    VAL_COLOR   = "#f59e0b"   # amber
    AUC_COLOR   = "#10b981"   # green
    LR_COLOR    = "#8b5cf6"   # purple
    GRAD_COLOR  = "#ef4444"   # red

    AXIS_BG   = "#1f2937"
    TICK_COLOR = "#9ca3af"
    GRID_COLOR = "#374151"

    def style_ax(ax, title_str, ylabel_str=""):
        ax.set_facecolor(AXIS_BG)
        ax.set_title(title_str, color="white", fontsize=10, pad=6, fontweight="bold")
        ax.set_xlabel("Epoch", color=TICK_COLOR, fontsize=8)
        if ylabel_str:
            ax.set_ylabel(ylabel_str, color=TICK_COLOR, fontsize=8)
        ax.tick_params(colors=TICK_COLOR, labelsize=7)
        ax.grid(True, color=GRID_COLOR, alpha=0.6, linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)
        ax.set_xlim(1, max(epochs))

    # ── Panel 1: Loss ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    if "train_loss" in history:
        ax1.plot(epochs, history["train_loss"], color=TRAIN_COLOR,
                 lw=2.0, label="Train", marker="o", markersize=2)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"],   color=VAL_COLOR,
                 lw=2.0, label="Val",   marker="s", markersize=2)
    ax1.legend(fontsize=8, facecolor=AXIS_BG, labelcolor="white", framealpha=0.8)
    style_ax(ax1, "Loss", "Loss")

    # Annotate best val loss
    if "val_loss" in history and history["val_loss"]:
        best_ep = np.argmin(history["val_loss"])
        best_vl = history["val_loss"][best_ep]
        ax1.axvline(x=best_ep + 1, color=VAL_COLOR, linestyle="--", alpha=0.5, lw=1)
        ax1.annotate(
            f"min={best_vl:.3f}",
            xy=(best_ep + 1, best_vl),
            xytext=(best_ep + 1 + 1, best_vl + 0.02),
            fontsize=7, color=VAL_COLOR,
            arrowprops=dict(arrowstyle="->", color=VAL_COLOR, lw=0.8),
        )

    # ── Panel 2: Accuracy ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    if "train_acc" in history:
        ax2.plot(epochs, [v * 100 for v in history["train_acc"]],
                 color=TRAIN_COLOR, lw=2.0, label="Train", marker="o", markersize=2)
    if "val_acc" in history:
        ax2.plot(epochs, [v * 100 for v in history["val_acc"]],
                 color=VAL_COLOR,   lw=2.0, label="Val",   marker="s", markersize=2)
    ax2.legend(fontsize=8, facecolor=AXIS_BG, labelcolor="white", framealpha=0.8)
    ax2.set_ylim(0, 105)
    style_ax(ax2, "Accuracy", "Accuracy (%)")

    # ── Panel 3: AUC ──────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    if "val_auc" in history:
        ax3.plot(epochs, history["val_auc"], color=AUC_COLOR,
                 lw=2.5, label="Val AUC (OvR)", marker="D", markersize=2.5)

        # Annotate best AUC
        best_ep  = np.argmax(history["val_auc"])
        best_auc = history["val_auc"][best_ep]
        ax3.axhline(y=best_auc, color=AUC_COLOR, linestyle="--", alpha=0.4, lw=1)
        ax3.annotate(
            f"peak={best_auc:.4f}\n(ep {best_ep+1})",
            xy=(best_ep + 1, best_auc),
            xytext=(best_ep + 2, best_auc - 0.03),
            fontsize=7, color=AUC_COLOR,
            arrowprops=dict(arrowstyle="->", color=AUC_COLOR, lw=0.8),
        )

    ax3.set_ylim(0.4, 1.05)
    ax3.legend(fontsize=8, facecolor=AXIS_BG, labelcolor="white", framealpha=0.8)
    style_ax(ax3, "Validation AUC", "AUC")

    # ── Panel 4: F1 Score ─────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    if "train_f1" in history:
        ax4.plot(epochs, history["train_f1"], color=TRAIN_COLOR,
                 lw=2.0, label="Train F1", marker="o", markersize=2)
    if "val_f1" in history:
        ax4.plot(epochs, history["val_f1"],   color=VAL_COLOR,
                 lw=2.0, label="Val F1",   marker="s", markersize=2)
    ax4.set_ylim(0, 1.05)
    ax4.legend(fontsize=8, facecolor=AXIS_BG, labelcolor="white", framealpha=0.8)
    style_ax(ax4, "F1 Score (Macro)", "F1")

    # ── Panel 5: Sensitivity (Malignant) ──────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    if "val_sensitivity_malignant" in history:
        ax5.plot(
            epochs, [v * 100 for v in history["val_sensitivity_malignant"]],
            color="#f97316", lw=2.5,
            label="Sensitivity (Malignant)",
            marker="^", markersize=2.5,
        )
        # Reference line at 90% — clinical target
        ax5.axhline(y=90, color="#ef4444", linestyle="--", alpha=0.5, lw=1.2,
                    label="Target: 90%")
    if "val_specificity_malignant" in history:
        ax5.plot(
            epochs, [v * 100 for v in history["val_specificity_malignant"]],
            color="#06b6d4", lw=2.0,
            label="Specificity (Malignant)",
            marker="v", markersize=2.5,
        )
    ax5.set_ylim(0, 105)
    ax5.legend(fontsize=7, facecolor=AXIS_BG, labelcolor="white", framealpha=0.8)
    style_ax(ax5, "Malignant Sensitivity / Specificity", "%")

    # ── Panel 6: Learning Rate + Grad Norm ────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6b = ax6.twinx()

    if "lr" in history:
        ax6.plot(epochs, history["lr"], color=LR_COLOR, lw=2.0,
                 label="LR", marker="o", markersize=2)
        ax6.set_yscale("log")
        ax6.tick_params(axis="y", colors=LR_COLOR, labelsize=7)
        ax6.set_ylabel("Learning Rate (log)", color=LR_COLOR, fontsize=8)

    if "grad_norm" in history:
        ax6b.plot(epochs, history["grad_norm"], color=GRAD_COLOR,
                  lw=1.5, linestyle="--", label="Grad Norm", marker="s", markersize=2, alpha=0.7)
        ax6b.tick_params(axis="y", colors=GRAD_COLOR, labelsize=7)
        ax6b.set_ylabel("Gradient Norm", color=GRAD_COLOR, fontsize=8)

    style_ax(ax6, "LR & Gradient Norm")

    # Combine legends
    lines1, labels1 = ax6.get_legend_handles_labels()
    lines2, labels2 = ax6b.get_legend_handles_labels()
    ax6.legend(
        lines1 + lines2, labels1 + labels2,
        fontsize=7, facecolor=AXIS_BG, labelcolor="white", framealpha=0.8,
    )

    # ── Figure title ──────────────────────────────────────────────────────
    total_epochs = len(epochs)
    best_auc     = max(history.get("val_auc", [0]))
    best_acc     = max(history.get("val_acc", [0])) * 100
    fig.suptitle(
        f"{title}   |   {total_epochs} epochs   |   "
        f"Best Val AUC: {best_auc:.4f}   |   Best Val Acc: {best_acc:.2f}%",
        fontsize=13, fontweight="bold",
        color="white", y=0.98,
    )
    fig.patch.set_facecolor("#111827")

    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="#111827")
    plt.close()
    print(f"  Training history saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  4. Confusion matrix
# ═══════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(
    cm:           np.ndarray,
    class_names:  List[str],
    save_path:    str,
    normalize:    bool = False,
    title:        str  = "Confusion Matrix",
    dpi:          int  = 150,
):
    """
    Plot an annotated confusion matrix with raw counts and optional normalization.

    Features:
        - Dark theme consistent with the rest of the system
        - Dual annotation: raw count + percentage
        - Color scale from white (0) to deep blue (max)
        - Per-row accuracy shown on right side
        - Overall accuracy in title

    Args:
        cm          : (N, N) integer confusion matrix from sklearn
        class_names : list of class names for axis labels
        save_path   : output PNG path
        normalize   : if True, normalize each row to [0, 1]
        title       : plot title
        dpi         : output resolution
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="#111827")

    def _draw_cm(ax, matrix, is_norm, subtitle):
        if is_norm:
            row_sums = matrix.sum(axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                display = np.where(row_sums > 0, matrix / row_sums, 0)
            fmt_val    = lambda v: f"{v:.2f}"
            fmt_cnt    = lambda i, j: f"\n({matrix[i,j]})"
            vmax       = 1.0
            cmap_name  = "Blues"
        else:
            display    = matrix.astype(float)
            fmt_val    = lambda v: f"{int(v)}"
            fmt_cnt    = lambda i, j: ""
            vmax       = matrix.max() if matrix.max() > 0 else 1
            cmap_name  = "Blues"

        im = ax.imshow(display, interpolation="nearest", cmap=cmap_name,
                       vmin=0, vmax=vmax, aspect="auto")

        # Axis labels
        n = len(class_names)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(class_names, rotation=30, ha="right",
                           fontsize=10, color="white")
        ax.set_yticklabels(class_names, fontsize=10, color="white")
        ax.set_xlabel("Predicted Label", color="#9ca3af", fontsize=10, labelpad=8)
        ax.set_ylabel("True Label",      color="#9ca3af", fontsize=10, labelpad=8)
        ax.set_title(subtitle, color="white", fontsize=11, fontweight="bold", pad=10)
        ax.set_facecolor("#1f2937")
        ax.tick_params(colors="#9ca3af")

        # Cell annotations
        thresh = display.max() / 2.0
        for i in range(n):
            for j in range(n):
                cell_val = display[i, j]
                text_color = "white" if cell_val < thresh else "#111827"
                annotation = fmt_val(cell_val) + fmt_cnt(i, j)
                ax.text(j, i, annotation, ha="center", va="center",
                        fontsize=11, fontweight="bold", color=text_color)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(colors="white")

    # Draw raw and normalized side by side
    _draw_cm(axes[0], cm, is_norm=False, subtitle="Raw Counts")
    _draw_cm(axes[1], cm, is_norm=True,  subtitle="Row-Normalized (Recall)")

    # Overall accuracy
    total   = cm.sum()
    correct = np.diag(cm).sum()
    acc     = 100 * correct / max(total, 1)

    fig.suptitle(
        f"{title}   |   Overall Accuracy: {acc:.2f}%   |   Total: {total} samples",
        fontsize=13, fontweight="bold",
        color="white", y=1.01,
    )
    fig.patch.set_facecolor("#111827")
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="#111827")
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  5. ROC curves
# ═══════════════════════════════════════════════════════════════════════════

def plot_roc_curves(
    y_true:      np.ndarray,
    y_prob:      np.ndarray,
    class_names: List[str],
    save_path:   str,
    title:       str = "ROC Curves",
    dpi:         int = 150,
):
    """
    Plot per-class ROC curves with AUC scores.

    Uses One-vs-Rest (OvR) strategy: for each class, treat it as positive
    and all other classes as negative.

    Args:
        y_true      : (N,) ground truth integer labels
        y_prob      : (N, C) predicted probabilities
        class_names : list of class names
        save_path   : output PNG path
        title       : plot title
        dpi         : output resolution
    """
    from sklearn.metrics        import roc_curve, auc
    from sklearn.preprocessing  import label_binarize

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    n_classes = len(class_names)
    y_bin     = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 6.5), facecolor="#111827")
    ax.set_facecolor("#1f2937")

    COLORS = ["#3b82f6", "#f59e0b", "#ef4444", "#10b981", "#8b5cf6"]
    macro_auc_vals = []

    for i, (cls_name, color) in enumerate(zip(class_names, COLORS)):
        if i >= y_prob.shape[1]:
            continue
        try:
            fpr, tpr, thresholds = roc_curve(y_bin[:, i], y_prob[:, i])
            roc_auc              = auc(fpr, tpr)
            macro_auc_vals.append(roc_auc)

            ax.plot(
                fpr, tpr,
                color     = color,
                lw        = 2.5,
                label     = f"{cls_name}  (AUC = {roc_auc:.4f})",
                alpha     = 0.9,
            )

            # Mark operating point at max Youden's J = sensitivity + specificity - 1
            j_scores  = tpr - fpr
            best_idx  = np.argmax(j_scores)
            ax.scatter(
                fpr[best_idx], tpr[best_idx],
                color=color, s=80, zorder=5,
                marker="D", edgecolors="white", linewidths=0.8,
            )

        except Exception as e:
            print(f"  Warning: ROC curve failed for {cls_name}: {e}")

    # Diagonal reference line (random classifier)
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random (AUC = 0.50)")

    # Macro average
    if macro_auc_vals:
        macro_avg = np.mean(macro_auc_vals)
        ax.set_xlabel(
            f"False Positive Rate",
            color="#9ca3af", fontsize=11,
        )
    else:
        macro_avg = 0.0

    ax.set_xlabel("False Positive Rate",  color="#9ca3af", fontsize=11)
    ax.set_ylabel("True Positive Rate",   color="#9ca3af", fontsize=11)
    ax.set_title(
        f"{title}   |   Macro AUC = {macro_avg:.4f}",
        color="white", fontsize=12, fontweight="bold", pad=10,
    )
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.tick_params(colors="#9ca3af")
    ax.grid(True, color="#374151", alpha=0.5, linewidth=0.7)
    ax.legend(
        fontsize     = 10,
        loc          = "lower right",
        facecolor    = "#111827",
        labelcolor   = "white",
        framealpha   = 0.85,
        edgecolor    = "#374151",
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#374151")

    fig.patch.set_facecolor("#111827")
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="#111827")
    plt.close()
    print(f"  ROC curves saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  6. Calibration curve
# ═══════════════════════════════════════════════════════════════════════════

def plot_calibration_curve(
    y_true:    np.ndarray,
    y_prob:    np.ndarray,
    save_path: str,
    n_bins:    int = 15,
    dpi:       int = 150,
):
    """
    Plot reliability diagram (calibration curve).

    A perfectly calibrated model's curve follows the diagonal.
    Curves above diagonal = overconfident, below = underconfident.

    Args:
        y_true    : (N,) ground truth labels
        y_prob    : (N, C) predicted probabilities
        save_path : output PNG path
        n_bins    : number of confidence bins
        dpi       : resolution
    """
    from src.training.metrics import compute_reliability_diagram_data

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#111827")
    ax.set_facecolor("#1f2937")

    data = compute_reliability_diagram_data(y_true, y_prob, n_bins=n_bins)
    bins = data["bin_centers"]
    accs = data["bin_accuracies"]
    confs = data["bin_confidences"]
    counts = data["bin_counts"]

    # Plot calibration
    ax.plot(confs, accs, color="#3b82f6", lw=2.5, marker="o", markersize=6,
            label="Model", zorder=5)

    # Perfect calibration reference
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Perfect calibration")

    # Bar chart showing sample counts per bin
    ax2 = ax.twinx()
    ax2.bar(bins, counts, width=1.0/n_bins*0.8, color="#374151", alpha=0.5, zorder=1)
    ax2.set_ylabel("Sample count per bin", color="#9ca3af", fontsize=9)
    ax2.tick_params(colors="#9ca3af", labelsize=8)

    ax.set_xlabel("Mean Predicted Confidence", color="#9ca3af", fontsize=11)
    ax.set_ylabel("Fraction of Positives",     color="#9ca3af", fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.tick_params(colors="#9ca3af")
    ax.grid(True, color="#374151", alpha=0.5)
    ax.legend(fontsize=10, facecolor="#111827", labelcolor="white")
    ax.set_title("Calibration Curve (Reliability Diagram)",
                 color="white", fontsize=12, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_edgecolor("#374151")

    fig.patch.set_facecolor("#111827")
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="#111827")
    plt.close()
    print(f"  Calibration curve saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  7. Model summary
# ═══════════════════════════════════════════════════════════════════════════

def print_model_summary(
    model:      torch.nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 224, 224),
    device:     str             = "cpu",
):
    """
    Print a detailed model summary: layer names, shapes, parameter counts.

    Args:
        model      : PyTorch model
        input_size : (B, C, H, W) input shape for shape inference
        device     : device for dummy forward pass
    """
    print(f"\n{'═'*70}")
    print(f"  Model Summary: {model.__class__.__name__}")
    print(f"{'─'*70}")
    print(f"  {'Layer':<40} {'Output Shape':<20} {'Params':>10}")
    print(f"{'─'*70}")

    total_params     = 0
    trainable_params = 0

    # Register hooks to capture output shapes
    shapes = {}
    hooks  = []

    def make_hook(name):
        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor):
                shapes[name] = tuple(output.shape)
            elif isinstance(output, (list, tuple)) and len(output) > 0:
                if isinstance(output[0], torch.Tensor):
                    shapes[name] = tuple(output[0].shape)
        return hook_fn

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules only
            hooks.append(module.register_forward_hook(make_hook(name)))

    # Dummy forward
    try:
        dummy = torch.zeros(input_size).to(device)
        model.to(device).eval()
        with torch.no_grad():
            _ = model(dummy)
    except Exception as e:
        print(f"  Warning: shape inference failed: {e}")
    finally:
        for h in hooks:
            h.remove()

    # Print per-module info
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            params = sum(p.numel() for p in module.parameters())
            t_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total_params     += params
            trainable_params += t_params
            shape_str = str(shapes.get(name, "—"))
            param_str = f"{params:,}" if params > 0 else "—"
            # Truncate long names
            display_name = name if len(name) <= 38 else "…" + name[-37:]
            print(f"  {display_name:<40} {shape_str:<20} {param_str:>10}")

    print(f"{'─'*70}")
    print(f"  Total parameters     : {total_params:>12,}")
    print(f"  Trainable parameters : {trainable_params:>12,}  ({100*trainable_params/max(total_params,1):.1f}%)")
    print(f"  Frozen parameters    : {total_params-trainable_params:>12,}")
    print(f"  Memory (float32 est) : {total_params * 4 / 1e6:>10.1f} MB")
    print(f"{'═'*70}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  8. Timing utility
# ═══════════════════════════════════════════════════════════════════════════

class Timer:
    """
    Context manager for timing code blocks.

    Usage:
        with Timer("Model forward pass"):
            output = model(input)
        # prints: [Timer] Model forward pass: 12.34 ms
    """

    def __init__(self, name: str = "Block", verbose: bool = True):
        self.name    = name
        self.verbose = verbose
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = (time.perf_counter() - self.start) * 1000
        if self.verbose:
            print(f"  [Timer] {self.name}: {self.elapsed:.2f} ms")

    @property
    def elapsed_sec(self) -> float:
        return self.elapsed / 1000


# ═══════════════════════════════════════════════════════════════════════════
#  9. File utilities
# ═══════════════════════════════════════════════════════════════════════════

def ensure_dir(path: str) -> str:
    """Create directory (and parents) if it doesn't exist. Returns path."""
    os.makedirs(path, exist_ok=True)
    return path


def get_timestamp(fmt: str = "%Y%m%d_%H%M%S") -> str:
    """Return current timestamp as formatted string."""
    return datetime.now().strftime(fmt)


def get_file_md5(path: str, chunk_size: int = 8192) -> str:
    """Compute MD5 checksum of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def count_files(directory: str, extensions: set = None) -> int:
    """Count files in directory, optionally filtered by extension set."""
    count = 0
    for f in os.listdir(directory):
        if extensions is None or os.path.splitext(f)[1].lower() in extensions:
            count += 1
    return count