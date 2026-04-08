"""
src/training/metrics.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive evaluation metrics for breast cancer classification.

Medical imaging requires metrics beyond simple accuracy:
  - Sensitivity (Recall):    fraction of actual positives correctly identified
                             High sensitivity = fewer missed cancers (critical!)
  - Specificity:             fraction of actual negatives correctly identified
                             High specificity = fewer unnecessary biopsies
  - AUC-ROC:                 discrimination ability across all thresholds
  - F1 Score:                harmonic mean of precision and recall
  - Matthews Correlation:    balanced metric for imbalanced classes
  - Calibration Error:       how well confidence matches actual accuracy

Provides:
  1. compute_metrics()          — full metrics dict from predictions
  2. format_metrics()           — human-readable string table
  3. get_classification_report()— sklearn text report
  4. get_confusion_matrix()     — confusion matrix numpy array
  5. MetricTracker              — accumulates metrics across batches
  6. compute_calibration_error()— Expected Calibration Error (ECE)
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import warnings
from typing import Optional, Dict, List, Tuple

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
    cohen_kappa_score,
    balanced_accuracy_score,
)
from sklearn.preprocessing import label_binarize


# ── Constants ─────────────────────────────────────────────────────────────
CLASS_NAMES    = ["Normal", "Benign", "Malignant"]
NUM_CLASSES    = len(CLASS_NAMES)
CLASS_NAME_MAP = {i: name for i, name in enumerate(CLASS_NAMES)}

def set_class_names(names: List[str]):
    global CLASS_NAMES, NUM_CLASSES, CLASS_NAME_MAP
    CLASS_NAMES = names
    NUM_CLASSES = len(names)
    CLASS_NAME_MAP = {i: name for i, name in enumerate(names)}

# ═══════════════════════════════════════════════════════════════════════════
#  1. Main metrics computation
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_prob:  Optional[np.ndarray] = None,
    prefix:  str                  = "",
) -> Dict[str, float]:
    """
    Compute a comprehensive suite of classification metrics.

    Args:
        y_true : (N,) array of ground truth integer labels
        y_pred : (N,) array of predicted integer labels
        y_prob : (N, C) array of predicted probabilities (optional)
                 Required for AUC, calibration, and average precision.
        prefix : optional prefix string for metric keys (e.g., "val_")

    Returns:
        dict mapping metric_name → float value

    Metrics returned (when y_prob provided):
        Overall:
            accuracy, balanced_accuracy, f1_macro, f1_weighted, f1_micro,
            precision_macro, recall_macro, auc_ovr, auc_ovo,
            mcc (Matthews Correlation Coefficient),
            cohen_kappa, avg_precision_macro

        Per-class (for each class in CLASS_NAMES):
            f1_{class}, precision_{class}, recall_{class},
            sensitivity_{class}, specificity_{class},
            auc_{class}, avg_precision_{class}
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    if len(y_true) == 0:
        warnings.warn("compute_metrics received empty arrays.")
        return {}

    metrics = {}
    p = prefix

    # ── Overall accuracy ──────────────────────────────────────────────────
    metrics[f"{p}accuracy"]          = float(accuracy_score(y_true, y_pred))
    metrics[f"{p}balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

    # ── F1 scores ─────────────────────────────────────────────────────────
    metrics[f"{p}f1_macro"]    = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
    metrics[f"{p}f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics[f"{p}f1_micro"]    = float(f1_score(y_true, y_pred, average="micro",    zero_division=0))

    # ── Precision / Recall ────────────────────────────────────────────────
    metrics[f"{p}precision_macro"] = float(precision_score(y_true, y_pred, average="macro",    zero_division=0))
    metrics[f"{p}recall_macro"]    = float(recall_score(   y_true, y_pred, average="macro",    zero_division=0))

    # ── Matthews Correlation Coefficient ──────────────────────────────────
    # MCC is robust to class imbalance: +1 = perfect, 0 = random, -1 = inverse
    try:
        metrics[f"{p}mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        metrics[f"{p}mcc"] = 0.0

    # ── Cohen's Kappa ─────────────────────────────────────────────────────
    # Measures inter-rater agreement beyond chance
    try:
        metrics[f"{p}cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred))
    except Exception:
        metrics[f"{p}cohen_kappa"] = 0.0

    # ── Per-class F1, precision, recall ───────────────────────────────────
    f1_per        = f1_score(       y_true, y_pred, average=None, zero_division=0)
    precision_per = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per    = recall_score(   y_true, y_pred, average=None, zero_division=0)

    for i, cls in enumerate(CLASS_NAMES):
        cls_lower = cls.lower()
        if i < len(f1_per):
            metrics[f"{p}f1_{cls_lower}"]        = float(f1_per[i])
            metrics[f"{p}precision_{cls_lower}"]  = float(precision_per[i])
            metrics[f"{p}recall_{cls_lower}"]     = float(recall_per[i])

    # ── Sensitivity and Specificity from confusion matrix ─────────────────
    # Sensitivity = TP / (TP + FN) — how many true positives found
    # Specificity = TN / (TN + FP) — how many true negatives found
    cm_matrix = confusion_matrix(
        y_true, y_pred,
        labels=list(range(NUM_CLASSES))
    )

    for i, cls in enumerate(CLASS_NAMES):
        cls_lower = cls.lower()
        if i >= cm_matrix.shape[0]:
            continue

        tp = cm_matrix[i, i]
        fn = cm_matrix[i, :].sum() - tp          # false negatives
        fp = cm_matrix[:, i].sum() - tp          # false positives
        tn = cm_matrix.sum() - tp - fn - fp      # true negatives

        sensitivity = tp / (tp + fn + 1e-8)
        specificity = tn / (tn + fp + 1e-8)
        ppv         = tp / (tp + fp + 1e-8)      # Positive Predictive Value
        npv         = tn / (tn + fn + 1e-8)      # Negative Predictive Value

        metrics[f"{p}sensitivity_{cls_lower}"] = float(sensitivity)
        metrics[f"{p}specificity_{cls_lower}"] = float(specificity)
        metrics[f"{p}ppv_{cls_lower}"]         = float(ppv)
        metrics[f"{p}npv_{cls_lower}"]         = float(npv)

    # ── Probability-based metrics (require y_prob) ────────────────────────
    if y_prob is not None:
        y_prob = np.asarray(y_prob)

        # ── Multi-class or Binary AUC ─────────────────────────────────────────
        try:
            if NUM_CLASSES == 2:
                auc_val = float(roc_auc_score(y_true, y_prob[:, 1]))
                metrics[f"{p}auc_ovr"] = auc_val
                metrics[f"{p}auc_ovo"] = auc_val
            else:
                metrics[f"{p}auc_ovr"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
                metrics[f"{p}auc_ovo"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovo", average="macro")
                )
        except Exception as e:
            warnings.warn(f"AUC computation failed: {e}")
            metrics[f"{p}auc_ovr"] = 0.0
            metrics[f"{p}auc_ovo"] = 0.0

        # ── Per-class AUC and Average Precision ───────────────────────────
        if NUM_CLASSES == 2:
            y_bin = np.zeros((len(y_true), 2))
            y_bin[:, 1] = y_true
            y_bin[:, 0] = 1 - y_true
        else:
            y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

        for i, cls in enumerate(CLASS_NAMES):
            cls_lower = cls.lower()
            if i >= y_prob.shape[1]:
                continue
            try:
                metrics[f"{p}auc_{cls_lower}"] = float(
                    roc_auc_score(y_bin[:, i], y_prob[:, i])
                )
            except Exception:
                metrics[f"{p}auc_{cls_lower}"] = 0.0

            try:
                metrics[f"{p}avg_precision_{cls_lower}"] = float(
                    average_precision_score(y_bin[:, i], y_prob[:, i])
                )
            except Exception:
                metrics[f"{p}avg_precision_{cls_lower}"] = 0.0

        # ── Macro average precision ───────────────────────────────────────
        try:
            metrics[f"{p}avg_precision_macro"] = float(
                average_precision_score(y_bin, y_prob, average="macro")
            )
        except Exception:
            metrics[f"{p}avg_precision_macro"] = 0.0

        # ── Expected Calibration Error ────────────────────────────────────
        try:
            metrics[f"{p}ece"] = float(
                compute_calibration_error(y_true, y_prob, n_bins=15)
            )
        except Exception:
            pass

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  2. Format metrics as readable string
# ═══════════════════════════════════════════════════════════════════════════

def format_metrics(
    metrics:     Dict[str, float],
    title:       str = "Evaluation Metrics",
    show_groups: bool = True,
) -> str:
    """
    Format a metrics dictionary as a human-readable table.

    Args:
        metrics     : dict from compute_metrics()
        title       : header title
        show_groups : group metrics into sections

    Returns:
        Formatted string ready to print or log
    """
    lines = []
    bar   = "─" * 52

    lines.append(bar)
    lines.append(f"  {title}")
    lines.append(bar)

    if show_groups:
        # ── Overall metrics ───────────────────────────────────────────────
        overall_keys = [
            "accuracy", "balanced_accuracy",
            "f1_macro", "f1_weighted", "f1_micro",
            "precision_macro", "recall_macro",
            "auc_ovr", "auc_ovo",
            "mcc", "cohen_kappa",
            "avg_precision_macro", "ece",
        ]
        lines.append("  OVERALL")
        lines.append("  " + "·" * 48)
        for key in overall_keys:
            # Handle prefixed keys
            val = _find_metric(metrics, key)
            if val is not None:
                lines.append(f"    {key:<30s} : {val:.4f}")

        # ── Per-class metrics ─────────────────────────────────────────────
        for cls in CLASS_NAMES:
            cls_lower = cls.lower()
            lines.append(f"\n  {cls.upper()}")
            lines.append("  " + "·" * 48)
            per_class_keys = [
                f"f1_{cls_lower}", f"precision_{cls_lower}",
                f"recall_{cls_lower}", f"sensitivity_{cls_lower}",
                f"specificity_{cls_lower}", f"ppv_{cls_lower}",
                f"npv_{cls_lower}", f"auc_{cls_lower}",
                f"avg_precision_{cls_lower}",
            ]
            for key in per_class_keys:
                val = _find_metric(metrics, key)
                if val is not None:
                    lines.append(f"    {key:<30s} : {val:.4f}")
    else:
        # Flat list of all metrics
        for key, val in sorted(metrics.items()):
            lines.append(f"  {key:<35s} : {val:.4f}")

    lines.append(bar)
    return "\n".join(lines)


def _find_metric(metrics: dict, key: str) -> Optional[float]:
    """Find a metric by key, handling optional prefixes."""
    if key in metrics:
        return metrics[key]
    # Try with common prefixes
    for prefix in ("val_", "test_", "train_"):
        if prefix + key in metrics:
            return metrics[prefix + key]
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  3. Classification report and confusion matrix
# ═══════════════════════════════════════════════════════════════════════════

def get_classification_report(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    digits:  int = 4,
) -> str:
    """
    Generate sklearn classification report with per-class metrics.

    Args:
        y_true  : ground truth labels
        y_pred  : predicted labels
        digits  : decimal places

    Returns:
        Formatted text report string
    """
    return classification_report(
        y_true,
        y_pred,
        target_names = CLASS_NAMES,
        zero_division = 0,
        digits        = digits,
    )


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """
    Compute confusion matrix as numpy array.

    Returns:
        (NUM_CLASSES, NUM_CLASSES) integer array
        cm[i][j] = number of samples with true label i predicted as j
    """
    return confusion_matrix(
        y_true, y_pred,
        labels = list(range(NUM_CLASSES))
    )


def get_normalized_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: str = "true",
) -> np.ndarray:
    """
    Compute normalized confusion matrix.

    Args:
        normalize : 'true' (row-normalized), 'pred' (col-normalized),
                    or 'all' (total-normalized)

    Returns:
        (NUM_CLASSES, NUM_CLASSES) float array
    """
    cm = confusion_matrix(
        y_true, y_pred,
        labels    = list(range(NUM_CLASSES)),
        normalize = normalize,
    )
    return cm


# ═══════════════════════════════════════════════════════════════════════════
#  4. Calibration Error
# ═══════════════════════════════════════════════════════════════════════════

def compute_calibration_error(
    y_true:    np.ndarray,
    y_prob:    np.ndarray,
    n_bins:    int   = 15,
    norm:      str   = "l1",
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures the difference between predicted confidence and actual
    accuracy across confidence bins. Lower is better (0 = perfect calibration).

    ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|

    Where B_b is the set of samples whose confidence falls in bin b.

    Args:
        y_true : (N,) ground truth labels
        y_prob : (N, C) predicted probabilities
        n_bins : number of confidence bins
        norm   : 'l1' for ECE, 'l2' for MCE variant

    Returns:
        ECE float value in [0, 1]
    """
    confidences = y_prob.max(axis=1)      # (N,) max confidence
    predictions = y_prob.argmax(axis=1)   # (N,) predicted class
    accuracies  = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        # Samples whose confidence falls in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        n_in_bin = in_bin.sum()

        if n_in_bin == 0:
            continue

        acc_in_bin  = accuracies[in_bin].mean()
        conf_in_bin = confidences[in_bin].mean()

        if norm == "l1":
            ece += (n_in_bin / len(y_true)) * abs(acc_in_bin - conf_in_bin)
        else:
            ece += (n_in_bin / len(y_true)) * (acc_in_bin - conf_in_bin) ** 2

    if norm == "l2":
        ece = np.sqrt(ece)

    return float(ece)


def compute_reliability_diagram_data(
    y_true:  np.ndarray,
    y_prob:  np.ndarray,
    n_bins:  int = 15,
) -> dict:
    """
    Compute data for a reliability (calibration) diagram.

    Returns:
        dict with:
            bin_centers    : center of each confidence bin
            bin_accuracies : mean accuracy in each bin
            bin_confidences: mean confidence in each bin
            bin_counts     : number of samples in each bin
    """
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    accuracies  = (predictions == y_true).astype(float)

    bin_boundaries  = np.linspace(0, 1, n_bins + 1)
    bin_centers     = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    bin_accuracies  = np.zeros(n_bins)
    bin_confidences = np.zeros(n_bins)
    bin_counts      = np.zeros(n_bins, dtype=int)

    for i, (lo, hi) in enumerate(zip(bin_boundaries[:-1], bin_boundaries[1:])):
        in_bin = (confidences > lo) & (confidences <= hi)
        if in_bin.sum() > 0:
            bin_accuracies[i]  = accuracies[in_bin].mean()
            bin_confidences[i] = confidences[in_bin].mean()
            bin_counts[i]      = in_bin.sum()

    return {
        "bin_centers":     bin_centers,
        "bin_accuracies":  bin_accuracies,
        "bin_confidences": bin_confidences,
        "bin_counts":      bin_counts,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  5. MetricTracker — accumulates metrics across batches
# ═══════════════════════════════════════════════════════════════════════════

class MetricTracker:
    """
    Accumulates predictions and labels across batches during an epoch,
    then computes all metrics at the end of the epoch.

    Also tracks running loss.

    Usage:
        tracker = MetricTracker()

        for batch in loader:
            loss = criterion(output, labels)
            tracker.update(
                preds  = output.argmax(1).cpu().numpy(),
                labels = labels.cpu().numpy(),
                probs  = softmax(output).cpu().numpy(),
                loss   = loss.item(),
                n      = len(labels),
            )

        metrics = tracker.compute()
        tracker.reset()
    """

    def __init__(self):
        self._all_preds  : List[np.ndarray] = []
        self._all_labels : List[np.ndarray] = []
        self._all_probs  : List[np.ndarray] = []
        self._total_loss : float = 0.0
        self._n_samples  : int   = 0

    def reset(self):
        """Clear accumulated data."""
        self._all_preds  = []
        self._all_labels = []
        self._all_probs  = []
        self._total_loss = 0.0
        self._n_samples  = 0

    def update(
        self,
        preds:  np.ndarray,
        labels: np.ndarray,
        probs:  Optional[np.ndarray] = None,
        loss:   float = 0.0,
        n:      int   = 1,
    ):
        """
        Add a batch of predictions.

        Args:
            preds  : (B,) predicted class indices
            labels : (B,) ground truth class indices
            probs  : (B, C) predicted probabilities (optional)
            loss   : batch loss value
            n      : batch size
        """
        self._all_preds.append(np.asarray(preds))
        self._all_labels.append(np.asarray(labels))
        if probs is not None:
            self._all_probs.append(np.asarray(probs))
        self._total_loss += loss * n
        self._n_samples  += n

    def compute(self, prefix: str = "") -> Dict[str, float]:
        """
        Compute all metrics from accumulated data.

        Returns:
            dict of metric_name → float
        """
        if self._n_samples == 0:
            return {}

        y_true = np.concatenate(self._all_labels)
        y_pred = np.concatenate(self._all_preds)
        y_prob = (
            np.concatenate(self._all_probs)
            if self._all_probs else None
        )

        metrics = compute_metrics(y_true, y_pred, y_prob, prefix=prefix)
        metrics[f"{prefix}loss"] = self._total_loss / max(self._n_samples, 1)

        return metrics

    @property
    def avg_loss(self) -> float:
        return self._total_loss / max(self._n_samples, 1)

    @property
    def n_samples(self) -> int:
        return self._n_samples

    def get_arrays(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (y_true, y_pred, y_prob) arrays."""
        y_true = np.concatenate(self._all_labels)
        y_pred = np.concatenate(self._all_preds)
        y_prob = np.concatenate(self._all_probs) if self._all_probs else None
        return y_true, y_pred, y_prob