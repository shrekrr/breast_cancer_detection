"""
src/training/losses.py
─────────────────────────────────────────────────────────────────────────────
Loss functions for imbalanced medical image classification.

Implements:
  1. FocalLoss
       - Down-weights easy examples, focuses on hard/misclassified ones
       - Critical for Mini-MIAS: Normal (64%) >> Malignant (16%)
       - Paper: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017

  2. LabelSmoothingCrossEntropy
       - Prevents overconfident predictions
       - Acts as regularization — improves calibration
       - Paper: Szegedy et al., "Rethinking Inception Architecture", CVPR 2016

  3. CombinedLoss
       - Weighted sum of Focal + CrossEntropy
       - Focal handles imbalance; CE provides stable gradients early in training

  4. SymmetricCrossEntropy
       - Robust to label noise (handles mislabeled mammograms)
       - Paper: Wang et al., "Symmetric Cross Entropy for Robust Learning", ICCV 2019

  5. build_loss
       - Factory function: build any loss from config dict

─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Union


# ═══════════════════════════════════════════════════════════════════════════
#  1. Focal Loss
# ═══════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss.

    Standard CrossEntropy:
        CE(p_t) = -log(p_t)

    Focal Loss adds a modulating factor:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where:
        p_t    = model probability for ground truth class
        gamma  = focusing parameter (>0 reduces loss for easy examples)
        alpha  = per-class balancing weight

    Effect:
        - gamma=0: reduces to weighted CrossEntropy
        - gamma=2: typical setting, down-weights well-classified examples by 4x
        - Easy examples (p_t > 0.9): weight ≈ 0.01 (barely contribute)
        - Hard examples (p_t < 0.5): weight ≈ 0.25 (major contributors)

    Args:
        gamma          : focusing parameter (default 2.0)
        alpha          : per-class weights as list [w0, w1, w2] or None for uniform
        reduction      : 'mean', 'sum', or 'none'
        label_smoothing: label smoothing factor in [0, 1). Smooths the one-hot
                         target to reduce overconfidence.
        ignore_index   : class index to ignore (e.g., background class)

    Example:
        criterion = FocalLoss(gamma=2.0, alpha=[1.0, 2.0, 2.5])
        loss = criterion(logits, targets)
    """

    def __init__(
        self,
        gamma:           float            = 2.0,
        alpha:           Optional[list]   = None,
        reduction:       str              = "mean",
        label_smoothing: float            = 0.0,
        ignore_index:    int              = -100,
    ):
        super(FocalLoss, self).__init__()

        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if label_smoothing < 0 or label_smoothing >= 1:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none'")

        self.gamma           = gamma
        self.reduction       = reduction
        self.label_smoothing = label_smoothing
        self.ignore_index    = ignore_index

        # Register alpha as buffer so it moves to correct device with .to(device)
        if alpha is not None:
            alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
            # Normalize so weights sum to num_classes (keeps loss scale stable)
            alpha_tensor = alpha_tensor / alpha_tensor.sum() * len(alpha)
            self.register_buffer("alpha", alpha_tensor)
        else:
            self.alpha = None

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits  : (B, C) raw model output (before softmax)
            targets : (B,) integer class labels

        Returns:
            Scalar loss value (if reduction='mean' or 'sum')
            or (B,) per-sample loss (if reduction='none')
        """
        B, C = logits.shape

        # ── Handle ignore_index ───────────────────────────────────────────
        if self.ignore_index >= 0:
            valid_mask = targets != self.ignore_index
            logits  = logits[valid_mask]
            targets = targets[valid_mask]
            if logits.numel() == 0:
                return logits.sum() * 0   # return zero with grad

        # ── Label smoothing ───────────────────────────────────────────────
        if self.label_smoothing > 0:
            # Smooth targets: one-hot → soft labels
            # target class: 1 - eps + eps/C
            # other classes:             eps/C
            with torch.no_grad():
                smooth_targets = torch.zeros_like(logits)
                smooth_targets.fill_(self.label_smoothing / C)
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / C)

            # Compute log-softmax
            log_probs = F.log_softmax(logits, dim=1)

            # Cross entropy with smooth targets: -sum(smooth_targets * log_probs)
            ce_loss = -(smooth_targets * log_probs).sum(dim=1)

            # For focal weighting, use p_t = exp(-ce_simple) where ce_simple
            # uses the hard label (not smoothed)
            with torch.no_grad():
                probs_hard = F.softmax(logits, dim=1)
                p_t = probs_hard.gather(1, targets.unsqueeze(1)).squeeze(1)

        else:
            # Standard cross entropy (per sample, no reduction)
            ce_loss = F.cross_entropy(logits, targets, reduction="none")

            # p_t: probability assigned to the correct class
            with torch.no_grad():
                probs = F.softmax(logits, dim=1)
                p_t   = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # ── Focal weighting: (1 - p_t)^gamma ─────────────────────────────
        focal_weight = (1.0 - p_t) ** self.gamma

        # ── Alpha weighting (class balancing) ─────────────────────────────
        if self.alpha is not None:
            alpha_t      = self.alpha[targets]         # (B,)
            focal_weight = alpha_t * focal_weight

        # ── Final loss ────────────────────────────────────────────────────
        loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss   # (B,)

    def extra_repr(self) -> str:
        return (
            f"gamma={self.gamma}, "
            f"alpha={self.alpha.tolist() if self.alpha is not None else None}, "
            f"label_smoothing={self.label_smoothing}, "
            f"reduction={self.reduction}"
        )


# ═══════════════════════════════════════════════════════════════════════════
#  2. Label Smoothing Cross Entropy
# ═══════════════════════════════════════════════════════════════════════════

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross Entropy with label smoothing.

    Smooths the one-hot target distribution:
        y_smooth = (1 - eps) * y_onehot + eps / C

    This prevents the model from becoming overconfident and
    improves calibration — important when mammogram annotations
    may not be perfectly consistent between radiologists.

    Args:
        smoothing : smoothing factor epsilon in [0.0, 1.0)
        reduction : 'mean', 'sum', or 'none'

    Example:
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        loss = criterion(logits, targets)
    """

    def __init__(
        self,
        smoothing: float = 0.1,
        reduction: str   = "mean",
    ):
        super(LabelSmoothingCrossEntropy, self).__init__()

        assert 0.0 <= smoothing < 1.0, f"smoothing must be in [0, 1), got {smoothing}"
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits  : (B, C) raw model output
            targets : (B,) integer class labels

        Returns:
            Scalar or (B,) loss
        """
        B, C = logits.shape
        log_probs = F.log_softmax(logits, dim=1)

        # Smooth targets
        with torch.no_grad():
            smooth_targets = torch.full(
                (B, C),
                fill_value = self.smoothing / C,
                device     = logits.device,
                dtype      = logits.dtype,
            )
            smooth_targets.scatter_(
                1,
                targets.unsqueeze(1),
                1.0 - self.smoothing + self.smoothing / C,
            )

        # Loss: negative sum of smooth_targets * log_probs
        loss = -(smooth_targets * log_probs).sum(dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def extra_repr(self) -> str:
        return f"smoothing={self.smoothing}, reduction={self.reduction}"


# ═══════════════════════════════════════════════════════════════════════════
#  3. Combined Loss
# ═══════════════════════════════════════════════════════════════════════════

class CombinedLoss(nn.Module):
    """
    Weighted combination of Focal Loss and Label-Smoothing Cross Entropy.

    Motivation:
        - Focal Loss alone can be unstable in early training because
          the modulating factor (1-p_t)^gamma is large when p_t is small,
          causing large gradients on hard examples before the model
          has learned basic features.
        - Label-smoothing CE provides a stable, well-behaved gradient
          during early training.
        - Combining them: best of both worlds.

    Loss = focal_weight * FocalLoss + ce_weight * LabelSmoothingCE

    Recommended settings:
        Early training:  focal_weight=0.3, ce_weight=0.7
        Later training:  focal_weight=0.7, ce_weight=0.3

    Args:
        focal_weight    : weight for focal loss term
        ce_weight       : weight for cross entropy term
        gamma           : focal loss gamma
        alpha           : per-class weights for focal loss
        label_smoothing : smoothing for both losses

    Example:
        criterion = CombinedLoss(focal_weight=0.7, ce_weight=0.3)
        loss = criterion(logits, targets)
    """

    def __init__(
        self,
        focal_weight:    float          = 0.7,
        ce_weight:       float          = 0.3,
        gamma:           float          = 2.0,
        alpha:           Optional[list] = None,
        label_smoothing: float          = 0.1,
    ):
        super(CombinedLoss, self).__init__()

        if abs(focal_weight + ce_weight - 1.0) > 1e-4:
            raise ValueError(
                f"focal_weight + ce_weight should equal 1.0, "
                f"got {focal_weight + ce_weight:.4f}"
            )

        self.focal_weight = focal_weight
        self.ce_weight    = ce_weight

        self.focal_loss = FocalLoss(
            gamma           = gamma,
            alpha           = alpha,
            reduction       = "mean",
            label_smoothing = label_smoothing,
        )
        self.ce_loss = LabelSmoothingCrossEntropy(
            smoothing = label_smoothing,
            reduction = "mean",
        )

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        fl = self.focal_loss(logits, targets)
        ce = self.ce_loss(logits, targets)
        return self.focal_weight * fl + self.ce_weight * ce

    def extra_repr(self) -> str:
        return f"focal_weight={self.focal_weight}, ce_weight={self.ce_weight}"


# ═══════════════════════════════════════════════════════════════════════════
#  4. Symmetric Cross Entropy (noise-robust)
# ═══════════════════════════════════════════════════════════════════════════

class SymmetricCrossEntropy(nn.Module):
    """
    Symmetric Cross Entropy — robust to label noise.

    SCE = alpha * CE(p, q) + beta * CE(q, p)

    Where:
        CE(p, q) = -sum(p * log(q))  — standard CE, model learns from labels
        CE(q, p) = -sum(q * log(p))  — reverse CE, model avoids overfit to noise

    The reverse CE term penalizes the model for being very confident on
    noisy labels, making training more robust.

    Args:
        alpha : weight for standard CE (default 0.1 for noisy labels)
        beta  : weight for reverse CE  (default 1.0)
        num_classes : number of classes
        smoothing   : small constant added to predictions for numerical stability

    Paper: Wang et al., "Symmetric Cross Entropy for Robust Learning with
           Noisy Labels", ICCV 2019
    """

    def __init__(
        self,
        alpha:       float = 0.1,
        beta:        float = 1.0,
        num_classes: int   = 3,
        smoothing:   float = 1e-4,
    ):
        super(SymmetricCrossEntropy, self).__init__()
        self.alpha       = alpha
        self.beta        = beta
        self.num_classes = num_classes
        self.smoothing   = smoothing

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        B, C = logits.shape

        # Predictions (softmax)
        probs = F.softmax(logits, dim=1)
        probs = torch.clamp(probs, min=self.smoothing, max=1.0 - self.smoothing)

        # One-hot targets
        one_hot = torch.zeros(B, C, device=logits.device)
        one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
        one_hot = torch.clamp(one_hot, min=self.smoothing / C, max=1.0)

        # Standard CE: -sum(one_hot * log(probs))
        ce = -(one_hot * torch.log(probs)).sum(dim=1).mean()

        # Reverse CE: -sum(probs * log(one_hot))
        rce = -(probs * torch.log(one_hot)).sum(dim=1).mean()

        return self.alpha * ce + self.beta * rce


# ═══════════════════════════════════════════════════════════════════════════
#  5. Class-weighted Cross Entropy wrapper
# ═══════════════════════════════════════════════════════════════════════════

class ClassWeightedCrossEntropy(nn.Module):
    """
    Standard CrossEntropyLoss with automatic class weight computation.

    Computes class weights from training label distribution and passes them
    to nn.CrossEntropyLoss as the `weight` argument.

    Args:
        class_counts    : list of sample counts per class [n0, n1, n2]
        label_smoothing : label smoothing factor
        reduction       : 'mean' or 'sum'

    Example:
        criterion = ClassWeightedCrossEntropy(
            class_counts=[208, 63, 51],
            label_smoothing=0.1,
        )
        loss = criterion(logits, targets)
    """

    def __init__(
        self,
        class_counts:    List[int],
        label_smoothing: float = 0.0,
        reduction:       str   = "mean",
    ):
        super(ClassWeightedCrossEntropy, self).__init__()

        counts = torch.tensor(class_counts, dtype=torch.float32)
        total  = counts.sum()
        n_cls  = len(counts)

        # Weight inversely proportional to frequency
        # weight_i = total / (n_classes * count_i)
        weights = total / (n_cls * counts)

        # Normalize to mean=1 for scale stability
        weights = weights / weights.mean()

        self.register_buffer("weights", weights)

        self.loss_fn = nn.CrossEntropyLoss(
            weight          = weights,
            label_smoothing = label_smoothing,
            reduction       = reduction,
        )

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return self.loss_fn(logits, targets)


# ═══════════════════════════════════════════════════════════════════════════
#  6. Loss factory
# ═══════════════════════════════════════════════════════════════════════════

def build_loss(cfg: dict) -> nn.Module:
    """
    Build a loss function from a configuration dictionary.

    Reads the following keys from cfg:
        loss            : loss type string (see below)
        focal_gamma     : gamma for focal loss (default 2.0)
        focal_alpha     : per-class alpha weights as list (default None)
        label_smoothing : smoothing factor (default 0.1)
        focal_weight    : weight for focal term in combined loss (default 0.7)
        ce_weight       : weight for CE term in combined loss (default 0.3)

    Supported loss types:
        "focal"               → FocalLoss
        "label_smoothing"     → LabelSmoothingCrossEntropy
        "combined"            → CombinedLoss (Focal + LabelSmoothingCE)
        "cross_entropy"       → nn.CrossEntropyLoss with label smoothing
        "symmetric"           → SymmetricCrossEntropy
        "class_weighted"      → ClassWeightedCrossEntropy

    Args:
        cfg : training config dictionary

    Returns:
        nn.Module loss function

    Example:
        cfg = {
            "loss": "focal",
            "focal_gamma": 2.0,
            "focal_alpha": [1.0, 2.0, 2.5],
            "label_smoothing": 0.1,
        }
        criterion = build_loss(cfg)
    """
    loss_type = cfg.get("loss", "focal").lower().strip()
    gamma     = float(cfg.get("focal_gamma",     2.0))
    alpha     = cfg.get("focal_alpha",    None)
    smoothing = float(cfg.get("label_smoothing", 0.1))
    fw        = float(cfg.get("focal_weight",    0.7))
    cw        = float(cfg.get("ce_weight",       0.3))

    if loss_type == "focal":
        print(f"  Loss: FocalLoss(gamma={gamma}, alpha={alpha}, smoothing={smoothing})")
        return FocalLoss(
            gamma           = gamma,
            alpha           = alpha,
            label_smoothing = smoothing,
        )

    elif loss_type == "label_smoothing":
        print(f"  Loss: LabelSmoothingCrossEntropy(smoothing={smoothing})")
        return LabelSmoothingCrossEntropy(smoothing=smoothing)

    elif loss_type == "combined":
        print(f"  Loss: CombinedLoss(focal={fw}, ce={cw}, gamma={gamma}, smoothing={smoothing})")
        return CombinedLoss(
            focal_weight    = fw,
            ce_weight       = cw,
            gamma           = gamma,
            alpha           = alpha,
            label_smoothing = smoothing,
        )

    elif loss_type == "cross_entropy":
        print(f"  Loss: CrossEntropyLoss(label_smoothing={smoothing})")
        return nn.CrossEntropyLoss(label_smoothing=smoothing)

    elif loss_type == "symmetric":
        alpha_sce = float(cfg.get("sce_alpha", 0.1))
        beta_sce  = float(cfg.get("sce_beta",  1.0))
        print(f"  Loss: SymmetricCrossEntropy(alpha={alpha_sce}, beta={beta_sce})")
        return SymmetricCrossEntropy(
            alpha       = alpha_sce,
            beta        = beta_sce,
            num_classes = cfg.get("num_classes", 3),
        )

    elif loss_type == "class_weighted":
        counts = cfg.get("class_counts", [208, 63, 51])   # Mini-MIAS defaults
        print(f"  Loss: ClassWeightedCrossEntropy(counts={counts}, smoothing={smoothing})")
        return ClassWeightedCrossEntropy(
            class_counts    = counts,
            label_smoothing = smoothing,
        )

    else:
        raise ValueError(
            f"Unknown loss type: '{loss_type}'. "
            f"Choose from: focal, label_smoothing, combined, "
            f"cross_entropy, symmetric, class_weighted"
        )