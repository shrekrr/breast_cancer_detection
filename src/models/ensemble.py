"""
src/models/ensemble.py
─────────────────────────────────────────────────────────────────────────────
Weighted Soft-Voting Ensemble of EfficientNet-B0, ResNet-50, DenseNet-121.

Features:
  • Weighted averaging of softmax probabilities
  • Hard voting option (majority class)
  • Temperature scaling for probability calibration
  • Per-model checkpoint loading
  • Grad-CAM delegation to primary model
  • Confidence estimation via ensemble variance
─────────────────────────────────────────────────────────────────────────────
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional

from .efficientnet import EfficientNetCBAM
from .resnet       import ResNet50Model
from .densenet     import DenseNet121Model


# ── Model registry ────────────────────────────────────────────────────────

MODEL_REGISTRY: Dict[str, type] = {
    "efficientnet_b0": EfficientNetCBAM,
    "resnet50":        ResNet50Model,
    "densenet121":     DenseNet121Model,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """
    Instantiate a model by name.

    Args:
        name   : one of 'efficientnet_b0', 'resnet50', 'densenet121'
        kwargs : passed to the model constructor

    Returns:
        Instantiated model
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](**kwargs)


# ── Temperature scaling ───────────────────────────────────────────────────

class TemperatureScaling(nn.Module):
    """
    Post-hoc calibration via temperature scaling.
    Calibrates overconfident softmax probabilities.
    """

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(
            torch.tensor([temperature], dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=1e-3)


# ── Ensemble ──────────────────────────────────────────────────────────────

class EnsembleModel(nn.Module):
    """
    Weighted soft-voting ensemble.

    Each sub-model produces logits. The ensemble:
      1. Converts logits to softmax probabilities
      2. Applies per-model weights
      3. Returns the weighted sum of probabilities

    Args:
        model_names     : list of backbone names
        weights         : per-model weights (must sum to 1.0)
        num_classes     : number of output classes
        pretrained      : load ImageNet weights for each model
        dropout         : dropout rate
        hidden_dim      : hidden layer size
        use_temperature : enable temperature scaling
    """

    def __init__(
        self,
        model_names: List[str]    = None,
        weights: List[float]      = None,
        num_classes: int          = 3,
        pretrained: bool          = True,
        dropout: float            = 0.3,
        hidden_dim: int           = 256,
        use_temperature: bool     = False,
    ):
        super(EnsembleModel, self).__init__()

        # Default: EfficientNet + ResNet + DenseNet
        if model_names is None:
            model_names = ["efficientnet_b0", "resnet50", "densenet121"]

        # Default: equal weights
        if weights is None:
            weights = [1.0 / len(model_names)] * len(model_names)

        assert len(model_names) == len(weights), \
            "Number of models and weights must match."
        assert abs(sum(weights) - 1.0) < 1e-4, \
            f"Weights must sum to 1.0, got {sum(weights):.4f}"

        self.model_names = model_names
        self.weights     = weights
        self.num_classes = num_classes

        # Build sub-models
        self.models = nn.ModuleList([
            build_model(
                name,
                num_classes = num_classes,
                pretrained  = pretrained,
                dropout     = dropout,
                hidden_dim  = hidden_dim,
            )
            for name in model_names
        ])

        # Optional temperature scaling per model
        self.use_temperature = use_temperature
        if use_temperature:
            self.temperature_scalers = nn.ModuleList([
                TemperatureScaling(temperature=1.0)
                for _ in model_names
            ])

    # ── Forward: soft voting ──────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Weighted average of softmax probabilities.

        Returns:
            Tensor of shape (B, num_classes) — weighted average probabilities
        """
        weighted_probs = []

        for i, (model, weight) in enumerate(zip(self.models, self.weights)):
            logits = model(x)

            # Apply temperature scaling if enabled
            if self.use_temperature:
                logits = self.temperature_scalers[i](logits)

            probs = F.softmax(logits, dim=1)      # (B, num_classes)
            weighted_probs.append(probs * weight)

        # Sum weighted probabilities
        ensemble_probs = torch.stack(weighted_probs, dim=0).sum(dim=0)  # (B, num_classes)
        return ensemble_probs

    # ── Hard voting ───────────────────────────────────────────────────────

    def hard_vote(self, x: torch.Tensor) -> torch.Tensor:
        """
        Hard (majority) voting across sub-models.
        Each model votes for the class with highest probability.

        Returns:
            Tensor of shape (B,) — winning class indices
        """
        votes = torch.zeros(x.size(0), self.num_classes, device=x.device)

        for model in self.models:
            logits = model(x)
            preds  = logits.argmax(dim=1)           # (B,)
            for b in range(x.size(0)):
                votes[b, preds[b]] += 1

        return votes.argmax(dim=1)

    # ── Per-model predictions (for analysis) ─────────────────────────────

    @torch.no_grad()
    def per_model_predictions(self, x: torch.Tensor) -> dict:
        """
        Return individual predictions and probabilities from each model.
        Useful for ensemble analysis and disagreement detection.

        Returns:
            dict mapping model_name → {"probs": tensor, "pred": tensor}
        """
        results = {}
        for name, model in zip(self.model_names, self.models):
            logits = model(x)
            probs  = F.softmax(logits, dim=1)
            results[name] = {
                "probs": probs.cpu(),
                "pred":  probs.argmax(dim=1).cpu(),
            }
        return results

    # ── Ensemble uncertainty (variance) ──────────────────────────────────

    @torch.no_grad()
    def ensemble_uncertainty(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute ensemble uncertainty as variance of per-model softmax probs.
        High variance → models disagree → uncertain prediction.

        Returns:
            uncertainty : (B, num_classes) variance tensor
        """
        all_probs = []
        for model in self.models:
            logits = model(x)
            probs  = F.softmax(logits, dim=1)
            all_probs.append(probs)

        stacked = torch.stack(all_probs, dim=0)  # (n_models, B, num_classes)
        return stacked.var(dim=0)                 # (B, num_classes)

    # ── Grad-CAM delegation ───────────────────────────────────────────────

    def get_gradcam(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = None,
        model_idx: int = 0,
    ):
        """
        Delegate Grad-CAM to a specific sub-model.

        Args:
            input_tensor : (1, 3, H, W) input
            class_idx    : target class (None = argmax)
            model_idx    : which sub-model to use (default 0 = primary)

        Returns:
            cam, class_idx
        """
        return self.models[model_idx].get_gradcam(input_tensor, class_idx)

    def get_gradcam_plusplus(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = None,
        model_idx: int = 0,
    ):
        """Delegate Grad-CAM++ to a specific sub-model."""
        model = self.models[model_idx]
        if hasattr(model, "get_gradcam_plusplus"):
            return model.get_gradcam_plusplus(input_tensor, class_idx)
        return model.get_gradcam(input_tensor, class_idx)

    # ── Checkpoint management ─────────────────────────────────────────────

    def load_individual_checkpoints(self, paths: Dict[str, str]):
        """
        Load per-model checkpoints from a dictionary.

        Args:
            paths : {"efficientnet_b0": "path/to/eff.pth", ...}

        Example:
            ensemble.load_individual_checkpoints({
                "efficientnet_b0": "checkpoints/eff_best.pth",
                "resnet50":        "checkpoints/res_best.pth",
                "densenet121":     "checkpoints/dense_best.pth",
            })
        """
        for model, name in zip(self.models, self.model_names):
            if name in paths and os.path.exists(paths[name]):
                ckpt  = torch.load(paths[name], map_location="cpu")
                state = ckpt.get("model", ckpt)
                model.load_state_dict(state)
                print(f"  [Ensemble] Loaded {name} from {paths[name]}")
            else:
                print(f"  [Ensemble] No checkpoint for {name} — using current weights")

    def save_individual_checkpoints(self, save_dir: str, suffix: str = ""):
        """Save each sub-model's weights to separate files."""
        os.makedirs(save_dir, exist_ok=True)
        for model, name in zip(self.models, self.model_names):
            path = os.path.join(save_dir, f"{name}{suffix}.pth")
            torch.save(model.state_dict(), path)
            print(f"  [Ensemble] Saved {name} → {path}")

    # ── Backbone freeze / unfreeze ────────────────────────────────────────

    def freeze_backbones(self):
        for model in self.models:
            if hasattr(model, "freeze_backbone"):
                model.freeze_backbone()

    def unfreeze_backbones(self):
        for model in self.models:
            if hasattr(model, "unfreeze_backbone"):
                model.unfreeze_backbone()

    # ── Utilities ─────────────────────────────────────────────────────────

    def count_parameters(self) -> dict:
        result = {}
        total_all = 0
        for name, model in zip(self.model_names, self.models):
            params = sum(p.numel() for p in model.parameters())
            result[name] = f"{params / 1e6:.2f}M"
            total_all   += params
        result["total_ensemble"] = f"{total_all / 1e6:.2f}M"
        return result

    def set_weights(self, new_weights: List[float]):
        """Update ensemble weights at inference time."""
        assert abs(sum(new_weights) - 1.0) < 1e-4, "Weights must sum to 1.0"
        assert len(new_weights) == len(self.weights)
        self.weights = new_weights
        print(f"[Ensemble] Updated weights: {dict(zip(self.model_names, new_weights))}")

    def __repr__(self):
        params = self.count_parameters()
        lines = ["EnsembleModel("]
        for name, weight in zip(self.model_names, self.weights):
            lines.append(f"  {name}: weight={weight:.2f}, params={params[name]}")
        lines.append(f"  total={params['total_ensemble']}")
        lines.append(")")
        return "\n".join(lines)