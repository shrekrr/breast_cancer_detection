"""
src/models/densenet.py
─────────────────────────────────────────────────────────────────────────────
DenseNet-121 backbone with:
  • Custom classification head
  • Grad-CAM and Grad-CAM++ support
  • Dense block feature extraction hooks
  • Freeze / unfreeze helpers
─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import cv2


class DenseNet121Model(nn.Module):
    """
    DenseNet-121 with a custom classification head for breast cancer detection.

    DenseNet's dense connectivity makes it naturally good for medical imaging
    because it reuses low-level features (edges, textures) throughout the
    network — crucial for detecting subtle calcifications.

    Architecture:
        Input (224×224×3)
            ↓
        DenseNet-121 Dense Blocks (1–4) + Transition Layers
            ↓
        Batch Normalization + ReLU
            ↓
        Global Average Pool
            ↓
        Dropout → Linear(1024→hidden_dim) → BN → ReLU → Dropout → Linear→num_classes

    Args:
        num_classes : output classes
        pretrained  : ImageNet pretrained weights
        dropout     : dropout rate
        hidden_dim  : hidden linear layer size
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float   = 0.3,
        hidden_dim: int  = 256,
    ):
        super(DenseNet121Model, self).__init__()

        weights  = models.DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = models.densenet121(weights=weights)
        in_features = backbone.classifier.in_features  # 1024

        # DenseNet feature extractor (all dense blocks + transitions)
        self.features = backbone.features

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(hidden_dim, num_classes),
        )

        # Grad-CAM internal state
        self._activations: torch.Tensor = None
        self._gradients:   torch.Tensor = None
        self._register_gradcam_hooks()

        # Store config
        self.num_classes = num_classes
        self.hidden_dim  = hidden_dim

    # ── Hooks ─────────────────────────────────────────────────────────────

    def _register_gradcam_hooks(self):
        """
        Register hooks on the last dense block (features.denseblock4).
        DenseNet-121 features structure:
            conv0 → norm0 → relu0 → pool0
            denseblock1 → transition1
            denseblock2 → transition2
            denseblock3 → transition3
            denseblock4 → norm5
        """

        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        # Hook on last dense block (before final norm)
        # features[-1] is norm5 (final BN), features[-2] is denseblock4
        target_layer = self.features[-2]  # denseblock4
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)               # (B, 1024, 7, 7)
        out = F.relu(features, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))  # (B, 1024, 1, 1)
        out = torch.flatten(out, 1)               # (B, 1024)
        return self.classifier(out)               # (B, num_classes)

    # ── Grad-CAM ──────────────────────────────────────────────────────────

    def get_gradcam(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = None,
        output_size: tuple = (224, 224),
    ):
        """
        Standard Grad-CAM.

        Returns:
            cam       : (H, W) numpy float32 in [0, 1]
            class_idx : class index used
        """
        self.eval()
        inp = input_tensor.detach().clone().requires_grad_(True)
        out = self.forward(inp)

        if class_idx is None:
            class_idx = out.argmax(dim=1).item()

        self.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0][class_idx] = 1.0
        out.backward(gradient=one_hot)

        grads = self._gradients[0]    # (C, H, W)
        acts  = self._activations[0]  # (C, H, W)

        # Global average pool gradients → importance weights
        weights = grads.mean(dim=(1, 2))

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = F.relu(cam).numpy()
        cam = cv2.resize(cam, output_size)
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

    def get_gradcam_plusplus(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = None,
        output_size: tuple = (224, 224),
    ):
        """Grad-CAM++ with improved second-order weighting."""
        self.eval()
        inp = input_tensor.detach().clone().requires_grad_(True)
        out = self.forward(inp)

        if class_idx is None:
            class_idx = out.argmax(dim=1).item()

        self.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0][class_idx] = 1.0
        out.backward(gradient=one_hot)

        grads = self._gradients[0]
        acts  = self._activations[0]

        grads_sq  = grads ** 2
        grads_cub = grads ** 3
        sum_acts  = acts.sum(dim=(1, 2), keepdim=True)
        alpha_den = 2 * grads_sq + grads_cub * sum_acts + 1e-8
        alpha     = grads_sq / alpha_den
        weights   = (alpha * F.relu(grads)).sum(dim=(1, 2))

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = F.relu(cam).numpy()
        cam = cv2.resize(cam, output_size)
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

    # ── Dense block feature extraction ───────────────────────────────────

    def get_dense_block_features(self, input_tensor: torch.Tensor) -> dict:
        """
        Extract feature maps from each dense block.
        Useful for multi-scale analysis and visualization.

        Returns:
            dict mapping block name → feature tensor
        """
        feature_maps = {}
        x = input_tensor

        block_names = [
            "initial",       # conv0 + bn0 + relu0 + pool0
            "denseblock1",
            "transition1",
            "denseblock2",
            "transition2",
            "denseblock3",
            "transition3",
            "denseblock4",
            "norm5",
        ]

        # Build a mapping of module names
        named_children = dict(self.features.named_children())
        x = self.features.conv0(x)
        x = self.features.norm0(x)
        x = self.features.relu0(x)
        x = self.features.pool0(x)
        feature_maps["initial"] = x.detach()

        for name in ["denseblock1", "transition1", "denseblock2", "transition2",
                     "denseblock3", "transition3", "denseblock4"]:
            if hasattr(self.features, name):
                x = getattr(self.features, name)(x)
                feature_maps[name] = x.detach()

        return feature_maps

    # ── Freeze / unfreeze ─────────────────────────────────────────────────

    def freeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = False
        print("[DenseNet121] Backbone frozen.")

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True
        print("[DenseNet121] Backbone unfrozen.")

    def freeze_up_to_block(self, block_name: str = "denseblock3"):
        """
        Freeze all layers up to and including the specified block.
        Useful for progressive unfreezing.
        """
        freeze = True
        for name, module in self.features.named_children():
            if freeze:
                for p in module.parameters():
                    p.requires_grad = False
            if name == block_name:
                freeze = False
        print(f"[DenseNet121] Frozen up to {block_name}.")

    # ── Utilities ─────────────────────────────────────────────────────────

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_M":     total / 1e6,
            "trainable_M": trainable / 1e6,
            "frozen_M":    (total - trainable) / 1e6,
        }

    def __repr__(self):
        params = self.count_parameters()
        return (
            f"DenseNet121Model(\n"
            f"  backbone    = DenseNet-121\n"
            f"  classifier  = {self.classifier}\n"
            f"  total_params= {params['total_M']:.2f}M\n"
            f")"
        )