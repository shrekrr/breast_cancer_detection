"""
src/models/resnet.py
─────────────────────────────────────────────────────────────────────────────
ResNet-50 backbone with:
  • Custom classification head (Dropout → Linear → BN → ReLU → Linear)
  • Grad-CAM and Grad-CAM++ support
  • Freeze / unfreeze helpers
  • Layer-wise learning rate support via parameter groups
─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import cv2


class ResNet50Model(nn.Module):
    """
    ResNet-50 with a custom classification head for multi-class mammogram
    classification.

    Architecture:
        Input (224×224×3)
            ↓
        ResNet-50 Feature Extractor (layers 1–4)
            ↓
        Global Average Pool
            ↓
        Dropout → Linear(2048→hidden_dim) → BN → ReLU → Dropout → Linear(hidden_dim→num_classes)

    Args:
        num_classes : number of output classes
        pretrained  : load ImageNet weights
        dropout     : dropout probability
        hidden_dim  : hidden layer size
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float   = 0.3,
        hidden_dim: int  = 256,
    ):
        super(ResNet50Model, self).__init__()

        weights  = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features  # 2048

        # Remove the final fully connected layer and the avgpool
        # Keep all convolutional layers: conv1, bn1, relu, maxpool, layer1..4
        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,   # output stride 4
            backbone.layer2,   # output stride 8
            backbone.layer3,   # output stride 16
            backbone.layer4,   # output stride 32
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Custom head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(hidden_dim, num_classes),
        )

        # Grad-CAM state
        self._activations: torch.Tensor = None
        self._gradients:   torch.Tensor = None
        self._register_gradcam_hooks()

    # ── Hooks ─────────────────────────────────────────────────────────────

    def _register_gradcam_hooks(self):
        """Hook on layer4 (last residual block) for Grad-CAM."""

        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        # features[-1] = layer4
        self.features[-1].register_forward_hook(forward_hook)
        self.features[-1].register_full_backward_hook(backward_hook)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)         # (B, 2048, 7, 7)
        x = self.avgpool(x)           # (B, 2048, 1, 1)
        x = torch.flatten(x, 1)       # (B, 2048)
        return self.classifier(x)     # (B, num_classes)

    # ── Grad-CAM ──────────────────────────────────────────────────────────

    def get_gradcam(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = None,
        output_size: tuple = (224, 224),
    ):
        """
        Standard Grad-CAM heatmap generation.

        Returns:
            cam       : (H, W) numpy float32 array in [0, 1]
            class_idx : class index used for backprop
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

        weights = grads.mean(dim=(1, 2))
        cam     = torch.zeros(acts.shape[1:], dtype=torch.float32)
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
        """Grad-CAM++ for better multi-instance localization."""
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

    # ── Layer-wise learning rates ─────────────────────────────────────────

    def get_parameter_groups(self, base_lr: float = 1e-4, multiplier: float = 0.1):
        """
        Return parameter groups with different learning rates for each layer.
        Earlier layers get lower LR (multiplier * base_lr).
        Later layers and head get full base_lr.
        """
        layer_names = ["features.0", "features.1", "features.2", "features.3",
                       "features.4", "features.5", "features.6", "features.7"]
        groups = []
        for i, name in enumerate(layer_names):
            lr = base_lr * (multiplier ** (len(layer_names) - i - 1))
            params = [p for n, p in self.named_parameters()
                      if n.startswith(name) and p.requires_grad]
            if params:
                groups.append({"params": params, "lr": lr, "name": name})

        # Classifier head — full learning rate
        head_params = [p for n, p in self.named_parameters()
                       if n.startswith("classifier") and p.requires_grad]
        groups.append({"params": head_params, "lr": base_lr, "name": "classifier"})
        return groups

    # ── Freeze / unfreeze ─────────────────────────────────────────────────

    def freeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = False
        print("[ResNet50] Backbone frozen.")

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True
        print("[ResNet50] Backbone unfrozen.")

    def freeze_early_layers(self, n_layers: int = 6):
        """Freeze the first n_layers of the feature extractor."""
        layers = list(self.features.children())
        for layer in layers[:n_layers]:
            for p in layer.parameters():
                p.requires_grad = False
        print(f"[ResNet50] First {n_layers} layers frozen.")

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
            f"ResNet50Model(\n"
            f"  backbone    = ResNet-50\n"
            f"  classifier  = {self.classifier}\n"
            f"  total_params= {params['total_M']:.2f}M\n"
            f")"
        )