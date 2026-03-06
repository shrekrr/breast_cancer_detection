"""
src/models/efficientnet.py
─────────────────────────────────────────────────────────────────────────────
EfficientNet-B0 with CBAM attention + Grad-CAM / Grad-CAM++ support.
FIX: All ReLU layers use inplace=False to prevent autograd in-place errors.
─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, Tuple
import warnings


# ═══════════════════════════════════════════════════════════════════════════
#  CBAM — Channel Attention
# ═══════════════════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    """
    CBAM Channel Attention module.
    Squeeze spatial dims → shared MLP → sigmoid channel weights.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid = max(1, in_channels // reduction_ratio)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP implemented as 1×1 convolutions
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=False),   # ← inplace=False
            nn.Conv2d(mid, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


# ═══════════════════════════════════════════════════════════════════════════
#  CBAM — Spatial Attention
# ═══════════════════════════════════════════════════════════════════════════

class SpatialAttention(nn.Module):
    """
    CBAM Spatial Attention module.
    Channel-wise avg+max pool → 7×7 conv → sigmoid spatial weights.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv    = nn.Conv2d(2, 1, kernel_size=kernel_size,
                                 padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True).values
        out     = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(out))


# ═══════════════════════════════════════════════════════════════════════════
#  CBAM — Combined
# ═══════════════════════════════════════════════════════════════════════════

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.
    Sequential channel then spatial attention.
    Paper: Woo et al., ECCV 2018.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16,
                 spatial_kernel: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════
#  EfficientNet-B0 + CBAM
# ═══════════════════════════════════════════════════════════════════════════

class EfficientNetCBAM(nn.Module):
    """
    EfficientNet-B0 backbone with CBAM attention inserted after the last
    MBConv block, followed by a custom classification head.

    KEY FIX: All ReLU activations in the head use inplace=False to avoid
    the autograd in-place modification error during backprop.

    Args:
        num_classes    : number of output classes (default 3)
        pretrained     : load ImageNet weights (default True)
        dropout        : dropout rate before final linear (default 0.3)
        hidden_dim     : hidden dimension of classifier head (default 256)
        use_attention  : whether to insert CBAM (default True)
    """

    def __init__(
        self,
        num_classes:   int  = 3,
        pretrained:    bool = True,
        dropout:       float = 0.3,
        hidden_dim:    int  = 256,
        use_attention: bool = True,
    ):
        super().__init__()

        self.num_classes   = num_classes
        self.use_attention = use_attention

        # ── Load pretrained EfficientNet-B0 ──────────────────────────────
        weights = (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained else None
        )
        backbone = models.efficientnet_b0(weights=weights)

        # ── Feature extractor (all layers except original classifier) ─────
        self.features = backbone.features   # Sequential of MBConv blocks
        self.avgpool  = backbone.avgpool    # AdaptiveAvgPool2d(1,1)

        # EfficientNet-B0 outputs 1280 channels after features
        in_features = 1280

        # ── CBAM attention after final MBConv block ───────────────────────
        if use_attention:
            self.cbam = CBAM(in_channels=in_features, reduction_ratio=16,
                             spatial_kernel=7)
        else:
            self.cbam = nn.Identity()

        # ── Custom classification head ────────────────────────────────────
        # CRITICAL: inplace=False on ALL ReLU layers to prevent autograd errors
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout,        inplace=False),   # ← inplace=False
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=False),                        # ← inplace=False
            nn.Dropout(p=dropout / 2.0,  inplace=False),   # ← inplace=False
            nn.Linear(hidden_dim, num_classes),
        )

        # ── Grad-CAM hook state ───────────────────────────────────────────
        self._gradients:   Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._register_hooks()

    # ── Grad-CAM hooks ────────────────────────────────────────────────────

    def _register_hooks(self):
        """Register forward and backward hooks on the last conv block."""
        target = self.features[-1]   # Last MBConv block

        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        target.register_forward_hook(forward_hook)
        target.register_full_backward_hook(backward_hook)

    # ── Forward pass ──────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : (B, 3, H, W) input tensor

        Returns:
            logits : (B, num_classes)
        """
        x = self.features(x)          # (B, 1280, H', W')
        x = self.cbam(x)              # (B, 1280, H', W')
        x = self.avgpool(x)           # (B, 1280, 1, 1)
        x = torch.flatten(x, 1)       # (B, 1280)
        x = self.classifier(x)        # (B, num_classes)
        return x

    # ── Grad-CAM ──────────────────────────────────────────────────────────

    def get_gradcam(
        self,
        input_tensor: torch.Tensor,
        class_idx:    Optional[int] = None,
        output_size:  Tuple[int, int] = (224, 224),
    ):
        """
        Generate standard Grad-CAM heatmap.

        Args:
            input_tensor : (1, 3, H, W)
            class_idx    : target class (None = argmax)
            output_size  : (W, H) output CAM size

        Returns:
            cam       : (H, W) float32 numpy in [0,1]
            class_idx : class used
        """
        import numpy as np
        import cv2

        self.eval()
        inp = input_tensor.detach().clone()
        inp.requires_grad_(True)

        logits = self(inp)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.zero_grad()
        logits[0, class_idx].backward()

        if self._gradients is None or self._activations is None:
            return np.zeros(output_size[::-1], dtype=np.float32), class_idx

        grads = self._gradients[0] if self._gradients.dim() == 4 else self._gradients
        acts  = self._activations[0] if self._activations.dim() == 4 else self._activations

        alpha = grads.mean(dim=(1, 2))
        cam   = torch.einsum("k,khw->hw", alpha, acts)
        cam   = F.relu(cam)

        cam_np = cam.detach().cpu().numpy()
        cam_np = cv2.resize(cam_np, output_size)
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np.astype(np.float32), class_idx

    def get_gradcam_plusplus(
        self,
        input_tensor: torch.Tensor,
        class_idx:    Optional[int] = None,
        output_size:  Tuple[int, int] = (224, 224),
    ):
        """
        Generate Grad-CAM++ heatmap (better localization for small lesions).

        Args:
            input_tensor : (1, 3, H, W)
            class_idx    : target class (None = argmax)
            output_size  : (W, H) output CAM size

        Returns:
            cam       : (H, W) float32 numpy in [0,1]
            class_idx : class used
        """
        import numpy as np
        import cv2

        self.eval()
        inp = input_tensor.detach().clone()
        inp.requires_grad_(True)

        logits = self(inp)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.zero_grad()
        logits[0, class_idx].backward()

        if self._gradients is None or self._activations is None:
            return np.zeros(output_size[::-1], dtype=np.float32), class_idx

        grads = self._gradients[0] if self._gradients.dim() == 4 else self._gradients
        acts  = self._activations[0] if self._activations.dim() == 4 else self._activations

        grads_sq  = grads ** 2
        grads_cub = grads ** 3
        acts_sum  = acts.sum(dim=(1, 2), keepdim=True)

        alpha_denom = 2.0 * grads_sq + acts_sum * grads_cub + 1e-8
        alpha       = grads_sq / alpha_denom
        weights     = (alpha * F.relu(grads)).sum(dim=(1, 2))
        cam         = torch.einsum("k,khw->hw", weights, acts)
        cam         = F.relu(cam)

        cam_np = cam.detach().cpu().numpy()
        cam_np = cv2.resize(cam_np, output_size)
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np.astype(np.float32), class_idx

    # ── Backbone freeze/unfreeze ──────────────────────────────────────────

    def freeze_backbone(self):
        """Freeze all backbone (features) parameters — only train head."""
        for param in self.features.parameters():
            param.requires_grad = False
        print("[EfficientNetCBAM] Backbone frozen.")

    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters for full fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True
        print("[EfficientNetCBAM] Backbone unfrozen.")

    def unfreeze_last_n_blocks(self, n: int = 3):
        """
        Unfreeze only the last n MBConv blocks (progressive fine-tuning).

        Args:
            n : number of blocks from the end to unfreeze
        """
        blocks = list(self.features.children())
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True
        print(f"[EfficientNetCBAM] Last {n} blocks unfrozen.")

    def count_parameters(self) -> dict:
        """Return dict with total, trainable, and frozen parameter counts."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total":     total,
            "trainable": trainable,
            "frozen":    total - trainable,
        }
