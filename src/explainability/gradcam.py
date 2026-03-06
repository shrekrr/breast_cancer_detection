"""
src/explainability/gradcam.py
─────────────────────────────────────────────────────────────────────────────
Gradient-based visual explanation methods for CNNs.

Implements:
  1. GradCAM
       - Gradient-weighted Class Activation Mapping
       - Uses global average pooled gradients to weight activation maps
       - Paper: Selvaraju et al., "Grad-CAM: Visual Explanations from
         Deep Networks via Gradient-based Localization", ICCV 2017

  2. GradCAMPlusPlus
       - Improved localization using second-order gradients (alpha weights)
       - Better for multiple instances of the same class in one image
       - Paper: Chattopadhay et al., "Grad-CAM++: Generalized Gradient-based
         Visual Explanations for Deep Convolutional Networks", WACV 2018

  3. ScoreCAM
       - Gradient-free: uses activation maps as perturbation masks
       - More faithful than gradient-based methods on some architectures
       - Paper: Wang et al., "Score-CAM: Score-Weighted Visual Explanations
         for Convolutional Neural Networks", CVPR Workshop 2020

  4. Overlay and visualization utilities
       - overlay_cam: blend CAM heatmap onto original image
       - side_by_side_gradcam: concatenate original | heatmap | overlay
       - multi_class_gradcam: generate CAM for all classes at once
       - batch_gradcam: generate CAMs for a whole batch efficiently

─────────────────────────────────────────────────────────────────────────────
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Union
import warnings


# ── Colormap registry ─────────────────────────────────────────────────────
COLORMAPS: Dict[str, int] = {
    "jet":     cv2.COLORMAP_JET,
    "hot":     cv2.COLORMAP_HOT,
    "plasma":  cv2.COLORMAP_PLASMA,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "cool":    cv2.COLORMAP_COOL,
    "bone":    cv2.COLORMAP_BONE,
    "rainbow": cv2.COLORMAP_RAINBOW,
}

CLASS_NAMES = ["Normal", "Benign", "Malignant"]


# ═══════════════════════════════════════════════════════════════════════════
#  Base CAM class
# ═══════════════════════════════════════════════════════════════════════════

class BaseCAM:
    """
    Abstract base class for all CAM methods.

    Handles:
      - Auto-detection of the target convolutional layer
      - Hook registration (forward and backward)
      - Hook cleanup to prevent memory leaks
      - CAM normalization and resizing
      - Device management

    Args:
        model        : PyTorch model (must contain Conv2d layers)
        target_layer : specific nn.Module to hook (None = auto-detect last Conv2d)

    Usage (via subclass):
        explainer = GradCAMPlusPlus(model)
        cam, class_idx = explainer.generate(input_tensor)
        overlay = overlay_cam(original_np, cam)
    """

    def __init__(
        self,
        model:        nn.Module,
        target_layer: Optional[nn.Module] = None,
    ):
        self.model = model
        self.model.eval()

        # Internal state filled by hooks
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None
        self._hooks = []

        # Resolve target layer
        if target_layer is not None:
            self.target_layer = target_layer
        else:
            self.target_layer = self._find_last_conv(model)

        # Register hooks
        self._register_hooks()

    # ── Layer discovery ───────────────────────────────────────────────────

    def _find_last_conv(self, model: nn.Module) -> nn.Module:
        """
        Find the last Conv2d layer in the model.
        Traverses all modules and returns the final one found.

        Returns:
            The last Conv2d module

        Raises:
            ValueError if no Conv2d found
        """
        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module

        if last_conv is None:
            raise ValueError(
                "No Conv2d layer found in model. "
                "Please specify target_layer manually."
            )
        return last_conv

    def _find_layer_by_name(self, model: nn.Module, name: str) -> nn.Module:
        """Find a named layer by dot-separated path (e.g. 'features.8.0')."""
        parts = name.split(".")
        module = model
        for part in parts:
            if part.isdigit():
                module = list(module.children())[int(part)]
            else:
                module = getattr(module, part)
        return module

    # ── Hook management ───────────────────────────────────────────────────

    def _register_hooks(self):
        """Register forward and backward hooks on target_layer."""

        def forward_hook(module, input, output):
            # Store activations — detach to avoid holding computation graph
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            # Store gradients w.r.t. activations
            self._gradients = grad_output[0].detach()

        h1 = self.target_layer.register_forward_hook(forward_hook)
        h2 = self.target_layer.register_full_backward_hook(backward_hook)
        self._hooks.extend([h1, h2])

    def remove_hooks(self):
        """Remove all registered hooks to free memory."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def __del__(self):
        """Cleanup hooks when object is garbage collected."""
        self.remove_hooks()

    # ── CAM post-processing ───────────────────────────────────────────────

    def _postprocess_cam(
        self,
        cam:         torch.Tensor,
        output_size: Tuple[int, int] = (224, 224),
        relu:        bool            = True,
    ) -> np.ndarray:
        """
        Convert raw CAM tensor to normalized numpy array.

        Steps:
            1. ReLU (keep only positive contributions)
            2. Convert to numpy
            3. Resize to output_size via bilinear interpolation
            4. Normalize to [0, 1]

        Args:
            cam         : (H', W') torch.Tensor
            output_size : (W, H) output dimensions for cv2.resize
            relu        : apply ReLU before normalization

        Returns:
            (H, W) float32 numpy array in [0, 1]
        """
        if relu:
            cam = F.relu(cam)

        cam_np = cam.detach().cpu().float().numpy()

        # Resize to match input image size
        cam_np = cv2.resize(
            cam_np,
            output_size,
            interpolation=cv2.INTER_LINEAR,
        )

        # Normalize to [0, 1]
        cam_min = cam_np.min()
        cam_max = cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np.astype(np.float32)

    # ── Abstract generate ─────────────────────────────────────────────────

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx:    Optional[int] = None,
        output_size:  Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int]:
        """
        Generate CAM for the given input.
        Must be implemented by subclasses.

        Args:
            input_tensor : (1, 3, H, W) input image tensor
            class_idx    : target class (None = argmax of output)
            output_size  : (W, H) size of output CAM

        Returns:
            cam       : (H, W) float32 numpy array in [0, 1]
            class_idx : class index used for CAM generation
        """
        raise NotImplementedError


# ═══════════════════════════════════════════════════════════════════════════
#  1. Standard Grad-CAM
# ═══════════════════════════════════════════════════════════════════════════

class GradCAM(BaseCAM):
    """
    Standard Grad-CAM implementation.

    Algorithm:
        1. Forward pass → get class logits and activations A^k (C, H, W)
        2. Backprop gradient of class score w.r.t. A^k → gradients g^k (C, H, W)
        3. Global average pool gradients → weights alpha^k = mean(g^k) over H,W
        4. Weighted sum of activations: L = ReLU(sum_k(alpha^k * A^k))
        5. Resize L to input image size

    The ReLU removes negative contributions (features suppressing the class).

    Args:
        model        : PyTorch model
        target_layer : layer to hook (None = last Conv2d)
    """

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx:    Optional[int]   = None,
        output_size:  Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int]:
        """
        Generate standard Grad-CAM heatmap.

        Args:
            input_tensor : (1, 3, H, W) float32 tensor (normalized)
            class_idx    : target class index (None = argmax prediction)
            output_size  : (W, H) tuple for output CAM size

        Returns:
            cam       : (output_size[1], output_size[0]) float32 in [0,1]
            class_idx : the class used for backprop
        """
        self.model.eval()

        # Clone and enable gradient tracking
        inp = input_tensor.detach().clone()
        inp.requires_grad_(True)

        # ── Forward pass ──────────────────────────────────────────────────
        logits = self.model(inp)

        # Determine target class
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        # ── Backward pass ──────────────────────────────────────────────────
        self.model.zero_grad()

        # One-hot vector for target class
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        # ── Grad-CAM computation ──────────────────────────────────────────
        # self._gradients  : (1, C, H', W') or (C, H', W')
        # self._activations: (1, C, H', W') or (C, H', W')

        if self._gradients is None or self._activations is None:
            warnings.warn("Gradients or activations are None. Check hook registration.")
            return np.zeros(output_size[::-1], dtype=np.float32), class_idx

        grads = self._gradients
        acts  = self._activations

        # Remove batch dimension if present
        if grads.dim() == 4:
            grads = grads[0]   # (C, H', W')
        if acts.dim() == 4:
            acts  = acts[0]    # (C, H', W')

        # Global average pool gradients over spatial dims → importance weights
        # alpha^k = (1/Z) * sum_{i,j} (d score / d A^k_{ij})
        alpha = grads.mean(dim=(1, 2))   # (C,)

        # Weighted combination of activation maps
        # L = sum_k(alpha^k * A^k)
        cam = torch.einsum("k,khw->hw", alpha, acts)  # (H', W')

        # Postprocess: ReLU + resize + normalize
        cam_np = self._postprocess_cam(cam, output_size, relu=True)

        return cam_np, class_idx


# ═══════════════════════════════════════════════════════════════════════════
#  2. Grad-CAM++
# ═══════════════════════════════════════════════════════════════════════════

class GradCAMPlusPlus(BaseCAM):
    """
    Grad-CAM++ implementation with second-order gradient weighting.

    Improvement over Grad-CAM:
        Instead of alpha^k = mean(gradients), uses:
        alpha^k_{ij} = (grad^2) / (2*grad^2 + sum_{a,b}(A^k_{ab} * grad^3))

    This gives pixel-wise alpha weights rather than a single scalar per channel,
    resulting in better localization especially when:
        - Multiple instances of the same class appear in one image
        - The object of interest is small (calcifications in mammograms)
        - Multiple lesions need to be localized simultaneously

    Args:
        model        : PyTorch model
        target_layer : layer to hook (None = last Conv2d)
    """

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx:    Optional[int]   = None,
        output_size:  Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int]:
        """
        Generate Grad-CAM++ heatmap.

        Args:
            input_tensor : (1, 3, H, W) float32 tensor
            class_idx    : target class (None = argmax)
            output_size  : (W, H) output CAM dimensions

        Returns:
            cam       : (H, W) float32 in [0, 1]
            class_idx : class used
        """
        self.model.eval()

        inp = input_tensor.detach().clone()
        inp.requires_grad_(True)

        # ── Forward pass ──────────────────────────────────────────────────
        logits = self.model(inp)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        # ── Backward pass ─────────────────────────────────────────────────
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        # ── Grad-CAM++ alpha computation ──────────────────────────────────
        if self._gradients is None or self._activations is None:
            warnings.warn("Gradients or activations are None.")
            return np.zeros(output_size[::-1], dtype=np.float32), class_idx

        grads = self._gradients
        acts  = self._activations

        if grads.dim() == 4: grads = grads[0]
        if acts.dim()  == 4: acts  = acts[0]

        # Compute second and third order gradients
        # (approximated via squaring/cubing the first-order gradients)
        grads_sq  = grads ** 2           # (C, H', W')
        grads_cub = grads ** 3           # (C, H', W')

        # Sum activations over spatial dims for denominator
        # sum_{a,b} A^k_{ab}: sum over spatial dimensions
        acts_sum = acts.sum(dim=(1, 2), keepdim=True)   # (C, 1, 1)

        # Alpha denominator: 2 * grad^2 + A_sum * grad^3
        alpha_denom = (
            2.0 * grads_sq +
            acts_sum * grads_cub +
            1e-8   # numerical stability
        )

        # Alpha: pixel-wise weights
        alpha = grads_sq / alpha_denom   # (C, H', W')

        # Weights: sum of (alpha * ReLU(gradients)) over spatial dims
        # w^k = sum_{i,j}(alpha^k_{ij} * ReLU(grad^k_{ij}))
        weights = (alpha * F.relu(grads)).sum(dim=(1, 2))   # (C,)

        # Weighted combination of activation maps
        cam = torch.einsum("k,khw->hw", weights, acts)   # (H', W')

        cam_np = self._postprocess_cam(cam, output_size, relu=True)
        return cam_np, class_idx


# ═══════════════════════════════════════════════════════════════════════════
#  3. Score-CAM (gradient-free)
# ═══════════════════════════════════════════════════════════════════════════

class ScoreCAM(BaseCAM):
    """
    Score-CAM: gradient-free class activation mapping.

    Algorithm:
        1. Forward pass → get activations A^k (C, H', W')
        2. Upsample each A^k to input size
        3. Normalize each A^k to [0, 1] (use as soft mask)
        4. Mask input image with A^k: X_masked = X * A^k_normalized
        5. Forward pass of masked image → score s^k for target class
        6. CAM = sum_k(s^k * A^k_normalized)

    Pros:
        - No gradient computation → more stable
        - Not sensitive to gradient saturation
    Cons:
        - Slow (requires C forward passes)
        - Not suitable for real-time inference

    Args:
        model        : PyTorch model
        target_layer : layer to hook (None = last Conv2d)
        batch_size   : number of masked images to process simultaneously
    """

    def __init__(
        self,
        model:        nn.Module,
        target_layer: Optional[nn.Module] = None,
        batch_size:   int                 = 32,
    ):
        super().__init__(model, target_layer)
        self.batch_size = batch_size

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx:    Optional[int]   = None,
        output_size:  Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int]:
        """
        Generate Score-CAM heatmap.

        Args:
            input_tensor : (1, 3, H, W) float32 tensor
            class_idx    : target class (None = argmax)
            output_size  : (W, H) output CAM size

        Returns:
            cam       : (H, W) float32 in [0, 1]
            class_idx : class used
        """
        self.model.eval()
        device = next(self.model.parameters()).device

        inp = input_tensor.to(device)
        H_in, W_in = inp.shape[2], inp.shape[3]

        # ── Forward to get activations ────────────────────────────────────
        with torch.no_grad():
            logits = self.model(inp)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        acts = self._activations
        if acts is None:
            warnings.warn("No activations captured.")
            return np.zeros(output_size[::-1], dtype=np.float32), class_idx

        if acts.dim() == 4:
            acts = acts[0]   # (C, H', W')

        C = acts.shape[0]

        # ── Upsample and normalize each activation map ────────────────────
        # Upsample to input size
        acts_up = F.interpolate(
            acts.unsqueeze(0),    # (1, C, H', W')
            size=(H_in, W_in),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)              # (C, H_in, W_in)

        # Normalize each channel to [0, 1]
        acts_min = acts_up.view(C, -1).min(dim=1)[0].view(C, 1, 1)
        acts_max = acts_up.view(C, -1).max(dim=1)[0].view(C, 1, 1)
        acts_norm = (acts_up - acts_min) / (acts_max - acts_min + 1e-8)

        # ── Compute score for each masked image ───────────────────────────
        scores = torch.zeros(C, device=device)

        # Process in batches to avoid OOM
        for start in range(0, C, self.batch_size):
            end     = min(start + self.batch_size, C)
            batch_k = acts_norm[start:end]   # (B, H_in, W_in)

            # Mask: X * A^k (broadcast over channels)
            # inp: (1, 3, H, W) → masked: (B, 3, H, W)
            masked = inp * batch_k.unsqueeze(1)   # (B, 3, H, W)

            with torch.no_grad():
                out = self.model(masked)           # (B, num_classes)
                s   = F.softmax(out, dim=1)[:, class_idx]   # (B,)

            scores[start:end] = s

        # ── Weighted sum ──────────────────────────────────────────────────
        # CAM = sum_k(score^k * A^k_normalized)
        cam = torch.einsum("k,khw->hw", scores, acts_norm)

        cam_np = self._postprocess_cam(cam, output_size, relu=True)
        return cam_np, class_idx


# ═══════════════════════════════════════════════════════════════════════════
#  4. Multi-class CAM generation
# ═══════════════════════════════════════════════════════════════════════════

def multi_class_gradcam(
    model:        nn.Module,
    input_tensor: torch.Tensor,
    cam_class:    type         = GradCAMPlusPlus,
    output_size:  Tuple[int,int] = (224, 224),
    num_classes:  int          = 3,
) -> Dict[int, np.ndarray]:
    """
    Generate CAM heatmaps for all classes simultaneously.

    Useful for comparing what features activate for each class,
    and for understanding model decision boundaries.

    Args:
        model        : PyTorch model
        input_tensor : (1, 3, H, W) input tensor
        cam_class    : CAM class to use (GradCAM or GradCAMPlusPlus)
        output_size  : (W, H) CAM output dimensions
        num_classes  : number of output classes

    Returns:
        dict mapping class_idx → (H, W) CAM numpy array

    Example:
        cams = multi_class_gradcam(model, tensor)
        for cls_idx, cam in cams.items():
            overlay = overlay_cam(original_np, cam)
    """
    explainer = cam_class(model)
    results   = {}

    for cls_idx in range(num_classes):
        try:
            cam, _ = explainer.generate(
                input_tensor.clone(),
                class_idx   = cls_idx,
                output_size = output_size,
            )
            results[cls_idx] = cam
        except Exception as e:
            warnings.warn(f"CAM generation failed for class {cls_idx}: {e}")
            results[cls_idx] = np.zeros(output_size[::-1], dtype=np.float32)

    explainer.remove_hooks()
    return results


def batch_gradcam(
    model:        nn.Module,
    batch_tensor: torch.Tensor,
    class_indices: Optional[List[int]] = None,
    cam_class:    type                 = GradCAMPlusPlus,
    output_size:  Tuple[int, int]      = (224, 224),
) -> List[Tuple[np.ndarray, int]]:
    """
    Generate CAMs for an entire batch of images.

    Processes one image at a time (required for gradient-based methods)
    but shares the explainer object to avoid repeated hook registration.

    Args:
        model         : PyTorch model
        batch_tensor  : (B, 3, H, W) batch of input tensors
        class_indices : list of target class indices per image
                        (None = use argmax for each image)
        cam_class     : GradCAM or GradCAMPlusPlus
        output_size   : (W, H) output size

    Returns:
        List of (cam_array, class_idx) tuples, one per image in batch
    """
    B = batch_tensor.shape[0]
    explainer = cam_class(model)
    results   = []

    for i in range(B):
        single = batch_tensor[i:i+1]   # (1, 3, H, W)
        cls    = class_indices[i] if class_indices is not None else None
        try:
            cam, pred_cls = explainer.generate(
                single.clone(),
                class_idx   = cls,
                output_size = output_size,
            )
            results.append((cam, pred_cls))
        except Exception as e:
            warnings.warn(f"CAM failed for image {i}: {e}")
            results.append((np.zeros(output_size[::-1], dtype=np.float32), 0))

    explainer.remove_hooks()
    return results


# ═══════════════════════════════════════════════════════════════════════════
#  5. Visualization utilities
# ═══════════════════════════════════════════════════════════════════════════

def overlay_cam(
    original_rgb: np.ndarray,
    cam:          np.ndarray,
    alpha:        float          = 0.45,
    colormap:     str            = "jet",
    output_size:  Optional[Tuple[int,int]] = None,
) -> np.ndarray:
    """
    Blend a CAM heatmap onto the original RGB image.

    Args:
        original_rgb : input image, uint8, shape (H, W, 3)
        cam          : CAM values in [0, 1], shape (H', W')
        alpha        : blending weight for heatmap (0=original, 1=heatmap)
        colormap     : colormap name (jet/hot/plasma/viridis/cool/bone/rainbow)
        output_size  : (W, H) output size. None = use original image size

    Returns:
        Blended overlay, uint8, shape (H, W, 3)
    """
    # Validate colormap
    if colormap not in COLORMAPS:
        warnings.warn(f"Unknown colormap '{colormap}'. Using 'jet'.")
        colormap = "jet"

    # Determine output size
    if output_size is None:
        H, W = original_rgb.shape[:2]
        output_size = (W, H)   # cv2 uses (W, H)

    # Resize original image
    orig = cv2.resize(
        original_rgb.astype(np.uint8),
        output_size,
        interpolation=cv2.INTER_LINEAR,
    )

    # Convert CAM to uint8 and resize
    cam_uint8   = np.uint8(255.0 * np.clip(cam, 0.0, 1.0))
    cam_resized = cv2.resize(
        cam_uint8,
        output_size,
        interpolation=cv2.INTER_LINEAR,
    )

    # Apply colormap
    cv_cmap = COLORMAPS[colormap]
    heatmap = cv2.applyColorMap(cam_resized, cv_cmap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Weighted blend: (1-alpha)*original + alpha*heatmap
    overlay = cv2.addWeighted(
        orig,    1.0 - alpha,
        heatmap, alpha,
        0,
    )
    return overlay


def side_by_side_gradcam(
    original_rgb: np.ndarray,
    cam:          np.ndarray,
    alpha:        float = 0.45,
    colormap:     str   = "jet",
    output_size:  Tuple[int, int] = (224, 224),
    add_labels:   bool = True,
) -> np.ndarray:
    """
    Create a side-by-side comparison image:
        [Original | Heatmap | Overlay]

    Args:
        original_rgb : input image uint8 (H, W, 3)
        cam          : CAM array float32 in [0, 1]
        alpha        : heatmap overlay opacity
        colormap     : colormap name
        output_size  : (W, H) for each panel
        add_labels   : add text labels to each panel

    Returns:
        Wide image (H, 3*W, 3) concatenating all three panels
    """
    W, H = output_size

    # Panel 1: Original
    panel_orig = cv2.resize(
        original_rgb.astype(np.uint8),
        output_size,
        interpolation=cv2.INTER_LINEAR,
    )

    # Panel 2: Heatmap only
    cam_uint8   = np.uint8(255.0 * np.clip(cam, 0.0, 1.0))
    cam_resized = cv2.resize(cam_uint8, output_size, interpolation=cv2.INTER_LINEAR)
    cv_cmap     = COLORMAPS.get(colormap, cv2.COLORMAP_JET)
    heatmap_bgr = cv2.applyColorMap(cam_resized, cv_cmap)
    panel_heat  = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Panel 3: Overlay
    panel_overlay = cv2.addWeighted(
        panel_orig, 1.0 - alpha,
        panel_heat, alpha,
        0,
    )

    # Add text labels
    if add_labels:
        label_configs = [
            (panel_orig,    "Original"),
            (panel_heat,    "Grad-CAM Heatmap"),
            (panel_overlay, "Overlay"),
        ]
        labeled_panels = []
        for panel, label in label_configs:
            p = panel.copy()
            cv2.putText(
                p, label,
                (6, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )
            labeled_panels.append(p)
        return np.concatenate(labeled_panels, axis=1)

    return np.concatenate([panel_orig, panel_heat, panel_overlay], axis=1)


def multi_class_comparison_grid(
    original_rgb: np.ndarray,
    cams:         Dict[int, np.ndarray],
    class_names:  List[str] = None,
    alpha:        float     = 0.45,
    colormap:     str       = "jet",
    output_size:  Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Create a grid showing CAM for each class:

        Row 0: Original | CAM_Normal | CAM_Benign | CAM_Malignant
        Row 1: Empty    | Overlay_N  | Overlay_B  | Overlay_M

    Args:
        original_rgb : original image uint8 (H, W, 3)
        cams         : dict from multi_class_gradcam()
        class_names  : display names for classes
        alpha        : heatmap opacity
        colormap     : colormap name
        output_size  : (W, H) per panel

    Returns:
        Grid image
    """
    if class_names is None:
        class_names = CLASS_NAMES

    W, H = output_size
    n_classes = len(cams)

    orig_resized = cv2.resize(
        original_rgb.astype(np.uint8),
        output_size,
        interpolation=cv2.INTER_LINEAR,
    )

    cv_cmap = COLORMAPS.get(colormap, cv2.COLORMAP_JET)

    # Build rows
    row1_panels = [orig_resized]   # heatmaps row
    row2_panels = [np.zeros_like(orig_resized)]  # overlays row

    for cls_idx in sorted(cams.keys()):
        cam = cams[cls_idx]
        cam_uint8   = np.uint8(255.0 * np.clip(cam, 0.0, 1.0))
        cam_resized = cv2.resize(cam_uint8, output_size, interpolation=cv2.INTER_LINEAR)
        heatmap_bgr = cv2.applyColorMap(cam_resized, cv_cmap)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay     = cv2.addWeighted(orig_resized, 1.0-alpha, heatmap_rgb, alpha, 0)

        # Add class label
        ht = heatmap_rgb.copy()
        ov = overlay.copy()
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)

        for panel, label in [(ht, f"CAM: {cls_name}"), (ov, f"Overlay: {cls_name}")]:
            cv2.putText(panel, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)

        row1_panels.append(ht)
        row2_panels.append(ov)

    row1 = np.concatenate(row1_panels, axis=1)
    row2 = np.concatenate(row2_panels, axis=1)
    return np.concatenate([row1, row2], axis=0)


def cam_to_binary_mask(
    cam:       np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Convert a CAM heatmap to a binary segmentation mask.

    Pixels above threshold are considered "suspicious regions".
    Useful for computing IoU with radiologist annotations.

    Args:
        cam       : float32 CAM array in [0, 1]
        threshold : activation threshold

    Returns:
        uint8 binary mask (0 or 255)
    """
    mask = (cam >= threshold).astype(np.uint8) * 255

    # Optional: morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    return mask


def compute_cam_iou(
    cam1:      np.ndarray,
    cam2:      np.ndarray,
    threshold: float = 0.5,
) -> float:
    """
    Compute IoU between two CAM masks (useful for comparing Grad-CAM vs Grad-CAM++).

    Args:
        cam1, cam2 : float32 CAM arrays in [0, 1]
        threshold  : binarization threshold

    Returns:
        IoU score in [0, 1]
    """
    mask1 = cam1 >= threshold
    mask2 = cam2 >= threshold

    intersection = (mask1 & mask2).sum()
    union        = (mask1 | mask2).sum()

    if union == 0:
        return 0.0
    return float(intersection / union)


def save_gradcam_figure(
    original_rgb: np.ndarray,
    cam:          np.ndarray,
    save_path:    str,
    title:        str   = "",
    pred_class:   str   = "",
    confidence:   float = 0.0,
    alpha:        float = 0.45,
    colormap:     str   = "jet",
    output_size:  Tuple[int, int] = (224, 224),
    dpi:          int   = 150,
):
    """
    Save a publication-quality Grad-CAM figure with title and prediction info.

    Args:
        original_rgb : input image uint8
        cam          : CAM float32 in [0, 1]
        save_path    : where to save (e.g. 'reports/gradcam_sample.png')
        title        : figure title
        pred_class   : predicted class name
        confidence   : prediction confidence in [0, 1]
        alpha        : heatmap opacity
        colormap     : colormap name
        output_size  : (W, H) per panel
        dpi          : figure DPI
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    W, H = output_size

    orig     = cv2.resize(original_rgb.astype(np.uint8), output_size)
    cam_uint8 = np.uint8(255.0 * np.clip(cam, 0.0, 1.0))
    cam_rsz  = cv2.resize(cam_uint8, output_size)
    cv_cmap  = COLORMAPS.get(colormap, cv2.COLORMAP_JET)
    heatmap  = cv2.cvtColor(cv2.applyColorMap(cam_rsz, cv_cmap), cv2.COLOR_BGR2RGB)
    overlay  = cv2.addWeighted(orig, 1.0-alpha, heatmap, alpha, 0)

    fig = plt.figure(figsize=(12, 4.5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.05)

    titles     = ["Original (CLAHE)", "Grad-CAM++ Heatmap", "Overlay"]
    images     = [orig, heatmap, overlay]
    title_colors = ["white", "white", "white"]

    for i, (img, t) in enumerate(zip(images, titles)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.set_title(t, fontsize=10, color="white", pad=4)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor("gray")

    # Super title
    color_map = {"Normal": "#28a745", "Benign": "#ffc107", "Malignant": "#dc3545"}
    c = color_map.get(pred_class, "white")
    main_title = (
        f"{title}  |  Prediction: {pred_class}  ({confidence*100:.1f}%)"
        if pred_class else title
    )
    fig.suptitle(main_title, fontsize=13, color=c, fontweight="bold", y=1.02)
    fig.patch.set_facecolor("#1a1a2e")

    import os
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()