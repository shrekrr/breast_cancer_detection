"""
src/explainability/lime_explainer.py
─────────────────────────────────────────────────────────────────────────────
LIME (Local Interpretable Model-agnostic Explanations) for mammogram
classification.

LIME explains individual predictions by:
  1. Perturbing the input image (masking superpixel segments)
  2. Querying the model with each perturbation
  3. Fitting a locally linear model to the perturbation–prediction pairs
  4. Identifying which superpixels contributed positively/negatively

Why LIME for mammograms?
  - Model-agnostic: works with any architecture
  - Shows WHICH regions matter, not just WHERE activations are high
  - Supports both positive (supports prediction) and negative (against it) regions
  - Can highlight spurious correlations in training data

Paper: Ribeiro et al., "Why Should I Trust You?: Explaining the Predictions
       of Any Classifier", KDD 2016

Dependencies:
  pip install lime scikit-image

─────────────────────────────────────────────────────────────────────────────
"""

import os
import numpy as np
import warnings
from typing import Optional, Tuple, List, Dict, Union
from PIL import Image

import torch
import torch.nn.functional as F

# ── Optional imports ──────────────────────────────────────────────────────
try:
    from lime import lime_image
    from lime.wrappers.scikit_image import SegmentationAlgorithm
    HAS_LIME = True
except ImportError:
    HAS_LIME = False
    warnings.warn(
        "LIME not installed. Install with: pip install lime\n"
        "LIMEExplainer will not be available."
    )

try:
    from skimage.segmentation import mark_boundaries, slic, felzenszwalb, quickshift
    from skimage.color import label2rgb
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    warnings.warn(
        "scikit-image not installed. Install with: pip install scikit-image\n"
        "Some visualization functions will not be available."
    )


CLASS_NAMES = ["Normal", "Benign", "Malignant"]
CLASS_COLORS = {
    "Normal":    (40,  167,  69),
    "Benign":    (255, 193,   7),
    "Malignant": (220,  53,  69),
}


# ═══════════════════════════════════════════════════════════════════════════
#  LIMEExplainer
# ═══════════════════════════════════════════════════════════════════════════

class LIMEExplainer:
    """
    LIME-based explanation for mammogram classification models.

    Wraps lime.lime_image.LimeImageExplainer to:
      - Accept PIL images from the dataset pipeline
      - Apply the model's preprocessing transform internally
      - Support custom segmentation algorithms
      - Return multiple visualization formats

    Args:
        model           : PyTorch model (eval mode)
        transform       : preprocessing + augmentation transform
                          (same as val_transform used during inference)
        device          : torch device string ('cpu' or 'cuda')
        num_samples     : number of perturbation samples (higher = more accurate,
                          but slower). Recommended: 500–2000
        batch_size      : number of perturbed images to process at once
        segmentation_fn : segmentation algorithm to use
                          'quickshift' (default), 'slic', 'felzenszwalb'

    Example:
        explainer = LIMEExplainer(model, transform=val_transform, num_samples=1000)
        result = explainer.explain(img_np, class_idx=2)
        explainer.visualize(result, img_np)
    """

    def __init__(
        self,
        model:            "torch.nn.Module",
        transform:        callable,
        device:           str   = "cpu",
        num_samples:      int   = 1000,
        batch_size:       int   = 64,
        segmentation_fn:  str   = "quickshift",
        random_seed:      int   = 42,
    ):
        if not HAS_LIME:
            raise ImportError(
                "LIME is required for LIMEExplainer.\n"
                "Install it with: pip install lime"
            )
        if not HAS_SKIMAGE:
            raise ImportError(
                "scikit-image is required for LIMEExplainer.\n"
                "Install it with: pip install scikit-image"
            )

        self.model          = model.to(device).eval()
        self.transform      = transform
        self.device         = torch.device(device)
        self.num_samples    = num_samples
        self.batch_size     = batch_size
        self.random_seed    = random_seed

        # Build LIME image explainer
        self.lime_explainer = lime_image.LimeImageExplainer(
            random_state=random_seed
        )

        # Build segmentation function
        self.segmentation_fn = self._build_segmentation_fn(segmentation_fn)
        self.segmentation_name = segmentation_fn

    # ── Segmentation ──────────────────────────────────────────────────────

    def _build_segmentation_fn(self, name: str):
        """
        Build the segmentation function used to divide the image into
        superpixel segments.

        For mammograms, 'quickshift' typically works best because:
          - It respects fine tissue boundaries
          - Produces compact, roughly equal-sized segments
          - Faster than SLIC for grayscale-dominant images

        Args:
            name : 'quickshift', 'slic', or 'felzenszwalb'

        Returns:
            Callable segmentation function
        """
        if name == "quickshift":
            return SegmentationAlgorithm(
                "quickshift",
                kernel_size=4,
                max_dist=200,
                ratio=0.2,
                random_seed=self.random_seed,
            )
        elif name == "slic":
            return SegmentationAlgorithm(
                "slic",
                n_segments=150,
                compactness=10,
                sigma=1.0,
                random_seed=self.random_seed,
            )
        elif name == "felzenszwalb":
            return SegmentationAlgorithm(
                "felzenszwalb",
                scale=200,
                sigma=0.8,
                min_size=50,
            )
        else:
            raise ValueError(
                f"Unknown segmentation: '{name}'. "
                f"Choose from: quickshift, slic, felzenszwalb"
            )

    # ── Prediction function ───────────────────────────────────────────────

    def _predict_batch(self, images: np.ndarray) -> np.ndarray:
        """
        Model prediction function passed to LIME.

        LIME calls this with an array of perturbed images (numpy uint8 RGB).
        We apply the preprocessing transform and run model inference.

        Args:
            images : (N, H, W, 3) uint8 numpy array from LIME

        Returns:
            (N, num_classes) float32 probability array
        """
        all_probs = []

        # Process in batches to avoid OOM
        for start in range(0, len(images), self.batch_size):
            batch_np = images[start : start + self.batch_size]

            tensors = []
            for img_np in batch_np:
                try:
                    # Apply the same transform used at inference time
                    pil_img = Image.fromarray(img_np.astype(np.uint8))
                    tensor  = self.transform(pil_img)
                    tensors.append(tensor)
                except Exception as e:
                    warnings.warn(f"Transform failed on perturbed image: {e}")
                    # Fallback: zeros tensor
                    if tensors:
                        tensors.append(torch.zeros_like(tensors[0]))
                    else:
                        tensors.append(torch.zeros(3, 224, 224))

            if not tensors:
                continue

            batch_tensor = torch.stack(tensors).to(self.device)

            with torch.no_grad():
                logits = self.model(batch_tensor)
                probs  = F.softmax(logits, dim=1).cpu().numpy()

            all_probs.append(probs)

        if not all_probs:
            return np.zeros((len(images), len(CLASS_NAMES)), dtype=np.float32)

        return np.concatenate(all_probs, axis=0)

    # ── Main explain method ───────────────────────────────────────────────

    def explain(
        self,
        image_np:      np.ndarray,
        class_idx:     Optional[int] = None,
        top_features:  int           = 10,
        hide_rest:     bool          = False,
        positive_only: bool          = True,
        min_weight:    float         = 0.0,
    ) -> dict:
        """
        Generate LIME explanation for a single mammogram image.

        Args:
            image_np      : input image uint8 (H, W, 3)
            class_idx     : target class (None = auto-detect from model prediction)
            top_features  : number of top superpixels to highlight
            hide_rest     : if True, grey out non-highlighted segments
            positive_only : if True, show only supportive segments
                            if False, show both supportive and contradictory
            min_weight    : minimum segment weight to include

        Returns:
            dict with keys:
                explanation    : LIME ImageExplanation object
                pred_class     : predicted class name
                pred_idx       : predicted class index
                confidence     : prediction confidence
                probs          : (num_classes,) probability array
                segments       : segment mask (H, W) with segment IDs
                positive_img   : (H, W, 3) image with positive segments highlighted
                negative_img   : (H, W, 3) image with negative segments highlighted (if positive_only=False)
                weights        : dict of {segment_id: weight} for target class
                image_np       : original input image
                class_idx      : class used for explanation
                class_name     : class name
        """
        if image_np.dtype != np.uint8:
            image_np = (np.clip(image_np, 0, 255)).astype(np.uint8)

        # ── Get model prediction ──────────────────────────────────────────
        pil_img    = Image.fromarray(image_np)
        tensor     = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

        if class_idx is None:
            class_idx = int(probs.argmax())

        pred_idx    = int(probs.argmax())
        pred_class  = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else str(pred_idx)
        confidence  = float(probs[pred_idx])
        target_name = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else str(class_idx)

        # ── Run LIME ──────────────────────────────────────────────────────
        explanation = self.lime_explainer.explain_instance(
            image                = image_np,
            classifier_fn        = self._predict_batch,
            top_labels           = len(CLASS_NAMES),
            hide_color           = 0,           # black for hidden segments
            num_samples          = self.num_samples,
            segmentation_fn      = self.segmentation_fn,
            random_seed          = self.random_seed,
        )

        # ── Extract segment weights ───────────────────────────────────────
        # Get the local model weights for target class
        local_exp = explanation.local_exp.get(class_idx, [])
        weights   = {seg_id: weight for seg_id, weight in local_exp}

        # ── Get visualization images ──────────────────────────────────────
        # Positive segments (support the prediction)
        pos_img, pos_mask = explanation.get_image_and_mask(
            label         = class_idx,
            positive_only = True,
            num_features  = top_features,
            hide_rest     = hide_rest,
            min_weight    = min_weight,
        )

        # Negative segments (work against the prediction)
        neg_img, neg_mask = explanation.get_image_and_mask(
            label         = class_idx,
            positive_only = False,
            num_features  = top_features,
            hide_rest     = hide_rest,
            min_weight    = min_weight,
        )

        # Mark boundaries on visualization images
        pos_vis = (mark_boundaries(pos_img / 255.0, pos_mask) * 255).astype(np.uint8)
        neg_vis = (mark_boundaries(neg_img / 255.0, neg_mask) * 255).astype(np.uint8)

        return {
            "explanation":   explanation,
            "pred_class":    pred_class,
            "pred_idx":      pred_idx,
            "confidence":    confidence,
            "probs":         probs,
            "segments":      explanation.segments,
            "positive_img":  pos_vis,
            "negative_img":  neg_vis,
            "positive_mask": pos_mask,
            "negative_mask": neg_mask,
            "weights":       weights,
            "image_np":      image_np,
            "class_idx":     class_idx,
            "class_name":    target_name,
            "num_segments":  len(np.unique(explanation.segments)),
            "top_features":  top_features,
        }

    # ── Segment weight analysis ───────────────────────────────────────────

    def get_top_segments(
        self,
        result:     dict,
        n:          int  = 10,
        positive:   bool = True,
    ) -> List[Tuple[int, float]]:
        """
        Get the top-n most influential segments.

        Args:
            result   : dict returned by explain()
            n        : number of segments to return
            positive : if True, return highest positive weights
                       if False, return most negative weights

        Returns:
            List of (segment_id, weight) tuples, sorted by |weight|
        """
        weights = result["weights"]
        if positive:
            sorted_segs = sorted(
                [(sid, w) for sid, w in weights.items() if w > 0],
                key=lambda x: x[1],
                reverse=True,
            )
        else:
            sorted_segs = sorted(
                [(sid, w) for sid, w in weights.items() if w < 0],
                key=lambda x: x[1],
                reverse=False,
            )
        return sorted_segs[:n]

    def get_segment_importance_map(
        self,
        result:      dict,
        image_shape: Tuple[int, int],
        normalize:   bool = True,
    ) -> np.ndarray:
        """
        Build a continuous importance map from LIME segment weights.
        Each pixel gets the weight of its segment.

        Args:
            result       : dict from explain()
            image_shape  : (H, W) of original image
            normalize    : normalize to [-1, 1] range

        Returns:
            (H, W) float32 importance map
        """
        segments  = result["segments"]
        weights   = result["weights"]
        imp_map   = np.zeros(image_shape, dtype=np.float32)

        for seg_id, weight in weights.items():
            mask = segments == seg_id
            imp_map[mask] = weight

        if normalize and (imp_map.max() - imp_map.min()) > 1e-8:
            # Normalize to [-1, 1]
            abs_max   = max(abs(imp_map.max()), abs(imp_map.min()))
            imp_map   = imp_map / (abs_max + 1e-8)

        return imp_map

    # ── Visualization ─────────────────────────────────────────────────────

    def visualize(
        self,
        result:    dict,
        save_path: Optional[str] = None,
        show:      bool          = True,
        figsize:   Tuple[int,int] = (14, 5),
    ):
        """
        Create a publication-quality visualization of the LIME explanation.

        Shows:
            [Original | Positive Segments | Negative Segments | Importance Map]

        Args:
            result    : dict from explain()
            save_path : path to save figure (None = don't save)
            show      : call plt.show() after rendering
            figsize   : figure size in inches
        """
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=figsize, facecolor="#1a1a2e")
        gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.08)

        panels = [
            (result["image_np"],     "Original"),
            (result["positive_img"], "Positive (Supports Prediction)"),
            (result["negative_img"], "Positive + Negative"),
        ]

        for i, (img, title) in enumerate(panels):
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(img)
            ax.set_title(title, fontsize=9, color="white", pad=4)
            ax.axis("off")

        # Importance map
        H, W = result["image_np"].shape[:2]
        imp_map = self.get_segment_importance_map(result, (H, W), normalize=True)

        ax4 = fig.add_subplot(gs[0, 3])
        im  = ax4.imshow(imp_map, cmap="RdYlGn", vmin=-1, vmax=1)
        ax4.set_title("Importance Map", fontsize=9, color="white", pad=4)
        ax4.axis("off")
        plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

        # Title with prediction info
        pred_class = result["pred_class"]
        confidence = result["confidence"]
        target     = result["class_name"]
        color_map  = {"Normal": "#28a745", "Benign": "#ffc107", "Malignant": "#dc3545"}
        title_color = color_map.get(pred_class, "white")

        fig.suptitle(
            f"LIME Explanation  |  "
            f"Prediction: {pred_class} ({confidence*100:.1f}%)  |  "
            f"Explaining: {target}  |  "
            f"Segments: {result['num_segments']}  |  "
            f"Samples: {self.num_samples}",
            fontsize=10,
            color=title_color,
            fontweight="bold",
            y=1.02,
        )

        if save_path:
            os.makedirs(
                os.path.dirname(save_path) if os.path.dirname(save_path) else ".",
                exist_ok=True,
            )
            plt.savefig(
                save_path,
                dpi=150,
                bbox_inches="tight",
                facecolor="#1a1a2e",
            )

        if show:
            plt.show()

        plt.close()

    def compare_classes(
        self,
        image_np:     np.ndarray,
        num_features: int = 8,
        save_path:    Optional[str] = None,
    ):
        """
        Generate and compare LIME explanations for all classes side-by-side.

        Shows which regions support each class prediction.

        Args:
            image_np     : input image uint8
            num_features : top segments to highlight per class
            save_path    : optional save path
        """
        import matplotlib.pyplot as plt

        results = {}
        for cls_idx in range(len(CLASS_NAMES)):
            results[cls_idx] = self.explain(
                image_np,
                class_idx    = cls_idx,
                top_features = num_features,
                positive_only = True,
                hide_rest    = False,
            )

        fig, axes = plt.subplots(
            2, len(CLASS_NAMES) + 1,
            figsize=(4 * (len(CLASS_NAMES) + 1), 8),
            facecolor="#1a1a2e",
        )

        # Column 0: original
        axes[0, 0].imshow(image_np)
        axes[0, 0].set_title("Original", color="white", fontsize=10)
        axes[0, 0].axis("off")
        axes[1, 0].axis("off")

        color_map = {"Normal": "#28a745", "Benign": "#ffc107", "Malignant": "#dc3545"}

        for i, (cls_idx, result) in enumerate(results.items()):
            cls_name = CLASS_NAMES[cls_idx]
            prob     = result["probs"][cls_idx]
            c        = color_map.get(cls_name, "white")

            # Row 0: positive segments
            axes[0, i+1].imshow(result["positive_img"])
            axes[0, i+1].set_title(
                f"{cls_name}: {prob*100:.1f}%",
                color=c, fontsize=10, fontweight="bold",
            )
            axes[0, i+1].axis("off")

            # Row 1: importance map
            H, W = image_np.shape[:2]
            imp = self.get_segment_importance_map(result, (H, W))
            im  = axes[1, i+1].imshow(imp, cmap="RdYlGn", vmin=-1, vmax=1)
            axes[1, i+1].set_title("Importance", color="white", fontsize=9)
            axes[1, i+1].axis("off")
            plt.colorbar(im, ax=axes[1, i+1], fraction=0.046)

        plt.suptitle(
            "LIME: Per-Class Region Importance",
            color="white", fontsize=13, fontweight="bold",
        )
        plt.tight_layout()

        if save_path:
            os.makedirs(
                os.path.dirname(save_path) if os.path.dirname(save_path) else ".",
                exist_ok=True,
            )
            plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")

        plt.show()
        plt.close()
        return results