"""
scripts/predict.py
─────────────────────────────────────────────────────────────────────────────
Inference script for single image or batch folder prediction.

Usage:
    # Single image with Grad-CAM visualization
    python scripts/predict.py --image data/raw/mdb001.pgm

    # Batch folder — save CSV results
    python scripts/predict.py --folder ./test_images --output results.csv

    # Use specific checkpoint and backbone
    python scripts/predict.py --image img.pgm --checkpoint checkpoints/best_model.pth --backbone resnet50

    # Generate Grad-CAM++ for all images in folder
    python scripts/predict.py --folder ./test_images --save_cams --cam_method gradcam++
─────────────────────────────────────────────────────────────────────────────
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.helpers     import load_config
from src.utils.logger      import get_logger
from src.data.augmentations import get_transforms
from src.data.preprocessing import preprocess_mammogram, overlay_gradcam, tensor_to_numpy
from src.models            import build_model, EnsembleModel
from src.explainability.gradcam import GradCAMPlusPlus, GradCAM, overlay_cam, side_by_side_gradcam

logger = get_logger("Predict")

CLASS_NAMES   = ["Normal", "Benign", "Malignant"]
CLASS_ICONS   = {0: "✅", 1: "⚠️", 2: "🚨"}
CLASS_COLORS  = {
    "Normal":    "#28a745",
    "Benign":    "#ffc107",
    "Malignant": "#dc3545",
}
IMG_EXTS = {".pgm", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


# ═══════════════════════════════════════════════════════════════════════════
#  Model loading
# ═══════════════════════════════════════════════════════════════════════════

def load_model(
    checkpoint: str,
    backbone:   str,
    device:     torch.device,
) -> torch.nn.Module:
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint : path to .pth checkpoint file
        backbone   : model architecture name
        device     : torch device

    Returns:
        Model in eval mode, moved to device
    """
    # Build model architecture
    if backbone == "ensemble":
        model = EnsembleModel(
            model_names = ["efficientnet_b0", "resnet50", "densenet121"],
            num_classes = 3,
            pretrained  = False,
        )
    else:
        model = build_model(
            backbone,
            num_classes = 3,
            pretrained  = False,
            dropout     = 0.0,   # no dropout at inference
        )

    # Load weights
    if os.path.exists(checkpoint):
        ckpt  = torch.load(checkpoint, map_location=device)
        state = ckpt.get("model", ckpt)
        try:
            model.load_state_dict(state)
            logger.info(
                f"Loaded checkpoint: {checkpoint} "
                f"(epoch={ckpt.get('epoch','?')}, "
                f"metric={ckpt.get('metric',0):.4f})"
            )
        except RuntimeError as e:
            logger.warning(f"Checkpoint load failed: {e}")
            logger.warning("Using random weights — results will not be meaningful")
    else:
        logger.warning(
            f"Checkpoint not found: {checkpoint}\n"
            f"Using untrained random weights."
        )

    return model.to(device).eval()


# ═══════════════════════════════════════════════════════════════════════════
#  Single image prediction
# ═══════════════════════════════════════════════════════════════════════════

def predict_single(
    model:      torch.nn.Module,
    image_path: str,
    transform,
    device:     torch.device,
    cam_method: str  = "gradcam++",
    apply_clahe: bool = True,
    extract_roi: bool = True,
) -> dict:
    """
    Run inference on a single mammogram image.

    Args:
        model       : loaded PyTorch model in eval mode
        image_path  : path to input image (.pgm / .png / .jpg)
        transform   : preprocessing transform (val transform)
        device      : torch device
        cam_method  : 'gradcam' or 'gradcam++'
        apply_clahe : apply CLAHE preprocessing
        extract_roi : extract breast ROI

    Returns:
        dict with:
            pred_class    : predicted class name string
            pred_idx      : predicted class index
            confidence    : confidence in [0, 1]
            probs         : (3,) probability array
            cam           : (224, 224) Grad-CAM float32 in [0,1]
            overlay       : (224, 224, 3) overlay image uint8
            processed_np  : preprocessed image numpy array
            original_np   : original loaded image numpy array
            inference_ms  : inference time in milliseconds
    """
    # ── Load image ────────────────────────────────────────────────────────
    try:
        pil_img = Image.open(image_path)
        # Handle 16-bit PGM (common in MIAS dataset)
        if pil_img.mode in ("I;16", "I"):
            arr = np.array(pil_img, dtype=np.float32)
            arr = (arr / arr.max() * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
        original_np = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception as e:
        raise IOError(f"Could not load image: {image_path}\nError: {e}")

    # ── Preprocess ────────────────────────────────────────────────────────
    processed_np = preprocess_mammogram(
        original_np,
        target_size      = (512, 512),
        apply_clahe_flag = apply_clahe,
        extract_roi      = extract_roi,
    )

    # ── Build tensor ──────────────────────────────────────────────────────
    tensor = transform(Image.fromarray(processed_np)).unsqueeze(0).to(device)

    # ── Inference ─────────────────────────────────────────────────────────
    t0 = time.time()
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    inference_ms = (time.time() - t0) * 1000

    pred_idx   = int(probs.argmax())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    # ── Grad-CAM ──────────────────────────────────────────────────────────
    try:
        ExplainerClass = GradCAMPlusPlus if "plusplus" in cam_method.replace("+","plusplus") or "++" in cam_method else GradCAM
        explainer = ExplainerClass(model)
        cam, _ = explainer.generate(
            tensor.clone(),
            class_idx   = pred_idx,
            output_size = (224, 224),
        )
        explainer.remove_hooks()

        # Create overlay on processed image
        proc_resized = cv2.resize(processed_np, (224, 224))
        cam_overlay  = overlay_cam(proc_resized, cam, alpha=0.45)

    except Exception as e:
        logger.warning(f"Grad-CAM failed: {e}")
        cam         = np.zeros((224, 224), dtype=np.float32)
        cam_overlay = cv2.resize(processed_np, (224, 224))

    return {
        "pred_class":   pred_class,
        "pred_idx":     pred_idx,
        "confidence":   confidence,
        "probs":        probs,
        "cam":          cam,
        "overlay":      cam_overlay,
        "processed_np": processed_np,
        "original_np":  original_np,
        "inference_ms": inference_ms,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════════════════

def save_prediction_figure(
    result:     dict,
    image_path: str,
    save_path:  str,
    cam_method: str = "Grad-CAM++",
):
    """
    Save a detailed prediction visualization figure.

    Layout:
        Row 1: [Original | CLAHE Enhanced | Heatmap | Overlay]
        Row 2: [Probability bar chart | Clinical guidance | Metadata]

    Args:
        result     : dict from predict_single()
        image_path : original image path (for display)
        save_path  : where to save the figure
        cam_method : name of CAM method for display
    """
    pred_class = result["pred_class"]
    confidence = result["confidence"]
    probs      = result["probs"]
    cam        = result["cam"]
    overlay    = result["overlay"]
    proc_np    = result["processed_np"]

    color_hex = CLASS_COLORS.get(pred_class, "#ffffff")
    icon      = CLASS_ICONS.get(result["pred_idx"], "")

    fig = plt.figure(figsize=(16, 9), facecolor="#111827")
    plt.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.08,
                        hspace=0.35, wspace=0.12)

    # ── Title ─────────────────────────────────────────────────────────────
    fig.suptitle(
        f"{icon}  {pred_class.upper()}  —  Confidence: {confidence*100:.1f}%  "
        f"|  {cam_method}  |  {Path(image_path).name}",
        fontsize=14,
        fontweight="bold",
        color=color_hex,
        y=0.95,
    )

    # ── Row 1: Images ─────────────────────────────────────────────────────
    proc_224 = cv2.resize(proc_np, (224, 224))
    cam_u8   = np.uint8(255 * np.clip(cam, 0, 1))
    cam_224  = cv2.resize(cam_u8, (224, 224))
    heatmap  = cv2.cvtColor(cv2.applyColorMap(cam_224, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

    img_panels = [
        (proc_224, "CLAHE Enhanced"),
        (heatmap,  f"{cam_method} Heatmap"),
        (overlay,  "Overlay"),
    ]

    for i, (img, title) in enumerate(img_panels):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title, fontsize=9, color="white", pad=4)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

    # ── Probability bar chart ─────────────────────────────────────────────
    ax_bar = fig.add_subplot(2, 4, 4)
    bars   = ax_bar.barh(
        CLASS_NAMES,
        probs * 100,
        color  = ["#28a745", "#ffc107", "#dc3545"],
        height = 0.5,
        edgecolor = "none",
    )
    ax_bar.set_xlim(0, 115)
    ax_bar.set_xlabel("Confidence (%)", fontsize=8, color="white")
    ax_bar.set_title("Probabilities", fontsize=9, color="white", pad=4)

    for bar, p in zip(bars, probs):
        ax_bar.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{p*100:.1f}%",
            va="center", fontsize=8, color="white",
        )

    ax_bar.set_facecolor("#1f2937")
    ax_bar.tick_params(colors="white", labelsize=8)
    ax_bar.spines[["top", "right", "bottom", "left"]].set_visible(False)

    # ── Heatmap colorbar scale ─────────────────────────────────────────────
    ax_cb = fig.add_subplot(2, 4, 5)
    ax_cb.imshow(
        np.linspace(0, 1, 256).reshape(16, 16),
        cmap="jet", aspect="auto",
        vmin=0, vmax=1,
    )
    ax_cb.set_title("CAM Scale", fontsize=9, color="white", pad=4)
    ax_cb.set_xticks([0, 8, 15])
    ax_cb.set_xticklabels(["Low", "Mid", "High"], fontsize=7, color="white")
    ax_cb.set_yticks([])
    ax_cb.tick_params(colors="white")

    # ── Clinical guidance text ─────────────────────────────────────────────
    guidance = {
        "Normal":    "No suspicious findings detected.\nRoutine annual screening recommended.",
        "Benign":    "Non-cancerous abnormality detected.\nShort-interval follow-up (6 months) advised.\nUltrasound correlation recommended.",
        "Malignant": "URGENT: Suspicious malignant features.\nImmediate radiologist review required.\nBiopsy workup strongly recommended.",
    }

    birads = {
        "Normal":    "BI-RADS 1 — Negative",
        "Benign":    "BI-RADS 3 — Probably Benign",
        "Malignant": "BI-RADS 4/5 — Suspicious/Highly Suggestive",
    }

    ax_txt = fig.add_subplot(2, 4, (6, 7))
    ax_txt.axis("off")
    ax_txt.set_facecolor("#1f2937")
    ax_txt.text(
        0.05, 0.90,
        "Clinical Guidance",
        transform   = ax_txt.transAxes,
        fontsize    = 10,
        fontweight  = "bold",
        color       = color_hex,
        va          = "top",
    )
    ax_txt.text(
        0.05, 0.68,
        birads.get(pred_class, ""),
        transform   = ax_txt.transAxes,
        fontsize    = 9,
        color       = color_hex,
        va          = "top",
        style       = "italic",
    )
    ax_txt.text(
        0.05, 0.50,
        guidance.get(pred_class, ""),
        transform   = ax_txt.transAxes,
        fontsize    = 8.5,
        color       = "white",
        va          = "top",
        linespacing = 1.6,
    )

    # ── Metadata ───────────────────────────────────────────────────────────
    ax_meta = fig.add_subplot(2, 4, 8)
    ax_meta.axis("off")
    meta_lines = [
        f"File    : {Path(image_path).name}",
        f"Size    : {result['original_np'].shape[1]}×{result['original_np'].shape[0]} px",
        f"Latency : {result['inference_ms']:.1f} ms",
        f"Method  : {cam_method}",
        f"Device  : {'GPU' if torch.cuda.is_available() else 'CPU'}",
    ]
    ax_meta.text(
        0.05, 0.90,
        "Metadata",
        transform   = ax_meta.transAxes,
        fontsize    = 10,
        fontweight  = "bold",
        color       = "white",
        va          = "top",
    )
    ax_meta.text(
        0.05, 0.70,
        "\n".join(meta_lines),
        transform   = ax_meta.transAxes,
        fontsize    = 8,
        color       = "#aaaaaa",
        va          = "top",
        fontfamily  = "monospace",
        linespacing = 1.7,
    )

    fig.patch.set_facecolor("#111827")
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#111827")
    plt.close()
    logger.info(f"  Visualization saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  Batch prediction
# ═══════════════════════════════════════════════════════════════════════════

def predict_folder(
    model:      torch.nn.Module,
    folder:     str,
    transform,
    device:     torch.device,
    output_csv: str,
    save_cams:  bool  = False,
    cam_dir:    str   = "reports/cams",
    cam_method: str   = "gradcam++",
    apply_clahe: bool = True,
    extract_roi: bool = True,
):
    """
    Run inference on all images in a folder and save results to CSV.

    Args:
        model       : loaded model in eval mode
        folder      : input folder path
        transform   : val transform
        device      : torch device
        output_csv  : path to save results CSV
        save_cams   : if True, save Grad-CAM images for each prediction
        cam_dir     : directory to save Grad-CAM images
        cam_method  : 'gradcam' or 'gradcam++'
        apply_clahe : preprocessing flag
        extract_roi : preprocessing flag
    """
    # Collect image paths
    image_paths = sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if Path(f).suffix.lower() in IMG_EXTS
    ])

    if not image_paths:
        logger.error(f"No images found in {folder}")
        return

    logger.info(f"Found {len(image_paths)} images in {folder}")

    if save_cams:
        os.makedirs(cam_dir, exist_ok=True)

    # ── Run inference ─────────────────────────────────────────────────────
    rows         = []
    class_counts = {cls: 0 for cls in CLASS_NAMES}
    total_time   = 0.0

    for i, img_path in enumerate(image_paths):
        try:
            result = predict_single(
                model        = model,
                image_path   = img_path,
                transform    = transform,
                device       = device,
                cam_method   = cam_method,
                apply_clahe  = apply_clahe,
                extract_roi  = extract_roi,
            )

            pred_class  = result["pred_class"]
            confidence  = result["confidence"]
            probs       = result["probs"]
            total_time += result["inference_ms"]

            class_counts[pred_class] += 1

            row = {
                "filename":       Path(img_path).name,
                "prediction":     pred_class,
                "confidence_%":   f"{confidence*100:.2f}",
                "P_Normal_%":     f"{probs[0]*100:.2f}",
                "P_Benign_%":     f"{probs[1]*100:.2f}",
                "P_Malignant_%":  f"{probs[2]*100:.2f}",
                "high_risk":      "YES" if pred_class == "Malignant" else "NO",
                "inference_ms":   f"{result['inference_ms']:.1f}",
            }
            rows.append(row)

            # Save CAM if requested
            if save_cams:
                stem     = Path(img_path).stem
                cam_path = os.path.join(cam_dir, f"{stem}_gradcam.png")
                save_prediction_figure(
                    result     = result,
                    image_path = img_path,
                    save_path  = cam_path,
                    cam_method = cam_method.upper(),
                )

            # Progress
            if (i + 1) % 10 == 0 or (i + 1) == len(image_paths):
                avg_ms = total_time / (i + 1)
                logger.info(
                    f"  [{i+1:3d}/{len(image_paths)}] "
                    f"Latest: {Path(img_path).name} → "
                    f"{pred_class} ({confidence*100:.1f}%)  "
                    f"avg={avg_ms:.1f}ms/img"
                )

        except Exception as e:
            logger.warning(f"  Failed: {Path(img_path).name} — {e}")
            rows.append({
                "filename":       Path(img_path).name,
                "prediction":     "ERROR",
                "confidence_%":   "0",
                "P_Normal_%":     "0",
                "P_Benign_%":     "0",
                "P_Malignant_%":  "0",
                "high_risk":      "UNKNOWN",
                "inference_ms":   "0",
            })

    # ── Save CSV ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)
    fieldnames = ["filename", "prediction", "confidence_%",
                  "P_Normal_%", "P_Benign_%", "P_Malignant_%",
                  "high_risk", "inference_ms"]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # ── Summary ───────────────────────────────────────────────────────────
    total_imgs = len(rows)
    avg_ms     = total_time / max(total_imgs, 1)

    logger.info(f"\n{'─'*55}")
    logger.info(f"  Batch Prediction Summary")
    logger.info(f"{'─'*55}")
    logger.info(f"  Total images    : {total_imgs}")
    for cls in CLASS_NAMES:
        n   = class_counts[cls]
        pct = 100 * n / total_imgs if total_imgs > 0 else 0
        logger.info(f"  {cls:<12}   : {n:3d}  ({pct:.1f}%)")
    logger.info(f"  Avg latency     : {avg_ms:.1f} ms/image")
    logger.info(f"  Results saved   → {output_csv}")
    if save_cams:
        logger.info(f"  CAM images saved→ {cam_dir}/")
    logger.info(f"{'─'*55}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main(args):
    # ── Config ────────────────────────────────────────────────────────────
    cfg = load_config(args.config)

    backbone   = args.backbone or cfg.get("backbone", "efficientnet_b0")
    checkpoint = args.checkpoint or cfg.get("checkpoint", "checkpoints/best_model.pth")
    image_size = int(cfg.get("image_size", 224))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    logger.info(f"Loading model: {backbone}")
    model = load_model(checkpoint, backbone, device)

    # ── Build transform ───────────────────────────────────────────────────
    transform = get_transforms("val", image_size=image_size)

    # ── Single image mode ─────────────────────────────────────────────────
    if args.image:
        logger.info(f"\nPredicting: {args.image}")

        result = predict_single(
            model        = model,
            image_path   = args.image,
            transform    = transform,
            device       = device,
            cam_method   = args.cam_method,
            apply_clahe  = not args.no_clahe,
            extract_roi  = not args.no_roi,
        )

        # Console output
        icon  = CLASS_ICONS.get(result["pred_idx"], "")
        probs = result["probs"]
        print(f"\n{'═'*50}")
        print(f"  {icon}  PREDICTION: {result['pred_class'].upper()}")
        print(f"  Confidence: {result['confidence']*100:.1f}%")
        print(f"{'─'*50}")
        for i, cls in enumerate(CLASS_NAMES):
            bar = "█" * int(probs[i] * 30) + "░" * (30 - int(probs[i] * 30))
            print(f"  {cls:<12}: {probs[i]*100:5.1f}%  {bar}")
        print(f"{'─'*50}")
        print(f"  Inference time: {result['inference_ms']:.1f} ms")
        print(f"{'═'*50}\n")

        # Save visualization
        stem      = Path(args.image).stem
        save_path = args.output or f"reports/{stem}_prediction.png"
        save_prediction_figure(
            result     = result,
            image_path = args.image,
            save_path  = save_path,
            cam_method = args.cam_method.upper(),
        )

    # ── Batch folder mode ─────────────────────────────────────────────────
    elif args.folder:
        logger.info(f"\nBatch prediction: {args.folder}")

        output_csv = args.output or "reports/batch_predictions.csv"
        predict_folder(
            model        = model,
            folder       = args.folder,
            transform    = transform,
            device       = device,
            output_csv   = output_csv,
            save_cams    = args.save_cams,
            cam_dir      = args.cam_dir,
            cam_method   = args.cam_method,
            apply_clahe  = not args.no_clahe,
            extract_roi  = not args.no_roi,
        )

    else:
        print("Error: provide --image or --folder")
        print("Examples:")
        print("  python scripts/predict.py --image data/raw/mdb001.pgm")
        print("  python scripts/predict.py --folder ./test_images --output results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Breast cancer detection inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config",     type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--backbone",   type=str, default=None,
                        choices=["efficientnet_b0", "resnet50", "densenet121", "ensemble"])
    parser.add_argument("--image",      type=str, default=None,
                        help="Path to single image")
    parser.add_argument("--folder",     type=str, default=None,
                        help="Path to folder of images for batch prediction")
    parser.add_argument("--output",     type=str, default=None,
                        help="Output path: .png for single image, .csv for batch")
    parser.add_argument("--cam_method", type=str, default="gradcam++",
                        choices=["gradcam", "gradcam++"],
                        help="CAM visualization method")
    parser.add_argument("--save_cams",  action="store_true",
                        help="Save Grad-CAM images for each batch prediction")
    parser.add_argument("--cam_dir",    type=str, default="reports/cams",
                        help="Directory for saved CAM images")
    parser.add_argument("--no_clahe",   action="store_true",
                        help="Disable CLAHE preprocessing")
    parser.add_argument("--no_roi",     action="store_true",
                        help="Disable ROI extraction")
    args = parser.parse_args()
    main(args)