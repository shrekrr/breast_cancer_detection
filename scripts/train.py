"""
scripts/train.py
─────────────────────────────────────────────────────────────────────────────
Main training script for breast cancer detection.

Usage:
    # Train EfficientNet-B0 (default)
    python scripts/train.py

    # Train ResNet-50
    python scripts/train.py --backbone resnet50

    # Train 3-model Ensemble
    python scripts/train.py --backbone ensemble

    # Custom settings
    python scripts/train.py --backbone efficientnet_b0 --epochs 100 --batch_size 32 --lr 5e-5

    # Resume from checkpoint
    python scripts/train.py --resume checkpoints/checkpoint_epoch010_metric0.8800.pth

    # Test mode (1 epoch, tiny batch)
    python scripts/train.py --test_mode
─────────────────────────────────────────────────────────────────────────────
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.helpers import load_config, set_seed, plot_training_history
from src.utils.helpers import plot_confusion_matrix, plot_roc_curves
from src.utils.logger  import get_logger
from src.data.dataset  import build_dataloaders
from src.models        import build_model, EnsembleModel
from src.training.trainer import Trainer
from src.training.metrics import (
    compute_metrics,
    format_metrics,
    get_classification_report,
    get_confusion_matrix,
    set_class_names,
)

logger     = get_logger("Train")

# ═══════════════════════════════════════════════════════════════════════════
#  Build model
# ═══════════════════════════════════════════════════════════════════════════

def build_model_from_cfg(cfg: dict, device: torch.device) -> torch.nn.Module:
    """
    Build the model specified in cfg['backbone'].

    Supports:
        efficientnet_b0  → EfficientNetCBAM
        resnet50         → ResNet50Model
        densenet121      → DenseNet121Model
        ensemble         → EnsembleModel (all three)

    Args:
        cfg    : config dict from load_config()
        device : torch device

    Returns:
        model moved to device
    """
    backbone   = cfg.get("backbone", "efficientnet_b0")
    num_classes = int(cfg.get("num_classes", 3))
    pretrained  = bool(cfg.get("pretrained",  True))
    dropout     = float(cfg.get("dropout",    0.3))
    hidden_dim  = int(cfg.get("hidden_dim",   256))
    use_attn    = bool(cfg.get("use_attention", True))

    if backbone == "ensemble":
        model_names = cfg.get("models", ["efficientnet_b0", "resnet50", "densenet121"])
        weights     = cfg.get("weights", [0.4, 0.3, 0.3])
        model = EnsembleModel(
            model_names = model_names,
            weights     = weights,
            num_classes = num_classes,
            pretrained  = pretrained,
            dropout     = dropout,
            hidden_dim  = hidden_dim,
        )
        logger.info(f"Built Ensemble: {model_names} weights={weights}")
    else:
        # For EfficientNet, pass use_attention if supported
        kwargs = dict(
            num_classes = num_classes,
            pretrained  = pretrained,
            dropout     = dropout,
            hidden_dim  = hidden_dim,
        )
        if backbone == "efficientnet_b0":
            kwargs["use_attention"] = use_attn

        model = build_model(backbone, **kwargs)
        logger.info(f"Built {backbone}")

    # Parameter count
    total     = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(f"  Parameters: {total:.2f}M total | {trainable:.2f}M trainable")

    return model.to(device)


# ═══════════════════════════════════════════════════════════════════════════
#  Test set evaluation
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_test_set(
    model:       torch.nn.Module,
    test_loader,
    device:      torch.device,
    save_dir:    str,
    cfg:         dict,
    class_names: list,
):
    """
    Full test set evaluation after training.

    Generates:
        - Classification report (logged)
        - Confusion matrix plot
        - ROC curves plot
        - Metrics JSON

    Args:
        model       : trained model (best checkpoint will be loaded)
        test_loader : DataLoader for test set
        device      : torch device
        save_dir    : directory for plots
        cfg         : training config
    """
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1)
            preds  = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    # ── Compute and log metrics ───────────────────────────────────────────
    metrics = compute_metrics(y_true, y_pred, y_prob, prefix="test_")
    logger.info("\n" + format_metrics(metrics, title="Test Set Results"))
    logger.info("\n" + get_classification_report(y_true, y_pred))

    # ── Save metrics JSON ─────────────────────────────────────────────────
    json_path = os.path.join(save_dir, "test_metrics.json")
    with open(json_path, "w") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    logger.info(f"Test metrics saved → {json_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────
    cm = get_confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)
    logger.info(f"Confusion matrix → {cm_path}")

    # ── ROC curves ────────────────────────────────────────────────────────
    roc_path = os.path.join(save_dir, "roc_curves.png")
    plot_roc_curves(y_true, y_prob, class_names, roc_path)
    logger.info(f"ROC curves → {roc_path}")

    # ── Quick summary ─────────────────────────────────────────────────────
    acc = metrics.get("test_accuracy",  0) * 100
    auc = metrics.get("test_auc_ovr",   0)
    f1  = metrics.get("test_f1_macro",  0)
    sen = metrics.get("test_sensitivity_malignant", 0) * 100

    logger.info(f"\n  ─── Final Test Results ───")
    logger.info(f"  Accuracy          : {acc:.2f}%")
    logger.info(f"  AUC (macro OvR)   : {auc:.4f}")
    logger.info(f"  F1 (macro)        : {f1:.4f}")
    logger.info(f"  Sensitivity (Mal) : {sen:.2f}%")

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main(args):
    # ── Load config ───────────────────────────────────────────────────────
    cfg = load_config(args.config)

    # CLI overrides
    if args.backbone:    cfg["backbone"]        = args.backbone
    if args.epochs:      cfg["epochs"]          = args.epochs
    if args.batch_size:  cfg["batch_size"]      = args.batch_size
    if args.lr:          cfg["learning_rate"]   = args.lr
    if args.loss:        cfg["loss"]            = args.loss

    if args.test_mode:
        cfg["epochs"]     = 2
        cfg["batch_size"] = 4
        cfg["num_workers"]= 0
        cfg["save_top_k"] = 1
        logger.info("TEST MODE: 2 epochs, batch_size=4")

    # ── Reproducibility ───────────────────────────────────────────────────
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    
    logger.info(f"Random seed: {seed}")

    binary_mode = cfg.get("binary_mode", False)
    if binary_mode:
        class_names = ["Normal", "Abnormal"]
    else:
        class_names = ["Normal", "Benign", "Malignant"]
    set_class_names(class_names)

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    logger.info("\nBuilding dataloaders...")
    train_loader, val_loader, test_loader = build_dataloaders(
        root_dir    = cfg.get("root_dir",    "./data"),
        batch_size  = cfg.get("batch_size",  16),
        num_workers = cfg.get("num_workers", 4) if not args.test_mode else 0,
        image_size  = cfg.get("image_size",  224),
        apply_clahe = cfg.get("apply_clahe", True),
        extract_roi = cfg.get("extract_roi", True),
        binary_mode = cfg.get("binary_mode", False),
        val_ratio   = cfg.get("val_split",   0.10),
        test_ratio  = cfg.get("test_split",  0.10),
        seed        = seed,
        cfg         = cfg,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    logger.info("\nBuilding model...")
    model = build_model_from_cfg(cfg, device)

    # ── Resume from checkpoint ────────────────────────────────────────────
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        logger.info(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0)
        cfg["epochs"] = cfg["epochs"] - start_epoch
        logger.info(f"Resuming from epoch {start_epoch}")

    # ── Training ──────────────────────────────────────────────────────────
    logger.info(f"\nStarting training...")
    trainer = Trainer(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        cfg          = cfg,
        save_dir     = args.save_dir,
    )

    t_start  = time.time()
    history  = trainer.fit()
    t_elapsed = time.time() - t_start
    logger.info(f"Training complete in {t_elapsed/60:.1f} minutes")

    # ── Plot training history ─────────────────────────────────────────────
    os.makedirs("reports", exist_ok=True)
    plot_training_history(history, "reports/training_history.png")
    logger.info("Training history plot saved → reports/training_history.png")

    # ── Load best model for test evaluation ──────────────────────────────
    best_ckpt = os.path.join(args.save_dir, "best_model.pth")
    if os.path.exists(best_ckpt):
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        best_epoch  = ckpt.get("epoch",  "?")
        best_metric = ckpt.get("metric", 0)
        logger.info(
            f"\nLoaded best checkpoint: epoch={best_epoch}, "
            f"val_auc={best_metric:.4f}"
        )
    else:
        logger.warning("No best checkpoint found — using final model weights")

    # ── Test evaluation ───────────────────────────────────────────────────
    logger.info("\nEvaluating on test set...")
    evaluate_test_set(
        model       = model,
        test_loader = test_loader,
        device      = device,
        save_dir    = "reports",
        cfg         = cfg,
        class_names = class_names,
    )

    logger.info(f"\n{'═'*60}")
    logger.info(f"  All outputs saved:")
    logger.info(f"    Checkpoints      → {os.path.abspath(args.save_dir)}/")
    logger.info(f"    Reports & plots  → {os.path.abspath('reports')}/")
    logger.info(f"    TensorBoard logs → {os.path.abspath(cfg.get('log_dir','./logs'))}/")
    logger.info(f"\n  View TensorBoard:")
    logger.info(f"    tensorboard --logdir {cfg.get('log_dir','./logs')}/tensorboard")
    logger.info(f"{'═'*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train breast cancer detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config",     type=str,   default="configs/config.yaml",
                        help="Path to config YAML file")
    parser.add_argument("--backbone",   type=str,   default=None,
                        choices=["efficientnet_b0", "resnet50", "densenet121", "ensemble"],
                        help="Model backbone (overrides config)")
    parser.add_argument("--epochs",     type=int,   default=None,
                        help="Number of training epochs (overrides config)")
    parser.add_argument("--batch_size", type=int,   default=None,
                        help="Batch size (overrides config)")
    parser.add_argument("--lr",         type=float, default=None,
                        help="Learning rate (overrides config)")
    parser.add_argument("--loss",       type=str,   default=None,
                        choices=["focal", "combined", "cross_entropy", "label_smoothing"],
                        help="Loss function (overrides config)")
    parser.add_argument("--save_dir",   type=str,   default="./checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--resume",     type=str,   default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--test_mode",  action="store_true",
                        help="Quick test: 2 epochs, batch_size=4")
    args = parser.parse_args()
    main(args)