"""
src/training/trainer.py
─────────────────────────────────────────────────────────────────────────────
Full training engine with:
  1. Warmup + Cosine Annealing LR scheduling
  2. Mixed Precision (AMP) — torch.cuda.amp.autocast + GradScaler
  3. Gradient clipping — prevents exploding gradients
  4. Early stopping — monitor val AUC with configurable patience
  5. Backbone freeze/unfreeze schedule — progressive training
  6. TensorBoard logging — loss, accuracy, AUC, LR, grad norms
  7. Per-epoch checkpoint saving — saves top-k best models
  8. Comprehensive training history — for plotting
  9. MetricTracker integration — per-batch accumulation
  10. Gradient norm tracking — diagnostic for training stability
─────────────────────────────────────────────────────────────────────────────
"""

import os
import time
import json
import math
import shutil
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .losses import build_loss
from .metrics import (
    MetricTracker,
    compute_metrics,
    format_metrics,
    get_classification_report,
    get_confusion_matrix,
)
from src.utils.logger import get_logger


logger = get_logger("Trainer")


# ═══════════════════════════════════════════════════════════════════════════
#  LR Schedulers
# ═══════════════════════════════════════════════════════════════════════════

class WarmupCosineScheduler:
    """
    Linear warmup followed by cosine annealing.

    During warmup (epoch < warmup_epochs):
        LR linearly increases from 0 → base_lr

    After warmup (epoch >= warmup_epochs):
        LR follows cosine decay from base_lr → min_lr

    Args:
        optimizer      : PyTorch optimizer
        warmup_epochs  : number of warmup epochs
        total_epochs   : total training epochs
        min_lr         : minimum LR at end of cosine decay

    Usage:
        scheduler = WarmupCosineScheduler(opt, warmup_epochs=5, total_epochs=50)
        for epoch in range(total_epochs):
            scheduler.step(epoch)
            train(...)
    """

    def __init__(
        self,
        optimizer:     torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs:  int,
        min_lr:        float = 1e-6,
    ):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.min_lr        = min_lr

        # Store initial learning rates
        self.base_lrs = [
            pg["lr"] for pg in optimizer.param_groups
        ]

    def step(self, epoch: int):
        """Update LR for the given epoch (0-indexed)."""
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if epoch < self.warmup_epochs:
                # Linear warmup: 0 → base_lr
                scale = (epoch + 1) / max(1, self.warmup_epochs)
                new_lr = base_lr * scale
            else:
                # Cosine annealing: base_lr → min_lr
                progress = (epoch - self.warmup_epochs) / max(
                    1, self.total_epochs - self.warmup_epochs
                )
                cosine_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
                new_lr = self.min_lr + (base_lr - self.min_lr) * cosine_scale

            pg["lr"] = new_lr

    def get_last_lr(self) -> List[float]:
        return [pg["lr"] for pg in self.optimizer.param_groups]

    def get_lr(self) -> float:
        """Return the first param group's learning rate."""
        return self.optimizer.param_groups[0]["lr"]


class StepDecayScheduler:
    """
    Step decay: reduce LR by `factor` every `step_size` epochs.

    Args:
        optimizer  : PyTorch optimizer
        step_size  : reduce LR every N epochs
        gamma      : multiplicative factor (LR *= gamma)
        min_lr     : minimum allowed LR
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        step_size: int   = 10,
        gamma:     float = 0.5,
        min_lr:    float = 1e-6,
    ):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma     = gamma
        self.min_lr    = min_lr

    def step(self, epoch: int):
        if epoch > 0 and epoch % self.step_size == 0:
            for pg in self.optimizer.param_groups:
                pg["lr"] = max(self.min_lr, pg["lr"] * self.gamma)

    def get_last_lr(self) -> List[float]:
        return [pg["lr"] for pg in self.optimizer.param_groups]

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


def build_scheduler(
    optimizer:     torch.optim.Optimizer,
    cfg:           dict,
):
    """
    Build a LR scheduler from config.

    Reads:
        scheduler      : 'cosine', 'step', or 'plateau'
        warmup_epochs  : warmup epochs (for cosine)
        epochs         : total epochs
    """
    scheduler_type = cfg.get("scheduler", "cosine").lower()
    total_epochs   = cfg.get("epochs", 50)
    warmup_epochs  = cfg.get("warmup_epochs", 5)

    if scheduler_type == "cosine":
        return WarmupCosineScheduler(
            optimizer,
            warmup_epochs = warmup_epochs,
            total_epochs  = total_epochs,
            min_lr        = 1e-6,
        )
    elif scheduler_type == "step":
        return StepDecayScheduler(
            optimizer,
            step_size = cfg.get("step_size", 10),
            gamma     = cfg.get("gamma",     0.5),
        )
    elif scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode     = "max",
            factor   = 0.5,
            patience = 5,
            verbose  = True,
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")


# ═══════════════════════════════════════════════════════════════════════════
#  Early Stopping
# ═══════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    """
    Early stopping monitor.

    Stops training when the monitored metric stops improving for
    `patience` consecutive epochs.

    Args:
        patience  : number of epochs to wait before stopping
        delta     : minimum improvement to count as "better"
        mode      : 'max' (higher is better) or 'min' (lower is better)
        verbose   : print message when counter increases

    Usage:
        es = EarlyStopping(patience=10, mode='max')
        for epoch in ...:
            should_stop = es(val_auc)
            if should_stop:
                break
    """

    def __init__(
        self,
        patience: int   = 10,
        delta:    float = 1e-4,
        mode:     str   = "max",
        verbose:  bool  = True,
    ):
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")

        self.patience  = patience
        self.delta     = delta
        self.mode      = mode
        self.verbose   = verbose

        self.counter   = 0
        self.best      = None
        self.stop      = False

    def __call__(self, metric: float) -> bool:
        """
        Update state and check if training should stop.

        Returns:
            True if training should stop, False otherwise
        """
        if self.best is None:
            self.best = metric
            return False

        if self.mode == "max":
            improved = metric >= self.best + self.delta
        else:
            improved = metric <= self.best - self.delta

        if improved:
            self.best    = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                logger.info(
                    f"  EarlyStopping: no improvement for {self.counter}/{self.patience} epochs "
                    f"(best={self.best:.4f})"
                )
            if self.counter >= self.patience:
                self.stop = True
                logger.info(f"  EarlyStopping triggered after {self.counter} epochs.")

        return self.stop

    def reset(self):
        self.counter = 0
        self.best    = None
        self.stop    = False


# ═══════════════════════════════════════════════════════════════════════════
#  Checkpoint Manager
# ═══════════════════════════════════════════════════════════════════════════

class CheckpointManager:
    """
    Manages saving and loading of model checkpoints.
    Keeps only the top-k best checkpoints on disk.

    Args:
        save_dir : directory to save checkpoints
        top_k    : number of best checkpoints to keep
        mode     : 'max' or 'min' for comparing metrics
    """

    def __init__(
        self,
        save_dir: str,
        top_k:    int = 3,
        mode:     str = "max",
    ):
        self.save_dir = save_dir
        self.top_k    = top_k
        self.mode     = mode
        os.makedirs(save_dir, exist_ok=True)

        # List of (metric_value, filepath) — maintained sorted
        self._saved: List[Tuple[float, str]] = []

    def save(
        self,
        model:     nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch:     int,
        metric:    float,
        cfg:       dict,
        history:   dict,
        tag:       str = "",
    ) -> str:
        """
        Save checkpoint and maintain top-k.

        Returns:
            Path to saved checkpoint
        """
        filename = (
            f"checkpoint_epoch{epoch:03d}"
            f"_metric{metric:.4f}"
            f"{('_' + tag) if tag else ''}.pth"
        )
        filepath = os.path.join(self.save_dir, filename)

        # Save checkpoint
        torch.save({
            "epoch":      epoch,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "metric":     metric,
            "history":    history,
            "cfg":        cfg,
            "timestamp":  datetime.now().isoformat(),
        }, filepath)

        logger.info(f"  Saved checkpoint → {filepath}")

        # Maintain top-k: add to list, remove worst if exceeded
        self._saved.append((metric, filepath))
        self._saved.sort(
            key    = lambda x: x[0],
            reverse = (self.mode == "max"),
        )

        while len(self._saved) > self.top_k:
            _, worst_path = self._saved.pop()
            if os.path.exists(worst_path):
                os.remove(worst_path)
                logger.info(f"  Removed old checkpoint: {os.path.basename(worst_path)}")

        return filepath

    def save_best(
        self,
        model:     nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch:     int,
        metric:    float,
        cfg:       dict,
        history:   dict,
    ) -> str:
        """Save as best_model.pth (always overwritten)."""
        filepath = os.path.join(self.save_dir, "best_model.pth")
        torch.save({
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metric":    metric,
            "history":   history,
            "cfg":       cfg,
            "timestamp": datetime.now().isoformat(),
        }, filepath)
        return filepath

    def load_best(
        self,
        model:     nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device:    str = "cpu",
    ) -> dict:
        """Load best_model.pth into model and optionally optimizer."""
        path = os.path.join(self.save_dir, "best_model.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No best checkpoint found at {path}")

        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt["model"])
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        logger.info(
            f"Loaded best checkpoint from epoch {ckpt.get('epoch', '?')} "
            f"(metric={ckpt.get('metric', 0):.4f})"
        )
        return ckpt


# ═══════════════════════════════════════════════════════════════════════════
#  Main Trainer
# ═══════════════════════════════════════════════════════════════════════════

class Trainer:
    """
    Full training engine for breast cancer detection models.

    Handles the complete training loop:
        • Learning rate scheduling (warmup + cosine)
        • Mixed precision (AMP) for faster GPU training
        • Gradient clipping for training stability
        • Backbone freeze/unfreeze schedule
        • Per-epoch metric computation (accuracy, AUC, F1, sensitivity)
        • TensorBoard logging
        • Checkpoint saving (best + top-k)
        • Early stopping
        • Training history for plotting

    Args:
        model        : PyTorch model (EfficientNetCBAM, ResNet50, etc.)
        train_loader : DataLoader for training set
        val_loader   : DataLoader for validation set
        cfg          : configuration dict (from load_config())
        save_dir     : directory for checkpoints

    Usage:
        trainer = Trainer(model, train_loader, val_loader, cfg)
        history = trainer.fit()
    """

    def __init__(
        self,
        model:        nn.Module,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        cfg:          dict,
        save_dir:     str = "./checkpoints",
    ):
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg          = cfg
        self.save_dir     = save_dir
        self.epoch        = 0

        # ── Device setup ──────────────────────────────────────────────────
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Training device: {self.device}")

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

        self.model = self.model.to(self.device)

        # Device type string required by torch.amp.autocast / GradScaler
        self._device_type = "cuda" if torch.cuda.is_available() else "cpu"

        # ── Loss function ─────────────────────────────────────────────────
        self.criterion = build_loss(cfg).to(self.device)

        # ── Optimizer ─────────────────────────────────────────────────────
        self.optimizer = self._build_optimizer()

        # ── LR Scheduler ──────────────────────────────────────────────────
        self.scheduler = build_scheduler(self.optimizer, cfg)

        # ── Mixed precision ───────────────────────────────────────────────
        self.use_amp = (
            cfg.get("mixed_precision", True) and
            torch.cuda.is_available()
        )
        self.scaler = GradScaler(self._device_type, enabled=self.use_amp)
        logger.info(f"Mixed precision (AMP): {self.use_amp}")

        # ── Early stopping ─────────────────────────────────────────────────
        self.early_stopping = EarlyStopping(
            patience = cfg.get("patience", 10),
            delta    = cfg.get("es_delta", 1e-4),
            mode     = "max",
            verbose  = True,
        )

        # ── Checkpoint manager ─────────────────────────────────────────────
        self.ckpt_manager = CheckpointManager(
            save_dir = save_dir,
            top_k    = cfg.get("save_top_k", 3),
            mode     = "max",
        )

        # ── TensorBoard ────────────────────────────────────────────────────
        tb_dir = os.path.join(cfg.get("log_dir", "./logs"), "tensorboard")
        os.makedirs(tb_dir, exist_ok=True)
        self.writer = SummaryWriter(tb_dir)
        logger.info(f"TensorBoard: {tb_dir}")

        # ── Backbone freeze schedule ───────────────────────────────────────
        self.freeze_for = cfg.get("freeze_backbone_epochs", 0)
        if self.freeze_for > 0 and hasattr(model, "freeze_backbone"):
            model.freeze_backbone()
            logger.info(f"Backbone frozen for first {self.freeze_for} epochs")

        # ── Training history ───────────────────────────────────────────────
        from .metrics import CLASS_NAMES
        self.class_names = CLASS_NAMES
        self.minority_class = self.class_names[-1].lower()

        self.history: Dict[str, List[float]] = {
            "train_loss":     [],
            "val_loss":       [],
            "train_acc":      [],
            "val_acc":        [],
            "train_f1":       [],
            "val_f1":         [],
            "val_auc":        [],
            f"val_sensitivity_{self.minority_class}": [],
            f"val_specificity_{self.minority_class}": [],
            "lr":             [],
            "grad_norm":      [],
        }

        self.best_val_auc   = 0.0
        self.best_epoch     = 0

        # ── Log model info ─────────────────────────────────────────────────
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        train_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        logger.info(f"Model: {total_params:.2f}M total params, {train_params:.2f}M trainable")

    # ── Mixup augmentation ─────────────────────────────────────────────────

    @staticmethod
    def _mixup_data(x, y, alpha=0.4):
        """
        Mixup: blend pairs of images and labels to create virtual samples.
        Proven to improve generalization on small medical image datasets.

        Args:
            x     : (B, C, H, W) batch of images
            y     : (B,) batch of labels
            alpha : Beta distribution parameter (0.4 works well)

        Returns:
            mixed_x, y_a, y_b, lam
        """
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1.0

        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam

    @staticmethod
    def _mixup_criterion(criterion, logits, y_a, y_b, lam):
        """Compute loss with Mixup: weighted combination of both labels."""
        return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)

    # ── Optimizer builder ─────────────────────────────────────────────────

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build optimizer with per-group LR if backbone has different LR."""
        opt_name = self.cfg.get("optimizer", "adamw").lower()
        base_lr  = float(self.cfg.get("learning_rate", 1e-4))
        wd       = float(self.cfg.get("weight_decay",  1e-4))

        # Use different LR for backbone vs head
        backbone_lr_mult = float(self.cfg.get("backbone_lr_factor", self.cfg.get("backbone_lr_mult", 0.1)))

        if hasattr(self.model, "classifier"):
            # Head params — full LR
            head_params = list(self.model.classifier.parameters())
            head_ids    = {id(p) for p in head_params}

            # Backbone params — reduced LR
            backbone_params = [
                p for p in self.model.parameters()
                if id(p) not in head_ids
            ]

            param_groups = [
                {"params": backbone_params, "lr": base_lr * backbone_lr_mult,
                 "name": "backbone"},
                {"params": head_params,     "lr": base_lr,
                 "name": "head"},
            ]
        else:
            param_groups = self.model.parameters()

        if opt_name == "adamw":
            optimizer = torch.optim.AdamW(
                param_groups,
                lr           = base_lr,
                weight_decay = wd,
                betas        = (0.9, 0.999),
                eps          = 1e-8,
            )
        elif opt_name == "sgd":
            optimizer = torch.optim.SGD(
                param_groups,
                lr           = base_lr,
                momentum     = 0.9,
                weight_decay = wd,
                nesterov     = True,
            )
        elif opt_name == "adam":
            optimizer = torch.optim.Adam(
                param_groups,
                lr           = base_lr,
                weight_decay = wd,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

        logger.info(
            f"Optimizer: {opt_name.upper()} | "
            f"LR={base_lr:.2e} | "
            f"backbone_LR={base_lr * backbone_lr_mult:.2e} | "
            f"WD={wd:.2e}"
        )
        return optimizer

    # ═══════════════════════════════════════════════════════════════════════
    #  Training epoch
    # ═══════════════════════════════════════════════════════════════════════

    def _train_epoch(self) -> Dict[str, float]:
        """
        Run one training epoch.

        Returns:
            dict with: loss, accuracy, f1_macro, grad_norm
        """
        self.model.train()

        tracker   = MetricTracker()
        grad_norms: List[float] = []
        t_start   = time.time()

        mixup_alpha = float(self.cfg.get("mixup_alpha", 0.0))
        use_mixup   = mixup_alpha > 0

        for batch_idx, (imgs, labels) in enumerate(self.train_loader):
            imgs   = imgs.to(self.device,   non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # ── Mixup augmentation ─────────────────────────────────────────
            if use_mixup:
                imgs, labels_a, labels_b, lam = self._mixup_data(imgs, labels, mixup_alpha)

            # ── Forward pass (with AMP) ───────────────────────────────────
            self.optimizer.zero_grad(set_to_none=True)

            with autocast(self._device_type, enabled=self.use_amp):
                logits = self.model(imgs)
                if use_mixup:
                    loss = self._mixup_criterion(self.criterion, logits, labels_a, labels_b, lam)
                else:
                    loss = self.criterion(logits, labels)

            # ── Backward pass ─────────────────────────────────────────────
            self.scaler.scale(loss).backward()

            # Unscale gradients before clipping
            self.scaler.unscale_(self.optimizer)

            # Gradient clipping
            max_norm    = float(self.cfg.get("grad_clip", 1.0))
            grad_norm   = nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=max_norm,
            ).item()
            grad_norms.append(grad_norm)

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # ── Track metrics ─────────────────────────────────────────────
            with torch.no_grad():
                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)

            tracker.update(
                preds  = preds.cpu().numpy(),
                labels = labels.cpu().numpy(),
                probs  = probs.cpu().numpy(),
                loss   = loss.item(),
                n      = imgs.size(0),
            )

            # ── Log every N steps to TensorBoard ─────────────────────────
            log_every = self.cfg.get("log_every_n_steps", 10)
            if batch_idx % log_every == 0:
                global_step = (self.epoch - 1) * len(self.train_loader) + batch_idx
                self.writer.add_scalar("Batch/loss",      loss.item(),  global_step)
                self.writer.add_scalar("Batch/grad_norm", grad_norm,    global_step)

        # ── Epoch metrics ─────────────────────────────────────────────────
        y_true, y_pred, y_prob = tracker.get_arrays()
        metrics = compute_metrics(y_true, y_pred, y_prob, prefix="train_")
        metrics["train_loss"]      = tracker.avg_loss
        metrics["train_grad_norm"] = float(np.mean(grad_norms))
        metrics["train_time_sec"]  = time.time() - t_start

        return metrics

    # ═══════════════════════════════════════════════════════════════════════
    #  Validation epoch
    # ═══════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def _val_epoch(self) -> Dict[str, float]:
        """
        Run one validation epoch (no gradient computation).

        Returns:
            dict with all metrics prefixed "val_"
        """
        self.model.eval()

        tracker = MetricTracker()
        t_start = time.time()

        for imgs, labels in self.val_loader:
            imgs   = imgs.to(self.device,   non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(self._device_type, enabled=self.use_amp):
                logits = self.model(imgs)
                loss   = self.criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            tracker.update(
                preds  = preds.cpu().numpy(),
                labels = labels.cpu().numpy(),
                probs  = probs.cpu().numpy(),
                loss   = loss.item(),
                n      = imgs.size(0),
            )

        y_true, y_pred, y_prob = tracker.get_arrays()
        metrics = compute_metrics(y_true, y_pred, y_prob, prefix="val_")
        metrics["val_loss"]     = tracker.avg_loss
        metrics["val_time_sec"] = time.time() - t_start

        return metrics

    # ═══════════════════════════════════════════════════════════════════════
    #  TensorBoard logging
    # ═══════════════════════════════════════════════════════════════════════

    def _log_to_tensorboard(
        self,
        train_metrics: dict,
        val_metrics:   dict,
        epoch:         int,
    ):
        """Log all epoch metrics to TensorBoard."""
        # Loss
        self.writer.add_scalars("Epoch/Loss", {
            "train": train_metrics.get("train_loss", 0),
            "val":   val_metrics.get("val_loss",   0),
        }, epoch)

        # Accuracy
        self.writer.add_scalars("Epoch/Accuracy", {
            "train": train_metrics.get("train_accuracy", 0),
            "val":   val_metrics.get("val_accuracy",   0),
        }, epoch)

        # AUC
        self.writer.add_scalar(
            "Epoch/Val_AUC",
            val_metrics.get("val_auc_ovr", 0),
            epoch,
        )

        # F1
        self.writer.add_scalars("Epoch/F1_macro", {
            "train": train_metrics.get("train_f1_macro", 0),
            "val":   val_metrics.get("val_f1_macro",   0),
        }, epoch)

        # Malignant sensitivity (most important clinical metric)
        self.writer.add_scalar(
            "Epoch/Val_Sensitivity_Malignant",
            val_metrics.get("val_sensitivity_malignant", 0),
            epoch,
        )
        self.writer.add_scalar(
            "Epoch/Val_Specificity_Malignant",
            val_metrics.get("val_specificity_malignant", 0),
            epoch,
        )

        # Learning rate
        self.writer.add_scalar(
            "Epoch/LR",
            self.scheduler.get_lr()
            if hasattr(self.scheduler, "get_lr")
            else self.optimizer.param_groups[0]["lr"],
            epoch,
        )

        # Gradient norm
        self.writer.add_scalar(
            "Epoch/Grad_norm",
            train_metrics.get("train_grad_norm", 0),
            epoch,
        )

    # ═══════════════════════════════════════════════════════════════════════
    #  History update
    # ═══════════════════════════════════════════════════════════════════════

    def _update_history(
        self,
        train_metrics: dict,
        val_metrics:   dict,
        lr:            float,
    ):
        """Append epoch results to training history."""
        self.history["train_loss"].append(train_metrics.get("train_loss",     0.0))
        self.history["val_loss"].append(  val_metrics.get("val_loss",         0.0))
        self.history["train_acc"].append( train_metrics.get("train_accuracy",  0.0))
        self.history["val_acc"].append(   val_metrics.get("val_accuracy",      0.0))
        self.history["train_f1"].append(  train_metrics.get("train_f1_macro",  0.0))
        self.history["val_f1"].append(    val_metrics.get("val_f1_macro",      0.0))
        self.history["val_auc"].append(   val_metrics.get("val_auc_ovr",       0.0))
        self.history["val_sensitivity_malignant"].append(
            val_metrics.get("val_sensitivity_malignant", 0.0)
        )
        self.history["val_specificity_malignant"].append(
            val_metrics.get("val_specificity_malignant", 0.0)
        )
        self.history["lr"].append(lr)
        self.history["grad_norm"].append(
            train_metrics.get("train_grad_norm", 0.0)
        )

    # ═══════════════════════════════════════════════════════════════════════
    #  Main training loop
    # ═══════════════════════════════════════════════════════════════════════

    def fit(self) -> dict:
        """
        Run the full training loop.

        Returns:
            history dict with lists of per-epoch metrics
        """
        total_epochs = self.cfg.get("epochs", 50)
        logger.info(f"\n{'═'*60}")
        logger.info(f"  Starting training for {total_epochs} epochs")
        logger.info(f"{'═'*60}")

        training_start = time.time()

        for epoch in range(1, total_epochs + 1):
            self.epoch = epoch

            # ── Backbone unfreeze (progressive) ───────────────────────────
            if epoch == self.freeze_for + 1:
                unfreeze_n = self.cfg.get("unfreeze_last_n", 0)
                if unfreeze_n > 0 and hasattr(self.model, "unfreeze_last_n_blocks"):
                    self.model.unfreeze_last_n_blocks(unfreeze_n)
                    logger.info(f"  Epoch {epoch}: Last {unfreeze_n} backbone blocks unfrozen.")
                elif hasattr(self.model, "unfreeze_backbone"):
                    self.model.unfreeze_backbone()
                    logger.info(f"  Epoch {epoch}: Full backbone unfrozen.")
                # Rebuild optimizer with backbone LR after unfreezing
                self.optimizer = self._build_optimizer()
                self.scheduler = build_scheduler(self.optimizer, self.cfg)

            # ── LR step ───────────────────────────────────────────────────
            if hasattr(self.scheduler, "step") and not isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.scheduler.step(epoch - 1)

            current_lr = (
                self.scheduler.get_lr()
                if hasattr(self.scheduler, "get_lr")
                else self.optimizer.param_groups[0]["lr"]
            )

            # ── Train ─────────────────────────────────────────────────────
            train_metrics = self._train_epoch()

            # ── Validate ──────────────────────────────────────────────────
            val_metrics = self._val_epoch()

            # ── ReduceLROnPlateau step ─────────────────────────────────────
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics.get("val_auc_ovr", 0))

            # ── Logging ───────────────────────────────────────────────────
            val_auc = val_metrics.get("val_auc_ovr", 0.0)
            val_acc = val_metrics.get("val_accuracy", 0.0)
            val_f1  = val_metrics.get("val_f1_macro", 0.0)
            val_sen = val_metrics.get("val_sensitivity_malignant", 0.0)
            tr_loss = train_metrics.get("train_loss", 0.0)
            vl_loss = val_metrics.get("val_loss", 0.0)
            tr_acc  = train_metrics.get("train_accuracy", 0.0)

            logger.info(
                f"Epoch [{epoch:03d}/{total_epochs}] "
                f"LR={current_lr:.2e} | "
                f"Train Loss={tr_loss:.4f} Acc={tr_acc:.4f} | "
                f"Val Loss={vl_loss:.4f} Acc={val_acc:.4f} "
                f"AUC={val_auc:.4f} F1={val_f1:.4f} "
                f"Sens(Mal)={val_sen:.4f} | "
                f"{train_metrics.get('train_time_sec', 0):.1f}s"
            )

            # ── TensorBoard ───────────────────────────────────────────────
            self._log_to_tensorboard(train_metrics, val_metrics, epoch)

            # ── History ───────────────────────────────────────────────────
            self._update_history(train_metrics, val_metrics, current_lr)

            # ── Save checkpoint ───────────────────────────────────────────
            if val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self.best_epoch   = epoch
                self.ckpt_manager.save_best(
                    self.model, self.optimizer, epoch, val_auc,
                    self.cfg, self.history
                )
                logger.info(
                    f"  ✓ New best! AUC={val_auc:.4f} "
                    f"Sensitivity(Malignant)={val_sen:.4f}"
                )

            # Save top-k checkpoint
            self.ckpt_manager.save(
                self.model, self.optimizer, epoch, val_auc,
                self.cfg, self.history
            )

            # ── Early stopping ─────────────────────────────────────────────
            if self.early_stopping(val_auc):
                logger.info(
                    f"\n  Early stopping at epoch {epoch}. "
                    f"Best epoch: {self.best_epoch} (AUC={self.best_val_auc:.4f})"
                )
                break

        # ── Training complete ──────────────────────────────────────────────
        total_time = time.time() - training_start
        self.writer.close()

        logger.info(f"\n{'═'*60}")
        logger.info(f"  Training complete in {total_time/60:.1f} minutes")
        logger.info(f"  Best epoch : {self.best_epoch}")
        logger.info(f"  Best val AUC: {self.best_val_auc:.4f}")
        logger.info(f"{'═'*60}\n")

        # Save history to JSON
        history_path = os.path.join(self.save_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"  Training history saved → {history_path}")

        return self.history

    # ═══════════════════════════════════════════════════════════════════════
    #  Test evaluation
    # ═══════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def evaluate(
        self,
        test_loader: DataLoader,
        checkpoint:  Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Evaluate the model on a test set.
        Optionally loads from a specific checkpoint.

        Args:
            test_loader : DataLoader for test set
            checkpoint  : path to checkpoint (None = use current model)

        Returns:
            dict of test metrics
        """
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location=self.device)
            self.model.load_state_dict(ckpt["model"])
            logger.info(
                f"Loaded checkpoint: {checkpoint} "
                f"(epoch={ckpt.get('epoch','?')})"
            )

        self.model.eval()
        tracker = MetricTracker()

        for imgs, labels in test_loader:
            imgs   = imgs.to(self.device,   non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(self._device_type, enabled=self.use_amp):
                logits = self.model(imgs)
                loss   = self.criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            tracker.update(
                preds  = preds.cpu().numpy(),
                labels = labels.cpu().numpy(),
                probs  = probs.cpu().numpy(),
                loss   = loss.item(),
                n      = imgs.size(0),
            )

        y_true, y_pred, y_prob = tracker.get_arrays()
        metrics = compute_metrics(y_true, y_pred, y_prob, prefix="test_")
        metrics["test_loss"] = tracker.avg_loss

        logger.info("\n" + format_metrics(metrics, title="Test Set Evaluation"))
        logger.info("\n" + get_classification_report(y_true, y_pred))

        return metrics, y_true, y_pred, y_prob