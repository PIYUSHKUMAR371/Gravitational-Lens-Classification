"""
train.py
--------
Competition-grade training loop.

Features:
  • Mixed precision (fp16) via torch.amp
  • Gradient clipping
  • CosineAnnealingLR scheduler
  • EarlyStopping on val AUC
  • Model checkpointing (best AUC)
  • Staged fine-tuning (freeze backbone → warm head → unfreeze all)
  • Per-epoch CSV logging
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from sklearn.metrics import roc_auc_score

from utils import AverageMeter, EarlyStopping, CSVLogger, Timer, save_checkpoint


# ── Loss builder ──────────────────────────────────────────────────────────
def build_criterion(class_weights: torch.Tensor = None,
                    label_smoothing: float = 0.1,
                    use_focal: bool = False,
                    focal_gamma: float = 2.0,
                    device: torch.device = None):
    from model import FocalLoss
    if use_focal:
        w = class_weights.to(device) if class_weights is not None else None
        return FocalLoss(gamma=focal_gamma, weight=w, label_smoothing=label_smoothing)
    w = class_weights.to(device) if class_weights is not None else None
    return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)


# ── Optimizer builder ─────────────────────────────────────────────────────
def build_optimizer(model: nn.Module, lr: float = 1e-4,
                    weight_decay: float = 1e-2) -> torch.optim.AdamW:
    # Separate backbone (lower lr) and head (higher lr) parameter groups
    backbone_params = []
    head_params     = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "head" in name or "classifier" in name or "fc" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)
    param_groups = [
        {"params": backbone_params, "lr": lr * 0.1},
        {"params": head_params,     "lr": lr},
    ]
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


# ── Scheduler builder ─────────────────────────────────────────────────────
def build_scheduler(optimizer, T_max: int, eta_min: float = 1e-6):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=T_max, eta_min=eta_min
    )


# ── One training epoch ────────────────────────────────────────────────────
def train_one_epoch(
    model     : nn.Module,
    loader    ,
    criterion ,
    optimizer : torch.optim.Optimizer,
    scaler    : GradScaler,
    device    : torch.device,
    clip_grad : float = 1.0,
    epoch     : int   = 0,
) -> tuple[float, float]:
    """Returns (avg_loss, accuracy)."""
    model.train()
    loss_meter = AverageMeter("loss")
    correct    = 0
    total      = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, dtype=torch.float16):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
        scaler.step(optimizer)
        scaler.update()

        loss_meter.update(loss.item(), images.size(0))
        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        if (batch_idx + 1) % 20 == 0:
            print(f"  [Epoch {epoch}] step {batch_idx+1}/{len(loader)} "
                  f"| loss={loss_meter.avg:.4f}")

    acc = correct / total
    return loss_meter.avg, acc


# ── Validation epoch ───────────────────────────────────────────────────────
@torch.no_grad()
def validate(
    model    : nn.Module,
    loader   ,
    criterion,
    device   : torch.device,
    num_classes: int = 3,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Returns (avg_loss, accuracy, macro_auc, all_probs, all_labels)."""
    model.eval()
    loss_meter = AverageMeter("val_loss")
    all_probs  = []
    all_labels = []
    correct    = 0
    total      = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type, dtype=torch.float16):
            logits = model(images)
            loss   = criterion(logits, labels)

        loss_meter.update(loss.item(), images.size(0))

        probs    = torch.softmax(logits.float(), dim=1)
        preds    = probs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    acc        = correct / total

    # One-vs-rest AUC
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(all_labels, classes=list(range(num_classes)))
    try:
        auc = roc_auc_score(y_bin, all_probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = 0.5   # fallback if only one class present in batch

    return loss_meter.avg, acc, auc, all_probs, all_labels


# ── Full training pipeline ─────────────────────────────────────────────────
def train_model(
    model          ,
    train_loader   ,
    val_loader     ,
    device         : torch.device,
    num_classes    : int   = 3,
    epochs         : int   = 30,
    lr             : float = 1e-4,
    weight_decay   : float = 1e-2,
    clip_grad      : float = 1.0,
    label_smoothing: float = 0.1,
    use_focal      : bool  = False,
    class_weights  : torch.Tensor = None,
    patience       : int   = 5,
    checkpoint_path: str   = "best_model.pth",
    log_path       : str   = "training_log.csv",
    warmup_epochs  : int   = 3,     # freeze backbone for warmup_epochs
    model_name     : str   = "model",
) -> dict:
    """
    Trains a single model. Returns dict with best_auc, history.
    """
    from model import set_backbone_trainable

    # ── Staged fine-tuning: warm up head only ─────────────────────────────
    print(f"\n[Train:{model_name}] Warm-up phase — freezing backbone for {warmup_epochs} epochs …")
    set_backbone_trainable(model, trainable=False)

    criterion = build_criterion(class_weights, label_smoothing, use_focal, device=device)
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, T_max=epochs)
    scaler    = GradScaler()
    stopper   = EarlyStopping(patience=patience, mode="max")
    logger    = CSVLogger(log_path, ["epoch", "train_loss", "train_acc",
                                      "val_loss", "val_acc", "val_auc", "lr"])

    best_auc  = 0.0
    history   = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": []}

    for epoch in range(1, epochs + 1):

        # Unfreeze backbone after warmup
        if epoch == warmup_epochs + 1:
            print(f"\n[Train:{model_name}] Unfreezing backbone at epoch {epoch} …")
            set_backbone_trainable(model, trainable=True)
            # Rebuild optimizer with backbone lr
            optimizer = build_optimizer(model, lr=lr * 0.1, weight_decay=weight_decay)
            scheduler = build_scheduler(optimizer, T_max=epochs - warmup_epochs)
            scaler    = GradScaler()

        with Timer() as t:
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device,
                clip_grad=clip_grad, epoch=epoch)
            val_loss, val_acc, val_auc, _, _ = validate(
                model, val_loader, criterion, device, num_classes)

        current_lr = optimizer.param_groups[-1]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        print(f"\n[{model_name}] Epoch {epoch:02d}/{epochs}  ({t})  "
              f"| train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"| val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"val_AUC={val_auc:.4f}  lr={current_lr:.2e}")

        logger.log({"epoch": epoch, "train_loss": f"{train_loss:.4f}",
                    "train_acc": f"{train_acc:.4f}", "val_loss": f"{val_loss:.4f}",
                    "val_acc": f"{val_acc:.4f}", "val_auc": f"{val_auc:.4f}",
                    "lr": f"{current_lr:.2e}"})

        # Save best checkpoint
        if val_auc > best_auc:
            best_auc = val_auc
            save_checkpoint({
                "epoch"        : epoch,
                "model_name"   : model_name,
                "model_state"  : model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_auc"     : best_auc,
                "val_acc"      : val_acc,
            }, checkpoint_path)
            print(f"  ★ New best AUC: {best_auc:.4f}  — checkpoint saved.")

        if stopper(val_auc):
            break

    print(f"\n[Train:{model_name}] Done. Best Val AUC = {best_auc:.4f}")
    return {"best_auc": best_auc, "history": history}
