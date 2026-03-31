"""
eval.py
-------
Evaluation module with:
  • Standard inference
  • Test-Time Augmentation (TTA)
  • Ensemble averaging
  • ROC Curves (per-class + macro)
  • Confusion Matrix
  • Per-class AUC
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    confusion_matrix, classification_report, accuracy_score,
)
from sklearn.preprocessing import label_binarize

from dataset import IDX_TO_LABEL, NUM_CLASSES, get_tta_transforms, LensDataset
from torch.utils.data import DataLoader


# ── Standard inference ─────────────────────────────────────────────────────
@torch.no_grad()
def predict(
    model  : nn.Module,
    loader : DataLoader,
    device : torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (probs [N, C], labels [N])."""
    model.eval()
    all_probs  = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        ctx    = autocast(device_type=device.type, dtype=torch.float16) if use_amp \
                 else torch.no_grad()
        with ctx:
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_probs, 0), np.concatenate(all_labels, 0)


# ── TTA inference ─────────────────────────────────────────────────────────
@torch.no_grad()
def predict_tta(
    model      : nn.Module,
    dataset    : LensDataset,
    device     : torch.device,
    img_size   : int = 224,
    batch_size : int = 32,
    num_workers: int = 4,
    use_amp    : bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Runs TTA over 4 augmentation variants and averages probabilities.
    Returns (avg_probs [N, C], labels [N]).
    """
    model.eval()
    tta_transforms = get_tta_transforms(img_size)
    N  = len(dataset)
    C  = NUM_CLASSES
    accumulated_probs = np.zeros((N, C), dtype=np.float64)
    labels_stored     = None

    for t_idx, transform in enumerate(tta_transforms):
        dataset.transform = transform   # hot-swap transform
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )
        probs_t = []
        labels_t = []
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            ctx = autocast(device_type=device.type, dtype=torch.float16) if use_amp \
                  else torch.no_grad()
            with ctx:
                logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
            probs_t.append(probs.cpu().numpy())
            labels_t.append(labels.numpy())

        probs_t  = np.concatenate(probs_t,  0)
        labels_t = np.concatenate(labels_t, 0)
        accumulated_probs += probs_t
        if labels_stored is None:
            labels_stored = labels_t
        print(f"  TTA variant {t_idx+1}/{len(tta_transforms)} done.")

    avg_probs = accumulated_probs / len(tta_transforms)
    return avg_probs, labels_stored


# ── Ensemble prediction ────────────────────────────────────────────────────
def ensemble_predict(
    probs_list : list[np.ndarray],
    weights    : list[float] = None,
) -> np.ndarray:
    """
    Weighted average of probability arrays.
    weights defaults to equal weighting.
    """
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()
    combined = sum(w * p for w, p in zip(weights, probs_list))
    return combined


# ── AUC computation ────────────────────────────────────────────────────────
def compute_auc(probs: np.ndarray, labels: np.ndarray,
                num_classes: int = NUM_CLASSES) -> tuple[float, dict]:
    """
    Returns (macro_auc, {class_name: per_class_auc}).
    """
    y_bin = label_binarize(labels, classes=list(range(num_classes)))
    per_class = {}
    for i in range(num_classes):
        try:
            auc_i = roc_auc_score(y_bin[:, i], probs[:, i])
        except ValueError:
            auc_i = 0.5
        per_class[IDX_TO_LABEL[i]] = auc_i

    try:
        macro = roc_auc_score(y_bin, probs, multi_class="ovr", average="macro")
    except ValueError:
        macro = 0.5

    return macro, per_class


# ── ROC curve plot ─────────────────────────────────────────────────────────
def plot_roc_curves(
    probs      : np.ndarray,
    labels     : np.ndarray,
    save_path  : str = "roc_curves.png",
    title      : str = "ROC Curves — Multi-class",
    num_classes: int = NUM_CLASSES,
):
    y_bin  = label_binarize(labels, classes=list(range(num_classes)))
    colors = ["#E63946", "#2A9D8F", "#E9C46A"]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor("#0D1117")
    fig.patch.set_facecolor("#0D1117")

    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        try:
            auc_i = roc_auc_score(y_bin[:, i], probs[:, i])
        except ValueError:
            auc_i = 0.5
        ax.plot(fpr, tpr, lw=2.2, color=colors[i],
                label=f"{IDX_TO_LABEL[i]}  (AUC = {auc_i:.4f})")

    # Macro average
    try:
        macro = roc_auc_score(y_bin, probs, multi_class="ovr", average="macro")
        # Micro (aggregate)
        fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), probs.ravel())
        ax.plot(fpr_micro, tpr_micro, lw=2.5, color="white", linestyle="--",
                label=f"Macro AUC = {macro:.4f}")
    except ValueError:
        pass

    ax.plot([0, 1], [0, 1], "gray", linestyle=":", lw=1.2)
    ax.set_xlabel("False Positive Rate", color="white", fontsize=12)
    ax.set_ylabel("True Positive Rate", color="white", fontsize=12)
    ax.set_title(title, color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(loc="lower right", fontsize=10, facecolor="#1C2333",
              labelcolor="white", edgecolor="#555")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] ROC curve saved → {save_path}")


# ── Confusion matrix plot ──────────────────────────────────────────────────
def plot_confusion_matrix(
    probs    : np.ndarray,
    labels   : np.ndarray,
    save_path: str = "confusion_matrix.png",
    title    : str = "Confusion Matrix",
):
    preds = probs.argmax(axis=1)
    cm    = confusion_matrix(labels, preds)
    cls   = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_facecolor("#0D1117")
    fig.patch.set_facecolor("#0D1117")

    im = ax.imshow(cm, cmap="Blues", vmin=0)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(cls, rotation=20, ha="right", color="white", fontsize=10)
    ax.set_yticklabels(cls, color="white", fontsize=10)
    ax.set_xlabel("Predicted", color="white", fontsize=11)
    ax.set_ylabel("True",      color="white", fontsize=11)
    ax.set_title(title, color="white", fontsize=13, fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm[i, j] < thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Confusion matrix saved → {save_path}")


# ── Full evaluation report ─────────────────────────────────────────────────
def full_evaluation(
    probs      : np.ndarray,
    labels     : np.ndarray,
    save_dir   : str = ".",
    prefix     : str = "ensemble",
    num_classes: int = NUM_CLASSES,
) -> dict:
    """
    Runs all metrics, prints report, saves plots.
    Returns a dict of key metrics.
    """
    os.makedirs(save_dir, exist_ok=True)

    preds  = probs.argmax(axis=1)
    acc    = accuracy_score(labels, preds)
    macro_auc, per_cls_auc = compute_auc(probs, labels, num_classes)
    cls_names = [IDX_TO_LABEL[i] for i in range(num_classes)]

    print("\n" + "═" * 60)
    print(f"  FINAL EVALUATION  [{prefix}]")
    print("═" * 60)
    print(f"  Accuracy         : {acc*100:.2f}%")
    print(f"  Macro AUC        : {macro_auc:.4f}")
    print("  Per-class AUC:")
    for name, auc_v in per_cls_auc.items():
        print(f"    {name:<22}: {auc_v:.4f}")
    print()
    print(classification_report(labels, preds, target_names=cls_names))
    print("═" * 60 + "\n")

    # Save plots
    plot_roc_curves(probs, labels,
                    save_path=os.path.join(save_dir, f"{prefix}_roc_curves.png"),
                    title=f"ROC Curves — {prefix}")
    plot_confusion_matrix(probs, labels,
                          save_path=os.path.join(save_dir, f"{prefix}_confusion_matrix.png"),
                          title=f"Confusion Matrix — {prefix}")

    return {"accuracy": acc, "macro_auc": macro_auc, "per_class_auc": per_cls_auc}
