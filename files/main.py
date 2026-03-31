# """
# main.py
# -------
# Master orchestration script.

# Run:
#     python main.py

# All paths and hyperparameters are configured in the CONFIG dict below.
# No manual changes are needed for the default dataset layout.
# """

# import os
# import sys
# import numpy as np
# import torch

# # ── Project imports ────────────────────────────────────────────────────────
# from utils    import seed_everything, get_device, save_predictions, save_config
# from dataset  import build_dataloaders, LensDataset, get_val_transforms, IDX_TO_LABEL, NUM_CLASSES
# from model    import build_models, EnsembleModel, set_backbone_trainable, count_parameters
# from train    import train_model, build_criterion
# from eval     import (predict, predict_tta, ensemble_predict, full_evaluation,
#                       compute_auc, plot_roc_curves, plot_confusion_matrix)


# # ════════════════════════════════════════════════════════════════════════════
# #  CONFIGURATION  (edit only this block if needed)
# # ════════════════════════════════════════════════════════════════════════════
# CONFIG = {
#     # ── Dataset ─────────────────────────────────────────────────────────────
#     "dataset_root" : r"C:\Users\piyush kumar\Downloads\dataset_extracted\dataset",
#     "train_subdir"  : "train",
#     "val_subdir"    : "val",
#     "img_size"      : 224,
#     "batch_size"    : 16,
#     "num_workers"   : 0,         # set 0 on Windows if multiprocessing issues arise

#     # ── Training ─────────────────────────────────────────────────────────────
#     "epochs"        : 1,
#     "lr"            : 1e-4,
#     "weight_decay"  : 1e-2,
#     "label_smoothing": 0.1,
#     "clip_grad"     : 1.0,
#     "patience"      : 5,
#     "warmup_epochs" : 0,
#     "use_focal"     : False,     # switch to True to use Focal Loss instead

#     # ── Model ────────────────────────────────────────────────────────────────
#     "dropout_eff"   : 0.45,
#     "dropout_res"   : 0.40,
#     "pretrained"    : True,

#     # ── Ensemble ────────────────────────────────────────────────────────────
#     "ensemble_weights": [0.60, 0.40],   # [EfficientNet, ResNet]

#     # ── Output ──────────────────────────────────────────────────────────────
#     "output_dir"    : "outputs",
#     "eff_ckpt"      : "outputs/best_efficientnet.pth",
#     "res_ckpt"      : "outputs/best_resnet.pth",
#     "predictions_path": "outputs/ensemble_predictions.npz",

#     # ── Misc ─────────────────────────────────────────────────────────────────
#     "seed"          : 42,
#     "use_tta"       : True,
#     "use_sampler"   : True,      # WeightedRandomSampler for class imbalance
# }
# # ════════════════════════════════════════════════════════════════════════════


# def main():
#     print("\n" + "█" * 65)
#     print("  GRAVITATIONAL LENS CLASSIFICATION  |  Kaggle-Grade Pipeline")
#     print("█" * 65 + "\n")

#     # ── Setup ──────────────────────────────────────────────────────────────
#     seed_everything(CONFIG["seed"])
#     device = get_device()
#     os.makedirs(CONFIG["output_dir"], exist_ok=True)
#     save_config(CONFIG, os.path.join(CONFIG["output_dir"], "run_config.json"))

#     train_dir = os.path.join(CONFIG["dataset_root"], CONFIG["train_subdir"])
#     val_dir   = os.path.join(CONFIG["dataset_root"], CONFIG["val_subdir"])

#     # ── Data ──────────────────────────────────────────────────────────────
#     print("\n[Step 1/5] Building DataLoaders …")
#     train_loader, val_loader, train_ds, val_ds = build_dataloaders(
#         train_dir   = train_dir,
#         val_dir     = val_dir,
#         img_size    = CONFIG["img_size"],
#         batch_size  = CONFIG["batch_size"],
#         num_workers = CONFIG["num_workers"],
#         use_sampler = CONFIG["use_sampler"],
#     )

#     class_weights = train_ds.get_class_weights()
#     print(f"[Data] Class weights: { {IDX_TO_LABEL[i]: f'{w:.3f}' for i, w in enumerate(class_weights)} }")

#     # ── Build Models ──────────────────────────────────────────────────────
#     print("\n[Step 2/5] Building Models …")
#     eff_model, res_model = build_models(
#         num_classes  = NUM_CLASSES,
#         dropout_eff  = CONFIG["dropout_eff"],
#         dropout_res  = CONFIG["dropout_res"],
#         pretrained   = CONFIG["pretrained"],
#         device       = device,
#     )

#     # ── Train EfficientNet-B4 ─────────────────────────────────────────────
#     print("\n[Step 3/5] Training EfficientNet-B4 …")
#     eff_results = train_model(
#         model           = eff_model,
#         train_loader    = train_loader,
#         val_loader      = val_loader,
#         device          = device,
#         num_classes     = NUM_CLASSES,
#         epochs          = CONFIG["epochs"],
#         lr              = CONFIG["lr"],
#         weight_decay    = CONFIG["weight_decay"],
#         clip_grad       = CONFIG["clip_grad"],
#         label_smoothing = CONFIG["label_smoothing"],
#         use_focal       = CONFIG["use_focal"],
#         class_weights   = class_weights,
#         patience        = CONFIG["patience"],
#         checkpoint_path = CONFIG["eff_ckpt"],
#         log_path        = os.path.join(CONFIG["output_dir"], "eff_training_log.csv"),
#         warmup_epochs   = CONFIG["warmup_epochs"],
#         model_name      = "EfficientNet-B4",
#     )

#     # ── Train ResNet-50 ───────────────────────────────────────────────────
#     print("\n[Step 3b/5] Training ResNet-50 …")
#     res_results = train_model(
#         model           = res_model,
#         train_loader    = train_loader,
#         val_loader      = val_loader,
#         device          = device,
#         num_classes     = NUM_CLASSES,
#         epochs          = CONFIG["epochs"],
#         lr              = CONFIG["lr"],
#         weight_decay    = CONFIG["weight_decay"],
#         clip_grad       = CONFIG["clip_grad"],
#         label_smoothing = CONFIG["label_smoothing"],
#         use_focal       = CONFIG["use_focal"],
#         class_weights   = class_weights,
#         patience        = CONFIG["patience"],
#         checkpoint_path = CONFIG["res_ckpt"],
#         log_path        = os.path.join(CONFIG["output_dir"], "res_training_log.csv"),
#         warmup_epochs   = CONFIG["warmup_epochs"],
#         model_name      = "ResNet-50",
#     )

#     # ── Load Best Checkpoints ─────────────────────────────────────────────
#     print("\n[Step 4/5] Loading best checkpoints …")
#     eff_ckpt = torch.load(CONFIG["eff_ckpt"], map_location=device)
#     eff_model.load_state_dict(eff_ckpt["model_state"])
#     print(f"  EfficientNet best AUC (val): {eff_ckpt['best_auc']:.4f}")

#     res_ckpt = torch.load(CONFIG["res_ckpt"], map_location=device)
#     res_model.load_state_dict(res_ckpt["model_state"])
#     print(f"  ResNet-50 best AUC (val):    {res_ckpt['best_auc']:.4f}")

#     # ── Individual model evaluation ───────────────────────────────────────
#     print("\n[Eval] EfficientNet-B4 standalone …")
#     eff_probs, labels = predict(eff_model, val_loader, device)
#     full_evaluation(eff_probs, labels,
#                     save_dir=CONFIG["output_dir"], prefix="efficientnet")

#     print("\n[Eval] ResNet-50 standalone …")
#     res_probs, labels = predict(res_model, val_loader, device)
#     full_evaluation(res_probs, labels,
#                     save_dir=CONFIG["output_dir"], prefix="resnet")

#     # ── TTA on both models ────────────────────────────────────────────────
#     if CONFIG["use_tta"]:
#         print("\n[TTA] Running Test-Time Augmentation on Validation Set …")
#         print("  TTA — EfficientNet-B4")
#         # Create a fresh dataset for TTA (transform will be swapped inside)
#         val_ds_tta_eff = LensDataset(val_dir, transform=None)
#         eff_probs_tta, labels_tta = predict_tta(
#             eff_model, val_ds_tta_eff, device,
#             img_size=CONFIG["img_size"],
#             batch_size=CONFIG["batch_size"],
#             num_workers=CONFIG["num_workers"],
#         )

#         print("  TTA — ResNet-50")
#         val_ds_tta_res = LensDataset(val_dir, transform=None)
#         res_probs_tta, _ = predict_tta(
#             res_model, val_ds_tta_res, device,
#             img_size=CONFIG["img_size"],
#             batch_size=CONFIG["batch_size"],
#             num_workers=CONFIG["num_workers"],
#         )

#         labels = labels_tta

#         eff_macro_tta, _ = compute_auc(eff_probs_tta, labels)
#         res_macro_tta, _ = compute_auc(res_probs_tta, labels)
#         print(f"\n  TTA AUC — EfficientNet: {eff_macro_tta:.4f}")
#         print(f"  TTA AUC — ResNet-50:    {res_macro_tta:.4f}")

#         probs_for_ensemble = [eff_probs_tta, res_probs_tta]
#     else:
#         probs_for_ensemble = [eff_probs, res_probs]

#     # ── Ensemble ──────────────────────────────────────────────────────────
#     print("\n[Step 5/5] Ensemble predictions …")
#     ensemble_probs = ensemble_predict(
#         probs_for_ensemble,
#         weights=CONFIG["ensemble_weights"],
#     )

#     # ── Final evaluation ──────────────────────────────────────────────────
#     final_metrics = full_evaluation(
#         ensemble_probs, labels,
#         save_dir=CONFIG["output_dir"],
#         prefix="ensemble",
#     )

#     # ── Save probabilities ────────────────────────────────────────────────
#     save_predictions(
#         ensemble_probs, labels,
#         path        = CONFIG["predictions_path"],
#         class_names = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)],
#     )

#     # ── Summary ───────────────────────────────────────────────────────────
#     print("\n" + "█" * 65)
#     print("  FINAL RESULTS")
#     print("─" * 65)
#     print(f"  EfficientNet-B4  Best Val AUC : {eff_results['best_auc']:.4f}")
#     print(f"  ResNet-50        Best Val AUC : {res_results['best_auc']:.4f}")
#     print(f"  Ensemble         Final AUC    : {final_metrics['macro_auc']:.4f}  ← PRIMARY METRIC")
#     print(f"  Ensemble         Accuracy     : {final_metrics['accuracy']*100:.2f}%")
#     print("\n  Per-class AUC:")
#     for cls, auc_v in final_metrics["per_class_auc"].items():
#         print(f"    {cls:<22}: {auc_v:.4f}")
#     print("\n  Outputs saved to:", os.path.abspath(CONFIG["output_dir"]))
#     print("█" * 65 + "\n")


# if __name__ == "__main__":
#     # Windows multiprocessing guard
#     import multiprocessing
#     multiprocessing.freeze_support()
#     main()




#SIMPLIFIED VERSION AS ACCORDING TO MY SITUATION

from itertools import islice
import os
import torch
import torch.nn as nn
import torch.optim as optim

from utils import seed_everything, get_device
from dataset import build_dataloaders, NUM_CLASSES

# ─────────────────────────────────────────────
# SIMPLE CNN MODEL
# ─────────────────────────────────────────────
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(SimpleCNN, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
    nn.Flatten(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, num_classes)
)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x) 
        x = self.fc(x)
        return x


# ─────────────────────────────────────────────
# CONFIG (SUPER LIGHT)
# ─────────────────────────────────────────────
CONFIG = {
    "dataset_root": r"C:\Users\piyush kumar\Downloads\dataset_extracted\dataset",
    "batch_size": 8,
    "epochs": 1,
    "lr": 1e-3,
    "img_size": 224,
}


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def main():
    print("\n=== SIMPLE CNN TRAINING (FAST MODE) ===\n")

    seed_everything(42)
    device = get_device()

    train_dir = os.path.join(CONFIG["dataset_root"], "train")
    val_dir = os.path.join(CONFIG["dataset_root"], "val")

    train_loader, val_loader, _, _ = build_dataloaders(
        train_dir=train_dir,
        val_dir=val_dir,
        img_size=CONFIG["img_size"],
        batch_size=CONFIG["batch_size"],
        num_workers=0,
        use_sampler=False,
    )

    # 🔥 LIMIT DATA (VERY IMPORTANT)
    from itertools import islice
    train_loader = list(islice(train_loader, 50))
    val_loader = list(islice(val_loader, 20))

    model = SimpleCNN(NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])

    for epoch in range(CONFIG["epochs"]):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        acc = evaluate(model, val_loader, device)

        print(f"Epoch {epoch+1} | Loss: {loss:.4f} | Val Acc: {acc:.4f}")

    print("\n✅ Training completed successfully!")
    torch.save(model.state_dict(), "outputs/model.pth")
print("✅ Model saved to outputs/model.pth")

if __name__ == "__main__":
    main()