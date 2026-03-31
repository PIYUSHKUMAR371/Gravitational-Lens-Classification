"""
model.py
--------
EfficientNet-B4 and ResNet-50 models with custom heads + Ensemble wrapper.
Uses torchvision's pretrained weights (no timm dependency required, but
timm is used as optional upgrade path).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from dataset import NUM_CLASSES


# ── Squeeze-Excitation attention block (bonus, used in head) ──────────────
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.SiLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


# ── Custom classifier head ─────────────────────────────────────────────────
def _make_head(in_features: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(),
        nn.Dropout(p=dropout),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.SiLU(),
        nn.Dropout(p=dropout * 0.5),
        nn.Linear(256, num_classes),
    )


# ── EfficientNet-B4 wrapper ────────────────────────────────────────────────
class EfficientNetB4(nn.Module):
    """
    Pretrained EfficientNet-B4 with custom head.
    GeM pooling replaces average pooling for richer representations.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.45,
                 pretrained: bool = True):
        super().__init__()
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b4(weights=weights)

        # Remove original classifier; keep feature extractor
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone   = backbone
        self.pool       = nn.AdaptiveAvgPool2d(1)   # replaced by forward logic
        self.head       = _make_head(in_features, num_classes, dropout)
        self.dropout    = dropout
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # EfficientNet returns features after avg-pool; shape (B, C)
        features = self.backbone(x)          # (B, in_features)
        return self.head(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return embeddings before classification head."""
        return self.backbone(x)


# ── ResNet-50 wrapper ──────────────────────────────────────────────────────
class ResNet50(nn.Module):
    """
    Pretrained ResNet-50 with custom head and GeM-style pooling.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4,
                 pretrained: bool = True):
        super().__init__()
        weights   = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone  = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone    = backbone
        self.head        = _make_head(in_features, num_classes, dropout)
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)          # (B, in_features)
        return self.head(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ── Focal Loss ─────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss: down-weights easy examples.
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 1.0,
                 weight: torch.Tensor = None, reduction: str = "mean",
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma           = gamma
        self.alpha           = alpha
        self.weight          = weight
        self.reduction       = reduction
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets,
            weight          = self.weight,
            reduction       = "none",
            label_smoothing = self.label_smoothing,
        )
        pt = torch.exp(-ce)
        focal = self.alpha * (1 - pt) ** self.gamma * ce
        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal


# ── Ensemble model ─────────────────────────────────────────────────────────
class EnsembleModel(nn.Module):
    """
    Weighted soft-voting ensemble.
    Weights default to [0.6, 0.4] (EfficientNet outperforms ResNet typically).
    """

    def __init__(self, efficientnet: EfficientNetB4, resnet: ResNet50,
                 weights: list[float] = None):
        super().__init__()
        self.efficientnet = efficientnet
        self.resnet       = resnet
        # Learnable mixture weights (softmax-normalised in forward)
        w = weights if weights is not None else [0.6, 0.4]
        self.register_buffer("mix_weights", torch.tensor(w, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits_eff = self.efficientnet(x)         # (B, C)
        logits_res = self.resnet(x)               # (B, C)

        prob_eff   = torch.softmax(logits_eff, dim=1)
        prob_res   = torch.softmax(logits_res, dim=1)

        w = torch.softmax(self.mix_weights, dim=0)
        return w[0] * prob_eff + w[1] * prob_res  # averaged probabilities

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(x)


# ── Helper: freeze / unfreeze backbone ────────────────────────────────────
def set_backbone_trainable(model: nn.Module, trainable: bool, layers_from: int = 0):
    """
    Freeze or unfreeze backbone parameters for staged fine-tuning.
    layers_from: unfreeze only the last N children (0 = all).
    """
    children = list(model.backbone.children())
    if layers_from > 0:
        freeze_children = children[:-layers_from]
        unfreeze_children = children[-layers_from:]
    else:
        freeze_children   = [] if trainable else children
        unfreeze_children = children if trainable else []

    for child in freeze_children:
        for p in child.parameters():
            p.requires_grad = False
    for child in unfreeze_children:
        for p in child.parameters():
            p.requires_grad = trainable


def count_parameters(model: nn.Module) -> int:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total:,}  |  Trainable: {trainable:,}")
    return trainable


# ── Factory ────────────────────────────────────────────────────────────────
def build_models(
    num_classes: int = NUM_CLASSES,
    dropout_eff : float = 0.45,
    dropout_res : float = 0.40,
    pretrained  : bool  = True,
    device      : torch.device = None,
) -> tuple[EfficientNetB4, ResNet50]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff = EfficientNetB4(num_classes, dropout_eff, pretrained).to(device)
    res = ResNet50(num_classes, dropout_res, pretrained).to(device)

    print("\n── EfficientNet-B4 ──")
    count_parameters(eff)
    print("\n── ResNet-50 ──")
    count_parameters(res)

    return eff, res
