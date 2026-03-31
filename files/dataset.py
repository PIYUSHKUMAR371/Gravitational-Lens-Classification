"""
dataset.py
----------
Competition-grade Dataset and DataLoader factory.
"""

import os
import numpy as np
from PIL import Image
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T


FOLDER_TO_IDX = {"no": 0, "sphere": 1, "vort": 2}
IDX_TO_LABEL  = {0: "No Substructure", 1: "Subhalo", 2: "Vortex"}
NUM_CLASSES    = 3

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class AddGaussianNoise:
    def __init__(self, mean=0.0, std=0.02):
        self.mean = mean
        self.std  = std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.std + self.mean
        return torch.clamp(tensor + noise, 0.0, 1.0)

    def __repr__(self):
        return f"AddGaussianNoise(mean={self.mean}, std={self.std})"


def get_train_transforms(img_size=224):
    return T.Compose([
        # T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        # T.RandomHorizontalFlip(p=0.5),
        # T.RandomVerticalFlip(p=0.5),
        # T.RandomRotation(degrees=15),
        # T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        # T.RandomGrayscale(p=0.05),
        # T.ToTensor(),
        # AddGaussianNoise(mean=0.0, std=0.015),
        # T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),

        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(img_size=224):
    return T.Compose([
        T.Resize(int(img_size * 1.14)),
        # T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_tta_transforms(img_size=224):
    base = [T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size)]
    tta_list = []
    for hflip in [False, True]:
        for vflip in [False, True]:
            ops = list(base)
            if hflip:
                ops.append(T.RandomHorizontalFlip(p=1.0))
            if vflip:
                ops.append(T.RandomVerticalFlip(p=1.0))
            ops += [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
            tta_list.append(T.Compose(ops))
    return tta_list


class LensDataset(Dataset):

    VALID_EXTS = {".jpg", ".jpeg", ".png", ".npy", ".tiff", ".tif"}

    def __init__(self, root, transform=None):
        self.root      = root
        self.transform = transform
        self.samples   = []

        for folder, idx in FOLDER_TO_IDX.items():
            folder_path = os.path.join(root, folder)
            if not os.path.isdir(folder_path):
                print(f"[WARNING] Missing folder: {folder_path}")
                continue
            for fname in sorted(os.listdir(folder_path)):
                if fname.startswith("."):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if ext not in self.VALID_EXTS:
                    continue
                self.samples.append((os.path.join(folder_path, fname), idx))

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid images found under: {root}")

        counts = Counter(lbl for _, lbl in self.samples)
        print(f"[Dataset] {root}  |  total={len(self.samples)}  "
              f"| per-class: { {IDX_TO_LABEL[k]: v for k, v in sorted(counts.items())} }")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        ext = os.path.splitext(path)[1].lower()

        if ext == ".npy":
            arr = np.load(path).astype(np.float32)
            arr = arr.squeeze()

            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = arr.transpose(1, 2, 0)

            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]

            arr_min, arr_max = arr.min(), arr.max()
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            arr = arr.astype(np.uint8)

            image = Image.fromarray(arr, mode="L").convert("RGB")

        else:
            image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_weights(self):
        counts  = Counter(lbl for _, lbl in self.samples)
        total   = len(self.samples)
        weights = torch.zeros(NUM_CLASSES)
        for cls, cnt in counts.items():
            weights[cls] = total / (NUM_CLASSES * cnt)
        return weights

    def get_sampler(self):
        counts  = Counter(lbl for _, lbl in self.samples)
        total   = len(self.samples)
        cls_w   = {c: total / (NUM_CLASSES * cnt) for c, cnt in counts.items()}
        sample_weights = [cls_w[lbl] for _, lbl in self.samples]
        return WeightedRandomSampler(
            weights     = sample_weights,
            num_samples = len(sample_weights),
            replacement = True,
        )


def build_dataloaders(train_dir, val_dir, img_size=224, batch_size=32,
                      num_workers=0, use_sampler=True):
    train_ds = LensDataset(train_dir, transform=get_train_transforms(img_size))
    val_ds   = LensDataset(val_dir,   transform=get_val_transforms(img_size))

    sampler = train_ds.get_sampler() if use_sampler else None
    shuffle = not use_sampler

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        sampler     = sampler,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = False,
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size * 2,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = False,
    )
    return train_loader, val_loader, train_ds, val_ds