"""
utils.py
--------
Utility functions: reproducibility, checkpointing, AUC metrics, logging.
"""

import os
import random
import time
import json
import numpy as np
import torch


# ── Reproducibility ────────────────────────────────────────────────────────
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False   # set True for speed if not needed
    print(f"[Seed] All seeds set to {seed}")


def enable_cudnn_benchmark():
    """Trade determinism for speed — use after seed_everything in production."""
    torch.backends.cudnn.benchmark     = True
    torch.backends.cudnn.deterministic = False


# ── Device ────────────────────────────────────────────────────────────────
def get_device(verbose: bool = True) -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            gpu = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"[Device] GPU detected: {gpu}  |  VRAM: {mem:.1f} GB")
    else:
        device = torch.device("cpu")
        if verbose:
            print("[Device] No GPU found → running on CPU (will be slow).")
    return device


# ── Checkpoint helpers ────────────────────────────────────────────────────
def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(state, path)
    print(f"[Checkpoint] Saved → {path}")


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer = None,
                    device: torch.device = None) -> dict:
    ckpt = torch.load(path, map_location=device or "cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    print(f"[Checkpoint] Loaded ← {path}  (epoch={ckpt.get('epoch')}, "
          f"best_auc={ckpt.get('best_auc', 'N/A'):.4f})")
    return ckpt


# ── AverageMeter ──────────────────────────────────────────────────────────
class AverageMeter:
    """Tracks a running mean (e.g. for loss, accuracy)."""
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0

    def __repr__(self):
        return f"{self.name}: {self.avg:.4f}"


# ── Early Stopping ────────────────────────────────────────────────────────
class EarlyStopping:
    """Stop training when the monitored metric stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4,
                 mode: str = "max"):
        assert mode in ("min", "max")
        self.patience   = patience
        self.min_delta  = min_delta
        self.mode       = mode
        self.best       = None
        self.counter    = 0
        self.should_stop = False

    def __call__(self, metric: float) -> bool:
        if self.best is None:
            self.best = metric
            return False

        improved = (metric > self.best + self.min_delta) if self.mode == "max" \
                   else (metric < self.best - self.min_delta)

        if improved:
            self.best    = metric
            self.counter = 0
        else:
            self.counter += 1
            print(f"[EarlyStopping] No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                print("[EarlyStopping] Triggered — stopping training.")
                self.should_stop = True
        return self.should_stop


# ── Simple CSV logger ─────────────────────────────────────────────────────
class CSVLogger:
    def __init__(self, path: str, fieldnames: list[str]):
        self.path       = path
        self.fieldnames = fieldnames
        # Write header
        with open(path, "w") as f:
            f.write(",".join(fieldnames) + "\n")

    def log(self, values: dict):
        row = ",".join(str(values.get(k, "")) for k in self.fieldnames)
        with open(self.path, "a") as f:
            f.write(row + "\n")


# ── Timer context manager ─────────────────────────────────────────────────
class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start

    def __str__(self):
        return f"{self.elapsed:.2f}s"


# ── Save predictions ──────────────────────────────────────────────────────
def save_predictions(probs: np.ndarray, labels: np.ndarray, path: str,
                     class_names: list[str]):
    """Save probability matrix + true labels to a .npz file."""
    np.savez(path, probs=probs, labels=labels, class_names=np.array(class_names))
    print(f"[Predictions] Saved → {path}  (shape={probs.shape})")


def load_predictions(path: str) -> tuple[np.ndarray, np.ndarray, list]:
    data = np.load(path, allow_pickle=True)
    return data["probs"], data["labels"], list(data["class_names"])


# ── Config saver ─────────────────────────────────────────────────────────
def save_config(cfg: dict, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    print(f"[Config] Saved → {path}")
