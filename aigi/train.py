"""Training loop, data loading and scoring."""
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import list_items
from .metrics import scores_to_metrics
from .models import build_model, device, test_transform, train_transform


class ImageList(Dataset):
    """Images from (path, label) pairs, with an optional change before the transform."""

    def __init__(self, items, transform, change=None):
        self.items, self.transform, self.change = items, transform, change

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.change is not None:
            img = self.change(img, i)
        return self.transform(img), label


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(_):
    """The augmentation draws from Python's `random`, so each worker needs its own seed."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(items, transform, cfg, train=False, change=None):
    return DataLoader(ImageList(items, transform, change), batch_size=cfg["train"]["batch_size"],
                      shuffle=train, drop_last=train, num_workers=os.cpu_count(),
                      pin_memory=device() == "cuda", worker_init_fn=seed_worker)


@torch.no_grad()
def predict(model, items, cfg, change=None):
    """Labels and scores, where a score is the estimated probability of 'generated'."""
    model.eval()
    labels, scores = [], []
    for x, y in loader(items, test_transform(cfg), cfg, change=change):
        with torch.autocast("cuda", enabled=device() == "cuda"):
            out = model(x.to(device()))
        scores.append(out.float().sigmoid().flatten().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def train_run(name, run, cfg, pretrained=True):
    """Train one condition and keep the epoch with the best validation accuracy.

    Validation images get the same data version as the training images. A finished run is
    skipped, so a lost Colab session costs one run at most.
    """
    ckpt, log_path = (os.path.join(cfg["out_dir"], f"{name}{ext}") for ext in (".pth", "_log.csv"))
    if os.path.exists(ckpt) and os.path.exists(log_path):
        print(f"{name}: already trained, skipped")
        return
    seed_everything(cfg["seed"])
    items = {s: list_items(os.path.join(cfg["data_dir"], s, run["data"])) for s in ("train", "val")}
    model = build_model(cfg, pretrained).to(device())
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device() == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    batches = loader(items["train"], train_transform(cfg, run["aug"]), cfg, train=True)
    log, best = [], -1.0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        start, total, seen = time.time(), 0.0, 0
        for x, y in batches:
            x, y = x.to(device(), non_blocking=True), y.float().to(device())
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device() == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total, seen = total + loss.item() * len(y), seen + len(y)
        seconds = time.time() - start
        val = scores_to_metrics(*predict(model, items["val"], cfg))
        log.append({"run": name, "epoch": epoch, "loss": total / seen, "val_acc": val["Acc"],
                    "val_ap": val["AP"], "images_per_s": seen / seconds})
        print(f"{name} epoch {epoch}: loss {total / seen:.3f}, val acc {val['Acc']:.1f}, "
              f"{seen / seconds:.0f} img/s")
        if val["Acc"] > best:
            best = val["Acc"]
            torch.save(model.state_dict(), ckpt)
    pd.DataFrame(log).to_csv(log_path, index=False)      # written last: marks the run as finished


def load_run(name, cfg):
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(cfg["out_dir"], f"{name}.pth"), map_location="cpu"))
    return model.to(device()).eval()
