"""Torch dataset over the crop manifest, with letterbox resizing.

Letterbox (resize longest side, pad to square) instead of a centre crop because billfish
and tunas have very different aspect ratios; a square crop would cut off bills and tails,
which are the most diagnostic parts.
"""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Letterbox:
    def __init__(self, size: int, fill=(124, 116, 104)):
        self.size, self.fill = size, fill

    def __call__(self, img: Image.Image) -> Image.Image:
        s = self.size / max(img.size)
        w, h = max(1, round(img.width * s)), max(1, round(img.height * s))
        img = img.resize((w, h), Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(img, ((self.size - w) // 2, (self.size - h) // 2))
        return canvas


def build_transforms(img_size: int, train: bool):
    """Mild augmentation only. Brightness, blur, rotation, clutter and JPEG are the Phase 4
    test factors, so training does NOT augment them strongly; otherwise the robustness study
    would partly measure our augmentation choices."""
    ops = [Letterbox(img_size)]
    if train:
        ops += [T.RandomHorizontalFlip(),
                T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)]
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


def load_manifest(cfg: dict, splits=None) -> pd.DataFrame:
    """Manifest rows whose crop exists on disk (a few may have failed to download)."""
    man = pd.read_csv(cfg["paths"]["manifest"])
    man["path"] = cfg["paths"]["crops_dir"] + "/" + man["crop_id"] + ".jpg"
    if splits is not None:
        man = man[man["split"].isin(splits)]
    exists = man["path"].map(os.path.exists)
    if (~exists).any():
        print(f"Note: {int((~exists).sum())} manifest crops missing on disk, skipped.")
    return man[exists].reset_index(drop=True)


class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.labels[i], i
