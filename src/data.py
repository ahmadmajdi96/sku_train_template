from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

import albumentations as A
from albumentations.pytorch import ToTensorV2


def _resolve_image_size(value: object) -> tuple[int, int]:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"image_size must be an int or pair [h, w], got length {len(value)}")
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


def build_train_tfms(image_size: int | tuple[int, int], aug_cfg: dict) -> A.Compose:
    height, width = _resolve_image_size(image_size)
    max_size = max(height, width)
    return A.Compose([
        A.LongestMaxSize(max_size=max_size),
        A.PadIfNeeded(min_height=height, min_width=width, border_mode=0),
        A.RandomResizedCrop(size=(height, width), scale=(0.75, 1.0), ratio=(0.9, 1.1), p=1.0),
        A.HorizontalFlip(p=0.2),
        A.RandomBrightnessContrast(
            p=0.6,
            brightness_limit=aug_cfg.get("brightness_contrast", 0.3),
            contrast_limit=aug_cfg.get("brightness_contrast", 0.3),
        ),
        A.HueSaturationValue(
            p=0.4,
            hue_shift_limit=int(aug_cfg.get("hue_saturation", 0.15) * 180),
            sat_shift_limit=int(aug_cfg.get("hue_saturation", 0.15) * 255),
            val_shift_limit=int(aug_cfg.get("hue_saturation", 0.15) * 255),
        ),
        A.OneOf([A.MotionBlur(p=1.0), A.GaussianBlur(p=1.0)], p=aug_cfg.get("blur_prob", 0.15)),
        A.Perspective(scale=(0.02, 0.06), keep_size=True, p=aug_cfg.get("perspective_prob", 0.2)),
        A.ImageCompression(quality_lower=55, quality_upper=95, p=aug_cfg.get("jpeg_prob", 0.2)),
        A.Normalize(),
        ToTensorV2(),
    ])


def build_val_tfms(image_size: int | tuple[int, int]) -> A.Compose:
    height, width = _resolve_image_size(image_size)
    max_size = max(height, width)
    return A.Compose([
        A.LongestMaxSize(max_size=max_size),
        A.PadIfNeeded(min_height=height, min_width=width, border_mode=0),
        A.CenterCrop(height, width),
        A.Normalize(),
        ToTensorV2(),
    ])


class AlbumentationsWrapper(ImageFolder):
    """ImageFolder + Albumentations transforms."""
    def __init__(self, root: str | Path, transform: A.Compose):
        super().__init__(root=str(root))
        self.albu = transform

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out = self.albu(image=img)
        return out["image"], target


def make_weighted_sampler(dataset: ImageFolder) -> WeightedRandomSampler:
    targets = [s[1] for s in dataset.samples]
    class_counts = np.bincount(targets)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[targets]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, dict]:
    root = Path(cfg["root"])
    mode = cfg["mode"]
    image_size = _resolve_image_size(cfg["image_size"])
    num_workers = int(cfg["num_workers"])
    bs = int(cfg["batch_size"])
    vbs = int(cfg.get("val_batch_size", bs))
    aug_cfg = cfg.get("augment", {})

    if mode == "pre_split":
        train_root = root / cfg.get("train_dir", "train")
        val_root = root / cfg.get("val_dir", "val")
        train_ds = AlbumentationsWrapper(train_root, build_train_tfms(image_size, aug_cfg))
        val_ds = AlbumentationsWrapper(val_root, build_val_tfms(image_size))
        meta = {"classes": train_ds.classes, "class_to_idx": train_ds.class_to_idx, "num_classes": len(train_ds.classes)}
    elif mode == "auto_split":
        all_root = root / cfg.get("all_dir", "all")
        base_ds = ImageFolder(str(all_root))
        n = len(base_ds)
        val_ratio = float(cfg["split"]["val_ratio"])
        rng = np.random.default_rng(42)
        indices = np.arange(n)
        rng.shuffle(indices)
        val_n = int(n * val_ratio)
        val_idx = indices[:val_n]
        train_idx = indices[val_n:]

        train_ds = AlbumentationsWrapper(all_root, build_train_tfms(image_size, aug_cfg))
        val_ds = AlbumentationsWrapper(all_root, build_val_tfms(image_size))

        train_ds.samples = [train_ds.samples[i] for i in train_idx]
        val_ds.samples = [val_ds.samples[i] for i in val_idx]
        train_ds.targets = [t for _, t in train_ds.samples]
        val_ds.targets = [t for _, t in val_ds.samples]

        meta = {"classes": base_ds.classes, "class_to_idx": base_ds.class_to_idx, "num_classes": len(base_ds.classes)}
    else:
        raise ValueError(f"Unknown data.mode: {mode}")

    sampler = make_weighted_sampler(train_ds) if cfg.get("use_weighted_sampler", True) else None

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=vbs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, meta
