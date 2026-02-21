from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

import albumentations as A
from albumentations.pytorch import ToTensorV2


def _image_compression_transform(jpeg_prob: float) -> A.BasicTransform:
    """Support both Albumentations v1 and v2 ImageCompression argument names."""
    try:
        return A.ImageCompression(quality_range=(55, 95), p=jpeg_prob)
    except TypeError:
        return A.ImageCompression(quality_lower=55, quality_upper=95, p=jpeg_prob)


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
        A.HorizontalFlip(p=float(aug_cfg.get("hflip_prob", 0.15))),
        A.RandomBrightnessContrast(
            p=float(aug_cfg.get("brightness_contrast_prob", 0.35)),
            brightness_limit=aug_cfg.get("brightness_contrast", 0.08),
            contrast_limit=aug_cfg.get("brightness_contrast", 0.08),
        ),
        A.HueSaturationValue(
            p=float(aug_cfg.get("hue_saturation_prob", 0.2)),
            hue_shift_limit=int(aug_cfg.get("hue_saturation", 0.08) * 180),
            sat_shift_limit=int(aug_cfg.get("hue_saturation", 0.08) * 255),
            val_shift_limit=int(aug_cfg.get("hue_saturation", 0.08) * 255),
        ),
        A.OneOf([A.MotionBlur(p=1.0), A.GaussianBlur(p=1.0)], p=float(aug_cfg.get("blur_prob", 0.08))),
        A.Perspective(scale=(0.01, 0.03), keep_size=True, p=float(aug_cfg.get("perspective_prob", 0.06))),
        _image_compression_transform(float(aug_cfg.get("jpeg_prob", 0.06))),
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


def _remap_samples_to_class_to_idx(
    samples: List[Tuple[str, int]],
    class_to_idx: Dict[str, int],
) -> List[Tuple[str, int]]:
    remapped: List[Tuple[str, int]] = []
    unknown_classes: set[str] = set()
    for path, _ in samples:
        class_name = Path(path).parent.name
        if class_name not in class_to_idx:
            unknown_classes.add(class_name)
            continue
        remapped.append((path, int(class_to_idx[class_name])))
    if unknown_classes:
        unknown = ", ".join(sorted(unknown_classes))
        raise ValueError(f"Found classes not present in training mapping: {unknown}")
    return remapped


def _align_dataset_to_class_mapping(dataset: AlbumentationsWrapper, class_to_idx: Dict[str, int]) -> None:
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    dataset.class_to_idx = dict(class_to_idx)
    dataset.classes = classes
    dataset.samples = _remap_samples_to_class_to_idx(dataset.samples, dataset.class_to_idx)
    dataset.targets = [t for _, t in dataset.samples]
    if hasattr(dataset, "imgs"):
        dataset.imgs = list(dataset.samples)


def _subset_dataset_by_indices(dataset: AlbumentationsWrapper, indices: np.ndarray) -> None:
    idx_list = [int(i) for i in indices.tolist()]
    dataset.samples = [dataset.samples[i] for i in idx_list]
    dataset.targets = [t for _, t in dataset.samples]
    if hasattr(dataset, "imgs"):
        dataset.imgs = list(dataset.samples)


def _cap_class_in_training_dataset(
    dataset: AlbumentationsWrapper,
    class_to_idx: Dict[str, int],
    class_name: str,
    max_samples: int,
    seed: int = 42,
) -> None:
    if max_samples <= 0:
        return
    class_idx = class_to_idx.get(class_name)
    if class_idx is None:
        return

    target_indices = [i for i, (_, t) in enumerate(dataset.samples) if int(t) == int(class_idx)]
    if len(target_indices) <= max_samples:
        return

    rng = np.random.default_rng(seed)
    keep_target_indices = set(rng.choice(target_indices, size=max_samples, replace=False).tolist())
    kept = []
    for i, item in enumerate(dataset.samples):
        _, target = item
        if int(target) != int(class_idx) or i in keep_target_indices:
            kept.append(item)
    dataset.samples = kept
    dataset.targets = [t for _, t in dataset.samples]
    if hasattr(dataset, "imgs"):
        dataset.imgs = list(dataset.samples)


def _stratified_three_way_split(
    targets: List[int],
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets_arr = np.asarray(targets, dtype=int)
    rng = np.random.default_rng(seed)
    classes = np.unique(targets_arr)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for cls in classes:
        cls_indices = np.where(targets_arr == cls)[0]
        rng.shuffle(cls_indices)
        n_cls = len(cls_indices)
        n_val = int(np.floor(n_cls * val_ratio))
        n_test = int(np.floor(n_cls * test_ratio))
        if n_val + n_test >= n_cls and n_cls > 0:
            n_test = max(0, n_cls - n_val - 1)
        val_cls = cls_indices[:n_val]
        test_cls = cls_indices[n_val:n_val + n_test]
        train_cls = cls_indices[n_val + n_test:]

        val_idx.extend(val_cls.tolist())
        test_idx.extend(test_cls.tolist())
        train_idx.extend(train_cls.tolist())

    return (
        np.asarray(train_idx, dtype=int),
        np.asarray(val_idx, dtype=int),
        np.asarray(test_idx, dtype=int),
    )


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
    if "data" in cfg:
        dcfg = cfg["data"]
        tcfg = cfg.get("train", {})
        seed = int(cfg.get("seed", 42))
    else:
        dcfg = cfg
        tcfg = {}
        seed = int(cfg.get("seed", 42))

    root = Path(dcfg["root"])
    mode = dcfg["mode"]
    image_size = _resolve_image_size(dcfg["image_size"])
    num_workers = int(dcfg["num_workers"])
    bs = int(dcfg["batch_size"])
    vbs = int(dcfg.get("val_batch_size", bs))
    aug_cfg = dcfg.get("augment", {})
    augment_enabled = bool(aug_cfg.get("enabled", True))
    train_tfms = build_train_tfms(image_size, aug_cfg) if augment_enabled else build_val_tfms(image_size)

    if mode == "pre_split":
        train_root = root / dcfg.get("train_dir", "train")
        val_root = root / dcfg.get("val_dir", "val")
        train_ds = AlbumentationsWrapper(train_root, train_tfms)
        val_ds = AlbumentationsWrapper(val_root, build_val_tfms(image_size))
        _align_dataset_to_class_mapping(val_ds, train_ds.class_to_idx)
        meta = {"classes": train_ds.classes, "class_to_idx": train_ds.class_to_idx, "num_classes": len(train_ds.classes)}
    elif mode == "auto_split":
        all_root = root / dcfg.get("all_dir", "all")
        base_ds = ImageFolder(str(all_root))
        val_ratio = float(dcfg["split"]["val_ratio"])
        test_ratio = float(dcfg["split"].get("test_ratio", 0.0))
        if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and (val_ratio + test_ratio) < 1.0):
            raise ValueError("Invalid auto_split ratios: require 0 <= val_ratio,test_ratio < 1 and val_ratio+test_ratio < 1")
        train_idx, val_idx, test_idx = _stratified_three_way_split(
            targets=list(base_ds.targets),
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

        train_ds = AlbumentationsWrapper(all_root, train_tfms)
        val_ds = AlbumentationsWrapper(all_root, build_val_tfms(image_size))
        _subset_dataset_by_indices(train_ds, train_idx)
        _subset_dataset_by_indices(val_ds, val_idx)

        meta = {"classes": base_ds.classes, "class_to_idx": base_ds.class_to_idx, "num_classes": len(base_ds.classes)}
        if len(test_idx) > 0:
            meta["auto_split_test_count"] = int(len(test_idx))
    else:
        raise ValueError(f"Unknown data.mode: {mode}")

    balance_cfg = dcfg.get("balance", {})
    unknown_class_name = str(balance_cfg.get("unknown_class_name", "UNKNOWN"))
    max_unknown_train_samples = balance_cfg.get("max_unknown_train_samples", None)
    if max_unknown_train_samples is not None:
        _cap_class_in_training_dataset(
            train_ds,
            train_ds.class_to_idx,
            class_name=unknown_class_name,
            max_samples=int(max_unknown_train_samples),
            seed=seed,
        )

    use_weighted_sampler = bool(
        tcfg.get("use_weighted_sampler", dcfg.get("use_weighted_sampler", True))
    )
    sampler = make_weighted_sampler(train_ds) if use_weighted_sampler else None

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
