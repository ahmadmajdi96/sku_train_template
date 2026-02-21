from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, top_k_accuracy_score
from torch.utils.data import DataLoader

from .data import AlbumentationsWrapper, build_val_tfms
from .model import LitClassifier
from .utils import load_yaml


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> LitClassifier:
    ckpt = torch.load(ckpt_path, map_location=device)
    hparams = ckpt["hyper_parameters"]
    model = LitClassifier(**hparams)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def run_eval(
    cfg_path: str,
    ckpt_path: str,
    split: str,
    out_path: str | None,
    reject_threshold: float | None = None,
) -> dict:
    cfg = load_yaml(cfg_path)
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    split_dir = dcfg.get(f"{split}_dir", split)
    ds_root = root / split_dir
    if not ds_root.exists():
        raise FileNotFoundError(f"Split directory not found: {ds_root}")

    image_size = dcfg["image_size"]
    tfms = build_val_tfms(image_size)
    ds = AlbumentationsWrapper(ds_root, tfms)

    # Ensure eval labels follow the same class mapping used during training.
    out_dir = (Path(cfg["logging"]["out_dir"])).resolve()
    classes_path = out_dir / "exp" / "classes.json"
    if classes_path.exists():
        with classes_path.open("r", encoding="utf-8") as f:
            classes_meta = json.load(f)
        class_to_idx = classes_meta.get("class_to_idx", {})
        if isinstance(class_to_idx, dict) and class_to_idx:
            remapped = []
            unknown = set()
            for path, _ in ds.samples:
                class_name = Path(path).parent.name
                if class_name not in class_to_idx:
                    unknown.add(class_name)
                    continue
                remapped.append((path, int(class_to_idx[class_name])))
            if unknown:
                names = ", ".join(sorted(unknown))
                raise ValueError(f"Eval split has classes not in training mapping: {names}")
            ds.class_to_idx = {str(k): int(v) for k, v in class_to_idx.items()}
            ds.classes = [k for k, _ in sorted(ds.class_to_idx.items(), key=lambda kv: kv[1])]
            ds.samples = remapped
            ds.targets = [t for _, t in ds.samples]
            if hasattr(ds, "imgs"):
                ds.imgs = list(ds.samples)

    loader = DataLoader(
        ds,
        batch_size=int(dcfg.get("val_batch_size", dcfg.get("batch_size", 64))),
        shuffle=False,
        num_workers=int(dcfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(int(dcfg.get("num_workers", 0)) > 0),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(ckpt_path, device=device)

    all_logits = []
    all_targets = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).detach().cpu()
        all_logits.append(logits)
        all_targets.append(y)

    logits = torch.cat(all_logits, dim=0)
    y_true = torch.cat(all_targets, dim=0).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    y_pred_closed = probs.argmax(axis=1)
    max_conf = probs.max(axis=1)

    if reject_threshold is None:
        conf_cfg = cfg.get("inference", {})
        value = conf_cfg.get("reject_threshold", None) if isinstance(conf_cfg, dict) else None
        reject_threshold = float(value) if value is not None else None
    if reject_threshold is not None and not (0.0 < float(reject_threshold) <= 1.0):
        raise ValueError("reject_threshold must be in (0, 1].")

    if reject_threshold is not None:
        threshold = float(reject_threshold)
        y_pred = np.where(max_conf >= threshold, y_pred_closed, -1)
    else:
        threshold = None
        y_pred = y_pred_closed

    k = min(5, probs.shape[1])
    rejected_count = int(np.sum(y_pred == -1))
    metrics = {
        "split": split,
        "num_samples": int(len(ds)),
        "num_classes": int(len(ds.classes)),
        "reject_threshold": threshold,
        "rejected_count": rejected_count,
        "rejected_rate": float(rejected_count / max(1, len(ds))),
        "top1_closed_set": float(np.mean(y_pred_closed == y_true)),
        "top1": float(np.mean(y_pred == y_true)),
        "top5": float(top_k_accuracy_score(y_true, probs, k=k, labels=list(range(probs.shape[1])))),
        "f1_macro": float(f1_score(y_true, y_pred_closed, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred_closed, average="weighted")),
        "classification_report": classification_report(
            y_true,
            y_pred_closed,
            labels=list(range(len(ds.classes))),
            target_names=ds.classes,
            output_dict=True,
            zero_division=0,
        ),
    }

    if out_path:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved report to: {out_file}")

    print(
        f"{split} metrics | top1={metrics['top1']:.4f} top1_closed={metrics['top1_closed_set']:.4f} "
        f"top5={metrics['top5']:.4f} reject_rate={metrics['rejected_rate']:.4f} "
        f"f1_macro={metrics['f1_macro']:.4f} f1_weighted={metrics['f1_weighted']:.4f}"
    )
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/train.yaml")
    p.add_argument("--ckpt", required=True, help="Path to Lightning checkpoint")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--out", type=str, default="runs/exp/eval_test.json")
    p.add_argument(
        "--reject-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold in (0,1]. Below this, prediction is rejected.",
    )
    args = p.parse_args()
    run_eval(args.config, args.ckpt, args.split, args.out, args.reject_threshold)


if __name__ == "__main__":
    main()
