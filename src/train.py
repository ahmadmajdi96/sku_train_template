from __future__ import annotations
import json
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_info

from .utils import load_yaml, set_seed, ensure_dir
from .data import build_dataloaders
from .model import LitClassifier


def find_latest_last_checkpoint(checkpoints_dir: Path) -> Path | None:
    if not checkpoints_dir.exists():
        return None
    last_ckpts = sorted(checkpoints_dir.glob("last*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if last_ckpts:
        return last_ckpts[0]
    fallback = checkpoints_dir / "last.ckpt"
    if fallback.exists():
        return fallback
    return None


class StopOnMetricThreshold(pl.Callback):
    def __init__(self, monitor: str, threshold: float, min_epochs: int = 0):
        super().__init__()
        self.monitor = monitor
        self.threshold = float(threshold)
        self.min_epochs = max(0, int(min_epochs))

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # Ignore pre-training sanity-check validation to avoid stopping before any training.
        if trainer.sanity_checking or trainer.global_step == 0:
            return
        if (trainer.current_epoch + 1) < self.min_epochs:
            return
        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            return
        value = metrics[self.monitor]
        if isinstance(value, torch.Tensor):
            value = value.detach().float().item()
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if value >= self.threshold:
            trainer.should_stop = True
            rank_zero_info(
                f"Stopping early: {self.monitor} reached {value:.6f} >= {self.threshold:.6f}"
            )


class MinEpochEarlyStopping(EarlyStopping):
    def __init__(self, *args, min_epochs: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_epochs = max(0, int(min_epochs))

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        if (trainer.current_epoch + 1) < self.min_epochs:
            return
        super().on_validation_end(trainer, pl_module)


def pick_accelerator_and_precision(requested_precision: str) -> tuple[str, int, str]:
    # GPU if available, otherwise CPU. Also ensure precision is valid on CPU.
    if torch.cuda.is_available():
        return "gpu", 1, requested_precision
    return "cpu", 1, "32-true"


def main(cfg_path: str):
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg.get("seed", 42)))
    torch.set_float32_matmul_precision(str(cfg.get("train", {}).get("matmul_precision", "high")))

    out_dir = ensure_dir(cfg["logging"]["out_dir"])
    exp_dir = ensure_dir(out_dir / "exp")

    train_loader, val_loader, meta = build_dataloaders(cfg)

    num_classes = meta["num_classes"] if cfg["model"]["num_classes"] == "auto" else int(cfg["model"]["num_classes"])

    with open(exp_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump({"classes": meta["classes"], "class_to_idx": meta["class_to_idx"]}, f, indent=2)

    mcfg = cfg["model"]
    tcfg = cfg["train"]
    unknown_class_name = str(tcfg.get("unknown_class_name", "UNKNOWN"))
    unknown_class_idx = meta["class_to_idx"].get(unknown_class_name, None)
    open_set_loss_weight = float(tcfg.get("open_set_loss_weight", 0.0))
    if open_set_loss_weight > 0.0 and unknown_class_idx is None:
        rank_zero_info(
            f"open_set_loss_weight={open_set_loss_weight} but unknown_class_name='{unknown_class_name}' "
            "was not found in class mapping; open-set loss will be disabled."
        )
        open_set_loss_weight = 0.0

    model = LitClassifier(
        backbone=mcfg["backbone"],
        num_classes=num_classes,
        pretrained=bool(mcfg["pretrained"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        optimizer=str(tcfg["optimizer"]),
        scheduler=str(tcfg["scheduler"]),
        warmup_epochs=int(tcfg.get("warmup_epochs", 0)),
        label_smoothing=float(tcfg.get("label_smoothing", 0.0)),
        dropout=float(mcfg.get("dropout", 0.0)),
        unknown_class_idx=(int(unknown_class_idx) if unknown_class_idx is not None else None),
        open_set_loss_weight=open_set_loss_weight,
    )

    resume_mode = str(tcfg.get("start_from", "pretrained")).strip().lower()
    checkpoints_dir = exp_dir / "checkpoints"
    ckpt_path: str | None = None
    if resume_mode == "latest":
        latest_ckpt = find_latest_last_checkpoint(checkpoints_dir)
        if latest_ckpt is not None:
            ckpt_path = str(latest_ckpt)
            rank_zero_info(f"Resuming training from latest checkpoint: {ckpt_path}")
        else:
            rank_zero_info(
                "No latest checkpoint found, starting from model initialization "
                "(backbone pretrained weights are still controlled by model.pretrained)."
            )
    elif resume_mode != "pretrained":
        raise ValueError("train.start_from must be one of: 'pretrained', 'latest'")

    default_monitor_metric = "val/f1_macro" if num_classes > 1 else "val/top1"
    monitor_metric = str(tcfg.get("monitor_metric", default_monitor_metric))
    if num_classes <= 1 and monitor_metric == "val/f1_macro":
        rank_zero_info("Overriding monitor_metric val/f1_macro -> val/top1 for single-class training.")
        monitor_metric = "val/top1"

    callbacks = [
        ModelCheckpoint(
            dirpath=str(exp_dir / "checkpoints"),
            filename="best",
            monitor=monitor_metric,
            mode="max",
            save_top_k=1,
            save_last=True,
        ),
        MinEpochEarlyStopping(
            monitor=monitor_metric,
            mode="max",
            patience=int(tcfg.get("early_stop_patience", 6)),
            min_epochs=int(tcfg.get("early_stop_min_epochs", tcfg.get("stop_min_epochs", 0))),
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    stop_metric = str(tcfg.get("stop_metric", monitor_metric))
    if num_classes <= 1 and stop_metric == "val/f1_macro":
        rank_zero_info("Overriding stop_metric val/f1_macro -> val/top1 for single-class training.")
        stop_metric = "val/top1"
    stop_threshold = tcfg.get("stop_threshold", None)
    stop_min_epochs = int(tcfg.get("stop_min_epochs", 0))
    if stop_threshold is not None:
        callbacks.append(StopOnMetricThreshold(stop_metric, float(stop_threshold), min_epochs=stop_min_epochs))

    logger = CSVLogger(save_dir=str(exp_dir / "logs"), name="csv")

    accelerator, devices, precision = pick_accelerator_and_precision(str(tcfg.get("precision", "16-mixed")))

    configured_log_every = int(cfg["logging"].get("log_every_n_steps", 20))
    train_batches = len(train_loader)
    effective_log_every = max(1, min(configured_log_every, train_batches))

    trainer = pl.Trainer(
        max_epochs=int(tcfg["epochs"]),
        precision=precision,
        accumulate_grad_batches=int(tcfg.get("accumulate_grad_batches", 1)),
        gradient_clip_val=float(tcfg.get("gradient_clip_val", 0.0)),
        log_every_n_steps=effective_log_every,
        callbacks=callbacks,
        logger=logger,
        accelerator=accelerator,
        devices=devices,
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=ckpt_path)

    print("\nTraining done.")
    print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/train.yaml")
    args = p.parse_args()
    main(args.config)
