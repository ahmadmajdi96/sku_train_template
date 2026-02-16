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


class StopOnMetricThreshold(pl.Callback):
    def __init__(self, monitor: str, threshold: float):
        super().__init__()
        self.monitor = monitor
        self.threshold = float(threshold)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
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


def pick_accelerator_and_precision(requested_precision: str) -> tuple[str, int, str]:
    # GPU if available, otherwise CPU. Also ensure precision is valid on CPU.
    if torch.cuda.is_available():
        return "gpu", 1, requested_precision
    return "cpu", 1, "32-true"


def main(cfg_path: str):
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg.get("seed", 42)))

    out_dir = ensure_dir(cfg["logging"]["out_dir"])
    exp_dir = ensure_dir(out_dir / "exp")

    train_loader, val_loader, meta = build_dataloaders(cfg["data"])

    num_classes = meta["num_classes"] if cfg["model"]["num_classes"] == "auto" else int(cfg["model"]["num_classes"])

    with open(exp_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump({"classes": meta["classes"], "class_to_idx": meta["class_to_idx"]}, f, indent=2)

    mcfg = cfg["model"]
    tcfg = cfg["train"]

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
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=str(exp_dir / "checkpoints"),
            filename="best",
            monitor=str(tcfg.get("monitor_metric", "val/top1")),
            mode="max",
            save_top_k=1,
            save_last=True,
        ),
        EarlyStopping(
            monitor=str(tcfg.get("monitor_metric", "val/top1")),
            mode="max",
            patience=int(tcfg.get("early_stop_patience", 6)),
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    stop_metric = str(tcfg.get("stop_metric", tcfg.get("monitor_metric", "val/top1")))
    stop_threshold = tcfg.get("stop_threshold", None)
    if stop_threshold is not None:
        callbacks.append(StopOnMetricThreshold(stop_metric, float(stop_threshold)))

    logger = CSVLogger(save_dir=str(exp_dir / "logs"), name="csv")

    accelerator, devices, precision = pick_accelerator_and_precision(str(tcfg.get("precision", "16-mixed")))

    trainer = pl.Trainer(
        max_epochs=int(tcfg["epochs"]),
        precision=precision,
        accumulate_grad_batches=int(tcfg.get("accumulate_grad_batches", 1)),
        gradient_clip_val=float(tcfg.get("gradient_clip_val", 0.0)),
        log_every_n_steps=int(cfg["logging"].get("log_every_n_steps", 20)),
        callbacks=callbacks,
        logger=logger,
        accelerator=accelerator,
        devices=devices,
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    print("\nTraining done.")
    print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/train.yaml")
    args = p.parse_args()
    main(args.config)
