from __future__ import annotations

import torch
import torch.nn as nn
import pytorch_lightning as pl
import timm
from torchmetrics.classification import MulticlassF1Score
from pytorch_lightning.utilities.rank_zero import rank_zero_warn

from .metrics import topk_accuracy


class LitClassifier(pl.LightningModule):
    def __init__(
        self,
        backbone: str,
        num_classes: int,
        pretrained: bool,
        lr: float,
        weight_decay: float,
        optimizer: str,
        scheduler: str,
        warmup_epochs: int,
        label_smoothing: float,
        dropout: float,
        unknown_class_idx: int | None = None,
        open_set_loss_weight: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.net = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.open_set_bce = nn.BCEWithLogitsLoss()
        self.val_f1_macro = None
        if num_classes > 1:
            self.val_f1_macro = MulticlassF1Score(num_classes=num_classes, average="macro")
        else:
            rank_zero_warn("Single-class dataset detected; skipping val/f1_macro and using val/top1.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        unknown_idx = self.hparams.unknown_class_idx
        open_set_weight = float(self.hparams.open_set_loss_weight)
        if (
            open_set_weight > 0.0
            and unknown_idx is not None
            and logits.size(1) > 1
            and 0 <= int(unknown_idx) < logits.size(1)
        ):
            known_scores = logits[:, [i for i in range(logits.size(1)) if i != int(unknown_idx)]].max(dim=1).values
            unknown_scores = logits[:, int(unknown_idx)]
            known_vs_unknown_logit = known_scores - unknown_scores
            known_target = (y != int(unknown_idx)).float()
            open_set_loss = self.open_set_bce(known_vs_unknown_logit, known_target)
            self.log("train/open_set_loss", open_set_loss, prog_bar=False)
            loss = loss + (open_set_weight * open_set_loss)

        ks = (1, 5) if logits.size(1) >= 5 else (1,)
        acc = topk_accuracy(logits, y, ks=ks)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/top1", acc["top1"], prog_bar=True)
        if "top5" in acc:
            self.log("train/top5", acc["top5"], prog_bar=False)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        unknown_idx = self.hparams.unknown_class_idx
        open_set_weight = float(self.hparams.open_set_loss_weight)
        if (
            open_set_weight > 0.0
            and unknown_idx is not None
            and logits.size(1) > 1
            and 0 <= int(unknown_idx) < logits.size(1)
        ):
            known_scores = logits[:, [i for i in range(logits.size(1)) if i != int(unknown_idx)]].max(dim=1).values
            unknown_scores = logits[:, int(unknown_idx)]
            known_vs_unknown_logit = known_scores - unknown_scores
            known_target = (y != int(unknown_idx)).float()
            open_set_loss = self.open_set_bce(known_vs_unknown_logit, known_target)
            self.log("val/open_set_loss", open_set_loss, prog_bar=False)

        ks = (1, 5) if logits.size(1) >= 5 else (1,)
        acc = topk_accuracy(logits, y, ks=ks)
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/top1", acc["top1"], prog_bar=True)
        if self.val_f1_macro is not None:
            self.val_f1_macro(logits, y)
            self.log("val/f1_macro", self.val_f1_macro, on_step=False, on_epoch=True, prog_bar=True)
        if "top5" in acc:
            self.log("val/top5", acc["top5"], prog_bar=False)

    def configure_optimizers(self):
        h = self.hparams
        if str(h.optimizer).lower() == "adamw":
            opt = torch.optim.AdamW(self.parameters(), lr=h.lr, weight_decay=h.weight_decay)
        elif str(h.optimizer).lower() == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=h.lr, momentum=0.9, weight_decay=h.weight_decay, nesterov=True)
        else:
            raise ValueError(f"Unknown optimizer: {h.optimizer}")

        if str(h.scheduler).lower() == "cosine":
            def lr_lambda(epoch: int):
                if epoch < h.warmup_epochs:
                    return float(epoch + 1) / float(max(1, h.warmup_epochs))
                progress = (epoch - h.warmup_epochs) / float(max(1, self.trainer.max_epochs - h.warmup_epochs))
                return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()

            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}

        return opt
