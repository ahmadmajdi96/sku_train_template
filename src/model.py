from __future__ import annotations

import torch
import torch.nn as nn
import pytorch_lightning as pl
import timm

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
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
        ks = (1, 5) if logits.size(1) >= 5 else (1,)
        acc = topk_accuracy(logits, y, ks=ks)
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/top1", acc["top1"], prog_bar=True)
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
