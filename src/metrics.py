from __future__ import annotations
import torch


@torch.no_grad()
def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 5)) -> dict[str, float]:
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [N, C], got shape {tuple(logits.shape)}")
    num_classes = logits.size(1)
    maxk = min(max(ks), num_classes)
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    out = {}
    for k in ks:
        if k > num_classes:
            continue
        correct_k = correct[:k].reshape(-1).float().sum(0)
        out[f"top{k}"] = (correct_k / targets.size(0)).item()
    return out
