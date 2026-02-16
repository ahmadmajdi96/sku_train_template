from __future__ import annotations
from pathlib import Path
import argparse
import torch

from .model import LitClassifier


def export_onnx(lightning_ckpt: str, onnx_out: str, image_size: int = 224) -> None:
    ckpt = torch.load(lightning_ckpt, map_location="cpu")
    h = ckpt["hyper_parameters"]
    model = LitClassifier(**h)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size)
    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"Exported ONNX to: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()
    export_onnx(args.ckpt, args.out, args.image_size)


if __name__ == "__main__":
    main()
