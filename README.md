# SKU Classifier Training Template (PyTorch + Lightning)

## Dataset layout

### Pre-split (recommended)
```
dataset/
  train/
    class_a/
      img1.jpg
    class_b/
  val/
    class_a/
    class_b/
  test/   # optional
```

### Auto-split
```
dataset/
  all/
    class_a/
    class_b/
```

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
# optional:
# pip install -e ".[wandb]"
```

## Train (GPU if available, otherwise CPU)
```bash
python -m src.train --config configs/train.yaml
```

Artifacts:
- `runs/exp/classes.json`
- `runs/exp/checkpoints/best.ckpt`
- `runs/exp/checkpoints/last.ckpt`

## Export ONNX
```bash
python -m src.export_onnx --ckpt runs/exp/checkpoints/best.ckpt --out runs/exp/model.onnx --image-size 224
```
