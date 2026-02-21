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

Start behavior is configurable in `configs/train.yaml`:
- `train.start_from: pretrained` starts fresh (using `model.pretrained` backbone weights).
- `train.start_from: latest` resumes from the newest `runs/exp/checkpoints/last*.ckpt` if present.

Recommended split strategy:
- Use `data.mode: pre_split` for realistic validation/testing.
- Build `dataset/train`, `dataset/val`, `dataset/test` from labels CSV:
```bash
python -m src.prepare_split_from_csv \
  --images-dir crops/crops \
  --labels-csv crops/crop_labels.csv \
  --out-root dataset
```
By default this command clears existing `dataset/train`, `dataset/val`, and `dataset/test` first (use `--no-clean` to keep existing files).
- Verify class mapping after preparation:
```bash
python -m src.verify_class_mapping --labels-csv crops/crop_labels.csv --dataset-root dataset
```

Augmentation is optional:
- `data.augment.enabled: true` enables train-time augmentation.
- `data.augment.enabled: false` disables augmentation and uses validation-style preprocessing for training.

Imbalance and open-set controls:
- `data.balance.max_unknown_train_samples`: cap dominant UNKNOWN samples in train split.
- `train.open_set_loss_weight`: adds known-vs-unknown training loss when UNKNOWN class exists.
- `train.unknown_class_name`: class label used as unknown target.

Important:
- Use `data.mode: pre_split` with `dataset/train`, `dataset/val`, `dataset/test`.
- Select best model by `val/f1_macro` (configured in `configs/train.yaml`) to better match production behavior.

Artifacts:
- `runs/exp/classes.json`
- `runs/exp/checkpoints/best.ckpt`
- `runs/exp/checkpoints/last.ckpt`

## Evaluate checkpoint on test split
```bash
python -m src.eval --config configs/train.yaml --ckpt runs/exp/checkpoints/best.ckpt --split test --out runs/exp/eval_test.json
```

Optional false-positive control (reject low-confidence predictions):
```bash
python -m src.eval --config configs/train.yaml --ckpt runs/exp/checkpoints/best.ckpt --split test --reject-threshold 0.70 --out runs/exp/eval_test.json
```
You can also set `inference.reject_threshold` in `configs/train.yaml` and omit `--reject-threshold`.

## Export ONNX
```bash
python -m src.export_onnx --ckpt runs/exp/checkpoints/best.ckpt --out runs/exp/model.onnx --image-size 224
```

## FastAPI service
Start API:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `POST /train`: upload a dataset zip and start training (single active training only)
- `GET /status`: training status and latest model path
- `GET /model/latest`: download latest trained checkpoint

Upload and start training:
```bash
curl -X POST "http://localhost:8000/train" \
  -F "file=@/path/to/dataset.zip"
```

If another training is running, API returns:
```json
{"detail":"An ongoing training exisits"}
```

Download latest model:
```bash
curl -L "http://localhost:8000/model/latest" -o latest.ckpt
```
