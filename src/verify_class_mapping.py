from __future__ import annotations

import argparse
import csv
from pathlib import Path


def verify_mapping(csv_path: Path, dataset_root: Path) -> dict[str, int]:
    expected: dict[tuple[str, str], str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"filename", "sku_id", "split"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"CSV must contain {sorted(required)}; found: {reader.fieldnames}")
        for row in reader:
            fn = str(row.get("filename", "")).strip()
            cls = str(row.get("sku_id", "")).strip()
            split = str(row.get("split", "")).strip().lower()
            if split not in {"train", "val", "test"} or not fn or not cls:
                continue
            expected[(split, fn)] = cls

    mismatch = 0
    extra = 0
    missing = 0
    for split in ("train", "val", "test"):
        split_dir = dataset_root / split
        if not split_dir.exists():
            continue
        for class_dir in [d for d in split_dir.iterdir() if d.is_dir()]:
            actual_cls = class_dir.name
            for img in class_dir.iterdir():
                if not img.is_file():
                    continue
                key = (split, img.name)
                exp_cls = expected.get(key)
                if exp_cls is None:
                    extra += 1
                elif exp_cls != actual_cls:
                    mismatch += 1

    for (split, fn), cls in expected.items():
        if not (dataset_root / split / cls / fn).exists():
            missing += 1

    return {"expected": len(expected), "mismatch": mismatch, "missing": missing, "extra": extra}


def main() -> None:
    p = argparse.ArgumentParser(description="Verify dataset split/class mapping against labels CSV.")
    p.add_argument("--labels-csv", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    args = p.parse_args()

    stats = verify_mapping(args.labels_csv, args.dataset_root)
    print(
        f"expected={stats['expected']} mismatch={stats['mismatch']} "
        f"missing={stats['missing']} extra={stats['extra']}"
    )
    if stats["mismatch"] > 0 or stats["missing"] > 0 or stats["extra"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
