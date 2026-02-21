from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def prepare_pre_split(
    images_dir: Path,
    labels_csv: Path,
    out_root: Path,
    image_col: str = "filename",
    class_col: str = "sku_id",
    split_col: str = "split",
    copy_files: bool = True,
    clean_existing_splits: bool = True,
) -> dict[str, int]:
    out_root.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0, "test": 0, "missing": 0}
    if clean_existing_splits:
        for split_name in ("train", "val", "test"):
            split_dir = out_root / split_name
            if split_dir.exists():
                shutil.rmtree(split_dir)

    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {image_col, class_col, split_col}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"CSV must contain columns: {sorted(required)}; found: {reader.fieldnames}")

        for row in reader:
            filename = str(row.get(image_col, "")).strip()
            class_name = str(row.get(class_col, "")).strip()
            split_name = str(row.get(split_col, "")).strip().lower()
            if split_name not in {"train", "val", "test"}:
                continue
            if not filename or not class_name:
                continue

            src = images_dir / filename
            if not src.exists():
                counts["missing"] += 1
                continue

            dst_dir = out_root / split_name / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / filename

            if copy_files:
                shutil.copy2(src, dst)
            else:
                if dst.exists():
                    dst.unlink()
                shutil.move(str(src), str(dst))
            counts[split_name] += 1

    return counts


def main() -> None:
    p = argparse.ArgumentParser(description="Build dataset/train,val,test from labels CSV.")
    p.add_argument("--images-dir", type=Path, required=True, help="Directory containing image files.")
    p.add_argument("--labels-csv", type=Path, required=True, help="CSV with filename, class, and split columns.")
    p.add_argument("--out-root", type=Path, default=Path("dataset"), help="Output dataset root.")
    p.add_argument("--image-col", type=str, default="filename")
    p.add_argument("--class-col", type=str, default="sku_id")
    p.add_argument("--split-col", type=str, default="split")
    p.add_argument("--move", action="store_true", help="Move files instead of copying.")
    p.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete existing train/val/test folders before writing.",
    )
    args = p.parse_args()

    stats = prepare_pre_split(
        images_dir=args.images_dir,
        labels_csv=args.labels_csv,
        out_root=args.out_root,
        image_col=args.image_col,
        class_col=args.class_col,
        split_col=args.split_col,
        copy_files=(not args.move),
        clean_existing_splits=(not args.no_clean),
    )
    print(
        f"Prepared pre_split dataset at {args.out_root} | "
        f"train={stats['train']} val={stats['val']} test={stats['test']} missing={stats['missing']}"
    )


if __name__ == "__main__":
    main()
