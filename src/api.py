from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .utils import load_yaml

app = FastAPI(title="SKU Trainer API", version="0.1.0")

_state_lock = threading.Lock()
_training_thread: threading.Thread | None = None
_training_active = False
_training_error: str | None = None
_latest_model_path: str | None = None
_last_started_at: float | None = None
_last_finished_at: float | None = None

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _ROOT / "configs" / "train.yaml"
_UPLOAD_ROOT = _ROOT / "dataset" / "_incoming"


def _find_latest_best_checkpoint(checkpoints_dir: Path) -> Path | None:
    best_ckpts = sorted(checkpoints_dir.glob("best*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if best_ckpts:
        return best_ckpts[0]
    fallback = checkpoints_dir / "best.ckpt"
    if fallback.exists():
        return fallback
    return None


def _safe_extract_zip(zip_path: Path, extract_to: Path) -> None:
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (extract_to / member.filename).resolve()
            if not str(target).startswith(str(extract_to.resolve())):
                raise ValueError("Zip file contains invalid path traversal entry")
        zf.extractall(extract_to)


def _strip_single_top_level_dir(root: Path) -> Path:
    children = [p for p in root.iterdir() if p.name != "__MACOSX"]
    if len(children) == 1 and children[0].is_dir():
        return children[0]
    return root


def _prepare_dataset_from_zip(zip_path: Path, cfg_path: Path) -> None:
    cfg = load_yaml(cfg_path)
    dcfg = cfg["data"]
    mode = str(dcfg.get("mode", "auto_split"))
    data_root = (_ROOT / dcfg.get("root", "./dataset")).resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    ts = int(time.time())
    extract_dir = _UPLOAD_ROOT / f"upload_{ts}"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    _safe_extract_zip(zip_path, extract_dir)
    source_root = _strip_single_top_level_dir(extract_dir)

    if mode == "auto_split":
        all_dir = data_root / dcfg.get("all_dir", "all")
        if all_dir.exists():
            shutil.rmtree(all_dir)
        all_dir.parent.mkdir(parents=True, exist_ok=True)
        candidate = source_root / dcfg.get("all_dir", "all")
        if candidate.exists() and candidate.is_dir():
            shutil.copytree(candidate, all_dir)
        else:
            shutil.copytree(source_root, all_dir)
    else:
        for split_name, key in (("train", "train_dir"), ("val", "val_dir")):
            split_dir = data_root / dcfg.get(key, split_name)
            src_dir = source_root / dcfg.get(key, split_name)
            if not src_dir.exists():
                raise ValueError(f"Missing required directory in zip for pre_split mode: {src_dir.name}/")
            if split_dir.exists():
                shutil.rmtree(split_dir)
            shutil.copytree(src_dir, split_dir)
        test_key = dcfg.get("test_dir", "test")
        src_test = source_root / test_key
        if src_test.exists():
            dst_test = data_root / test_key
            if dst_test.exists():
                shutil.rmtree(dst_test)
            shutil.copytree(src_test, dst_test)

    shutil.rmtree(extract_dir, ignore_errors=True)


def _run_training_job(config_path: Path) -> None:
    global _training_active, _training_error, _latest_model_path, _last_finished_at
    try:
        cmd = [sys.executable, "-m", "src.train", "--config", str(config_path)]
        result = subprocess.run(cmd, cwd=str(_ROOT), capture_output=True, text=True)
        if result.returncode != 0:
            stderr_tail = (result.stderr or result.stdout or "").strip()[-2000:]
            with _state_lock:
                _training_error = stderr_tail or "Training failed"
            return

        cfg = load_yaml(config_path)
        out_dir = (_ROOT / cfg["logging"]["out_dir"]).resolve()
        checkpoints_dir = out_dir / "exp" / "checkpoints"
        latest = _find_latest_best_checkpoint(checkpoints_dir)
        with _state_lock:
            _latest_model_path = str(latest) if latest else None
            _training_error = None if latest else "Training completed but no checkpoint was found"
    finally:
        with _state_lock:
            _training_active = False
            _last_finished_at = time.time()


@app.get("/status")
def status() -> dict:
    with _state_lock:
        return {
            "training_active": _training_active,
            "latest_model_path": _latest_model_path,
            "error": _training_error,
            "last_started_at": _last_started_at,
            "last_finished_at": _last_finished_at,
        }


@app.post("/train")
async def train_dataset(file: UploadFile = File(...), config_path: str = str(_DEFAULT_CONFIG)) -> dict:
    global _training_thread, _training_active, _training_error, _last_started_at
    with _state_lock:
        if _training_active:
            raise HTTPException(status_code=409, detail="An ongoing training exisits")
        _training_active = True
        _training_error = None
        _last_started_at = time.time()

    try:
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="Only .zip files are supported")

        _UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        zip_path = _UPLOAD_ROOT / f"dataset_{int(time.time())}.zip"
        content = await file.read()
        zip_path.write_bytes(content)

        cfg_path = Path(config_path)
        if not cfg_path.is_absolute():
            cfg_path = (_ROOT / cfg_path).resolve()
        if not cfg_path.exists():
            raise HTTPException(status_code=400, detail=f"Config file not found: {cfg_path}")

        _prepare_dataset_from_zip(zip_path=zip_path, cfg_path=cfg_path)
        zip_path.unlink(missing_ok=True)

        _training_thread = threading.Thread(target=_run_training_job, args=(cfg_path,), daemon=True)
        _training_thread.start()
        return {"status": "started"}
    except Exception as exc:
        with _state_lock:
            _training_active = False
            _training_error = str(exc)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/model/latest")
def download_latest_model() -> FileResponse:
    with _state_lock:
        path = _latest_model_path
        err = _training_error

    if not path:
        cfg = load_yaml(_DEFAULT_CONFIG)
        out_dir = (_ROOT / cfg["logging"]["out_dir"]).resolve()
        checkpoints_dir = out_dir / "exp" / "checkpoints"
        discovered = _find_latest_best_checkpoint(checkpoints_dir)
        path = str(discovered) if discovered else None

    if not path:
        raise HTTPException(status_code=404, detail=err or "No trained model found yet")

    model_path = Path(path)
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Latest model path does not exist on disk")

    return FileResponse(path=str(model_path), filename=model_path.name, media_type="application/octet-stream")
