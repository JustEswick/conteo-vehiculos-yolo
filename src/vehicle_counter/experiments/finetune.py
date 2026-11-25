"""Entrenamiento, validación y benchmark de modelos YOLO."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .report import summarize_results_csv

# Argumentos que desactivan el aumento de datos en Ultralytics.
NO_AUGMENT: dict[str, Any] = {
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "erasing": 0.0,
    "auto_augment": None,
}


def _filter_known_args(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        known = set(DEFAULT_CFG_DICT)
        return {k: v for k, v in kwargs.items() if k in known}
    except Exception:
        return dict(kwargs)


def _resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def train_yolo(
    data_yaml: str | Path,
    weights: str = "models/yolo26n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "auto",
    project: str | Path = "runs/detect",
    name: str = "conteo_vehiculos",
    patience: int = 20,
    seed: int = 0,
    augment: bool = True,
    extra: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Entrena/ajusta un modelo YOLO y devuelve rutas, tiempo y métricas."""
    from ultralytics import YOLO

    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"No existe {data_yaml}")

    # Ultralytics resuelve `project` relativo a su runs_dir; con ruta absoluta
    # evitamos el anidamiento runs/detect/runs/detect/...
    project_path = Path(project)
    if not project_path.is_absolute():
        project_path = (Path.cwd() / project_path).resolve()

    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": _resolve_device(device),
        "project": str(project_path),
        "name": name,
        "patience": int(patience),
        "seed": int(seed),
        "deterministic": True,
        "exist_ok": True,
        "plots": True,
        "val": True,
        "workers": 0 if platform.system() == "Windows" else 2,
        "verbose": bool(verbose),
    }
    if not augment:
        kwargs.update(NO_AUGMENT)
    if extra:
        kwargs.update(extra)
    kwargs = _filter_known_args(kwargs)

    model = YOLO(weights)
    start = time.perf_counter()
    model.train(**kwargs)
    wall = time.perf_counter() - start

    save_dir = Path(getattr(model.trainer, "save_dir", Path(project) / name))
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    results_csv = save_dir / "results.csv"
    summary = summarize_results_csv(results_csv) if results_csv.exists() else {}

    meta = {
        "weights_base": weights,
        "data": str(data_yaml),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": kwargs.get("device"),
        "augment": bool(augment),
        "seed": int(seed),
        "wall_time_s": round(wall, 2),
        "run_dir": str(save_dir),
        "best_weights": str(best) if best.exists() else None,
        "last_weights": str(last) if last.exists() else None,
        "results": summary,
        "platform": platform.platform(),
    }
    (save_dir / "training_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def validate_yolo(
    weights: str | Path,
    data_yaml: str | Path,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 8,
    device: str = "auto",
    classes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evalúa un modelo y devuelve mAP, precisión, recall y mAP por clase."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=int(imgsz),
        batch=int(batch),
        device=_resolve_device(device),
        classes=list(classes) if classes else None,
        verbose=False,
    )
    results_dict = dict(getattr(results, "results_dict", {}) or {})

    def pick(*names: str) -> float | None:
        for key in names:
            if key in results_dict:
                try:
                    return float(results_dict[key])
                except (TypeError, ValueError):
                    pass
        return None

    per_class: dict[str, float] = {}
    box = getattr(results, "box", None)
    names = getattr(results, "names", {}) or {}
    maps = getattr(box, "maps", None) if box is not None else None
    if maps is not None:
        try:
            values = np.asarray(maps, dtype=float).ravel()
            for index, value in enumerate(values):
                label = names.get(index, str(index)) if isinstance(names, dict) else str(index)
                per_class[str(label)] = float(value)
        except Exception:
            pass

    return {
        "weights": str(weights),
        "split": split,
        "map50_95": pick("metrics/mAP50-95(B)", "metrics/mAP50-95"),
        "map50": pick("metrics/mAP50(B)", "metrics/mAP50"),
        "precision": pick("metrics/precision(B)", "metrics/precision"),
        "recall": pick("metrics/recall(B)", "metrics/recall"),
        "per_class_map50_95": per_class,
        "speed_ms": {
            k: float(v) for k, v in dict(getattr(results, "speed", {}) or {}).items()
        },
    }


def benchmark_latency(
    weights: str | Path,
    frames: Sequence[np.ndarray],
    imgsz: int = 960,
    device: str = "auto",
    warmup: int = 3,
    conf: float = 0.25,
) -> dict[str, Any]:
    """Latencia por cuadro (ms) y FPS efectivo de un modelo."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dev = _resolve_device(device)
    for frame in frames[:warmup]:
        model.predict(frame, imgsz=int(imgsz), conf=conf, device=dev, verbose=False)

    times: list[float] = []
    for frame in frames:
        start = time.perf_counter()
        model.predict(frame, imgsz=int(imgsz), conf=conf, device=dev, verbose=False)
        times.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(times, dtype=float)
    mean = float(arr.mean()) if len(arr) else 0.0
    return {
        "weights": str(weights),
        "frames": len(frames),
        "imgsz": int(imgsz),
        "device": dev,
        "latency_ms_mean": round(mean, 2),
        "latency_ms_median": round(float(np.median(arr)), 2) if len(arr) else 0.0,
        "latency_ms_p95": round(float(np.percentile(arr, 95)), 2) if len(arr) else 0.0,
        "fps": round(1000.0 / mean, 2) if mean > 0 else 0.0,
    }


def frames_from_video(
    video_path: str | Path,
    count: int = 40,
    width: int = 1280,
    start_s: float = 0.0,
    step: int = 5,
) -> list[np.ndarray]:
    """Muestrea cuadros de un video para el benchmark de velocidad."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    frames: list[np.ndarray] = []
    index = 0
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if index % max(1, step) == 0:
            if width and frame.shape[1] > width:
                scale = width / frame.shape[1]
                frame = cv2.resize(
                    frame, (width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA
                )
            frames.append(frame)
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError("No se pudieron extraer cuadros del video")
    return frames
