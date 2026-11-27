"""Detección de vehículos con Ultralytics YOLO26 y mapeo de clases."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..core.config import ModelConfig

BBox = tuple[float, float, float, float]


@dataclass
class Detection:
    bbox: BBox
    conf: float
    cls_id: int
    cls_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


class Detector(Protocol):
    """Interfaz mínima que consume el pipeline."""

    def track(self, frame: np.ndarray, time_s: float) -> list[Detection]: ...

    def reset(self) -> None: ...

    def describe(self) -> dict[str, Any]: ...


def normalize_name(name: str) -> str:
    """Minúsculas, sin acentos, sin espacios extra."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.lower().strip().replace("_", " ").split())


class ClassMapper:
    """Traduce nombres de clase del modelo a nombres canónicos en español."""

    def __init__(self, names: dict[int, str], config: ModelConfig) -> None:
        self.aliases = {normalize_name(k): v for k, v in config.class_aliases.items()}
        self.targets = {normalize_name(t) for t in config.target_classes}
        self.mapping: dict[int, str | None] = {}
        for cls_id, raw_name in names.items():
            norm = normalize_name(raw_name)
            canonical = self.aliases.get(norm)
            if canonical is None and norm in self.targets:
                canonical = norm
            if canonical is not None and normalize_name(canonical) not in self.targets:
                canonical = None
            self.mapping[int(cls_id)] = canonical
        self._display = {normalize_name(v): v for v in config.target_classes}

    def map(self, cls_id: int) -> str | None:
        return self.mapping.get(int(cls_id))

    def count_class_ids(self) -> list[int]:
        return [cls_id for cls_id, name in self.mapping.items() if name is not None]

    def display(self, name: str) -> str:
        return self._display.get(normalize_name(name), name)


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch siempre está con ultralytics
        return "cpu"


class YoloDetector:
    """Envuelve ``model.track`` de Ultralytics y filtra las clases de interés."""

    def __init__(self, config: ModelConfig, detect_persons: bool = False) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Falta ultralytics. Instala con: python -m pip install -r requirements.txt"
            ) from exc

        self.config = config
        self.device = resolve_device(config.device)
        self.model = YOLO(config.weights)
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self.mapper = ClassMapper(self.names, config)
        self._count_ids = self.mapper.count_class_ids()
        # Personas: solo para anonimizarlas, nunca se cuentan. Se detectan con una
        # instancia aparte de YOLO (pesos COCO) y SIN tracker, para que una persona
        # (p. ej. el conductor de una moto) no se mezcle con el seguimiento de vehículos.
        self.privacy_boxes: list[tuple[float, float, float, float]] = []
        self._person_model = None
        self._person_ids: list[int] = []
        if detect_persons:
            # Un modelo ajustado a 3 clases no conoce "person": se usa el COCO nano.
            person_weights = config.weights if "person" in self.names.values() else "models/yolo26n.pt"
            self._person_model = YOLO(person_weights)
            self._person_ids = [int(k) for k, v in self._person_model.names.items() if v == "person"]
        self._uses_ultralytics_tracker = config.tracker not in ("iou", "none", "")

    def track(self, frame: np.ndarray, time_s: float) -> list[Detection]:
        kwargs: dict[str, Any] = {
            "source": frame,
            "persist": True,
            "conf": self.config.conf,
            "iou": self.config.iou,
            "imgsz": self.config.imgsz,
            "max_det": self.config.max_det,
            "device": self.device,
            "verbose": False,
        }
        if self._uses_ultralytics_tracker:
            kwargs["tracker"] = self.config.tracker
        if self._count_ids:
            kwargs["classes"] = self._count_ids

        self.privacy_boxes = self._detect_persons(frame)
        results = self.model.track(**kwargs)
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else None

        detections: list[Detection] = []
        for i in range(len(xyxy)):
            cls_id = int(classes[i])
            cls_name = self.mapper.map(cls_id)
            if cls_name is None:
                continue
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy[i]),  # type: ignore[arg-type]
                    conf=float(confs[i]),
                    cls_id=cls_id,
                    cls_name=cls_name,
                    track_id=int(ids[i]) if ids is not None else None,
                )
            )
        return detections

    def _detect_persons(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        if self._person_model is None or not self._person_ids:
            return []
        results = self._person_model.predict(
            source=frame, classes=self._person_ids, conf=0.25, imgsz=self.config.imgsz,
            device=self.device, verbose=False,
        )
        if not results or getattr(results[0], "boxes", None) is None:
            return []
        return [tuple(float(v) for v in box) for box in results[0].boxes.xyxy.cpu().numpy()]  # type: ignore[misc]

    def reset(self) -> None:
        try:
            predictor = getattr(self.model, "predictor", None)
            if predictor is not None:
                for tracker in getattr(predictor, "trackers", []) or []:
                    tracker.reset()
        except Exception:  # pragma: no cover - reset defensivo
            pass

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "ultralytics",
            "weights": self.config.weights,
            "imgsz": self.config.imgsz,
            "conf": self.config.conf,
            "iou": self.config.iou,
            "device": self.device,
            "tracker": self.config.tracker,
            "class_mapping": {
                str(k): v for k, v in self.mapper.mapping.items() if v is not None
            },
        }
