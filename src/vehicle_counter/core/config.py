"""Carga, fusión y validación de la configuración YAML."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

DEFAULT_ALIASES: dict[str, str] = {
    "car": "auto",
    "automobile": "auto",
    "auto": "auto",
    "coche": "auto",
    "autos": "auto",
    "coches": "auto",
    "motorcycle": "moto",
    "motorbike": "moto",
    "moto": "moto",
    "motocicleta": "moto",
    "motos": "moto",
    "motocicletas": "moto",
    "bus": "microbús",
    "minibus": "microbús",
    "microbus": "microbús",
    "microbús": "microbús",
    "microbuses": "microbús",
    "truck": "camión",
    "camion": "camión",
    "camión": "camión",
    "camiones": "camión",
}

CANONICAL_CLASSES = ("auto", "moto", "microbús", "camión")


class ConfigError(ValueError):
    """Configuración inválida."""


def _as_point(value: Any, field_name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{field_name} debe ser una lista [x, y]")
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field_name} debe contener números") from exc
    return (x, y)


def _normalized_point(value: Any, field_name: str) -> tuple[float, float]:
    x, y = _as_point(value, field_name)
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ConfigError(f"{field_name} debe estar en coordenadas normalizadas 0-1, recibido {value}")
    return (x, y)


@dataclass
class LineConfig:
    """Línea virtual de conteo (coordenadas normalizadas)."""

    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    direction_labels: dict[str, str] = field(
        default_factory=lambda: {"down": "entrada", "up": "salida"}
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LineConfig":
        if not isinstance(data, Mapping):
            raise ConfigError("Cada línea debe ser un diccionario")
        name = str(data.get("name") or "linea")
        p1 = _normalized_point(data.get("p1"), f"lines[{name}].p1")
        p2 = _normalized_point(data.get("p2"), f"lines[{name}].p2")
        if math.dist(p1, p2) < 1e-6:
            raise ConfigError(f"La línea '{name}' tiene extremos iguales")
        labels = {"down": "entrada", "up": "salida"}
        labels.update({str(k): str(v) for k, v in (data.get("direction_labels") or {}).items()})
        return cls(name=name, p1=p1, p2=p2, direction_labels=labels)


@dataclass
class ModelConfig:
    weights: str = "models/yolo26n.pt"
    imgsz: int = 960
    conf: float = 0.25
    iou: float = 0.50
    device: str = "auto"
    tracker: str = "bytetrack.yaml"
    max_det: int = 100
    target_classes: tuple[str, ...] = CANONICAL_CLASSES
    class_aliases: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ALIASES))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ModelConfig":
        data = dict(data or {})
        aliases = dict(DEFAULT_ALIASES)
        aliases.update({str(k).strip().lower(): str(v) for k, v in (data.get("class_aliases") or {}).items()})
        target = data.get("target_classes")
        target_classes = tuple(str(x) for x in target) if target is not None else CANONICAL_CLASSES
        return cls(
            weights=str(data.get("weights", "models/yolo26n.pt")),
            imgsz=int(data.get("imgsz", 960)),
            conf=float(data.get("conf", 0.25)),
            iou=float(data.get("iou", 0.50)),
            device=str(data.get("device", "auto")),
            tracker=str(data.get("tracker", "bytetrack.yaml")),
            max_det=int(data.get("max_det", 100)),
            target_classes=target_classes,
            class_aliases=aliases,
        )


@dataclass
class VideoConfig:
    process_width: int = 1280
    stride: int = 1
    start_s: float = 0.0
    duration_s: float | None = None
    max_frames: int | None = None
    output_fps: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "VideoConfig":
        data = dict(data or {})
        duration = data.get("duration_s")
        max_frames = data.get("max_frames")
        output_fps = data.get("output_fps")
        cfg = cls(
            process_width=int(data.get("process_width", 1280)),
            stride=max(1, int(data.get("stride", 1))),
            start_s=max(0.0, float(data.get("start_s", 0.0))),
            duration_s=None if duration is None else max(0.0, float(duration)),
            max_frames=None if max_frames is None else max(0, int(max_frames)),
            output_fps=None if output_fps is None else float(output_fps),
        )
        if cfg.process_width < 0:
            raise ConfigError("video.process_width no puede ser negativo")
        return cfg


@dataclass
class CounterConfig:
    reference_point: str = "bottom_center"
    min_hits: int = 3
    hysteresis_px: float = 4.0
    segment_margin: float = 0.0
    dedup_radius_px: float = 90.0
    dedup_window_s: float = 1.5
    dedup_birth_window_s: float = 0.8
    max_age_s: float = 3.0
    count_once_per_line: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "CounterConfig":
        data = dict(data or {})
        reference = str(data.get("reference_point", "bottom_center"))
        if reference not in ("bottom_center", "center"):
            raise ConfigError("counter.reference_point debe ser 'bottom_center' o 'center'")
        cfg = cls(
            reference_point=reference,
            min_hits=max(1, int(data.get("min_hits", 3))),
            hysteresis_px=max(0.0, float(data.get("hysteresis_px", 4.0))),
            segment_margin=max(0.0, float(data.get("segment_margin", 0.0))),
            dedup_radius_px=max(0.0, float(data.get("dedup_radius_px", 90.0))),
            dedup_window_s=max(0.0, float(data.get("dedup_window_s", 1.5))),
            dedup_birth_window_s=max(0.0, float(data.get("dedup_birth_window_s", 0.8))),
            max_age_s=max(0.1, float(data.get("max_age_s", 3.0))),
            count_once_per_line=bool(data.get("count_once_per_line", True)),
        )
        return cfg


@dataclass
class OutputConfig:
    dir: str = "outputs/demo"
    save_video: bool = True
    save_events: bool = True
    save_crops: bool = True
    draw_trails: bool = True
    trail_length: int = 30
    video_codec: str = "mp4v"
    privacy_blur: str = "plates"           # none | plates | persons | plates_persons
    plate_band: float = 0.45               # fracción inferior de la caja que se pixela

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "OutputConfig":
        data = dict(data or {})
        privacy = str(data.get("privacy_blur", "plates"))
        if privacy not in ("none", "plates", "persons", "plates_persons"):
            raise ConfigError("output.privacy_blur debe ser none | plates | persons | plates_persons")
        return cls(
            dir=str(data.get("dir", "outputs/demo")),
            save_video=bool(data.get("save_video", True)),
            save_events=bool(data.get("save_events", True)),
            save_crops=bool(data.get("save_crops", True)),
            draw_trails=bool(data.get("draw_trails", True)),
            trail_length=max(2, int(data.get("trail_length", 30))),
            video_codec=str(data.get("video_codec", "mp4v")),
            privacy_blur=privacy,
            plate_band=min(1.0, max(0.0, float(data.get("plate_band", 0.45)))),
        )


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    lines: list[LineConfig] = field(default_factory=list)
    counter: CounterConfig = field(default_factory=CounterConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AppConfig":
        if not isinstance(data, Mapping):
            raise ConfigError("La configuración raíz debe ser un diccionario")
        raw_lines = data.get("lines") or [
            {"name": "linea_principal", "p1": [0.02, 0.6], "p2": [0.98, 0.6]}
        ]
        lines = [LineConfig.from_dict(item) for item in raw_lines]
        names = [line.name for line in lines]
        if len(set(names)) != len(names):
            raise ConfigError("Los nombres de las líneas deben ser únicos")
        return cls(
            model=ModelConfig.from_dict(data.get("model")),
            video=VideoConfig.from_dict(data.get("video")),
            lines=lines,
            counter=CounterConfig.from_dict(data.get("counter")),
            output=OutputConfig.from_dict(data.get("output")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": {
                "weights": self.model.weights,
                "imgsz": self.model.imgsz,
                "conf": self.model.conf,
                "iou": self.model.iou,
                "device": self.model.device,
                "tracker": self.model.tracker,
                "max_det": self.model.max_det,
                "target_classes": list(self.model.target_classes),
                "class_aliases": self.model.class_aliases,
            },
            "video": {
                "process_width": self.video.process_width,
                "stride": self.video.stride,
                "start_s": self.video.start_s,
                "duration_s": self.video.duration_s,
                "max_frames": self.video.max_frames,
                "output_fps": self.video.output_fps,
            },
            "lines": [
                {
                    "name": line.name,
                    "p1": list(line.p1),
                    "p2": list(line.p2),
                    "direction_labels": line.direction_labels,
                }
                for line in self.lines
            ],
            "counter": {
                "reference_point": self.counter.reference_point,
                "min_hits": self.counter.min_hits,
                "hysteresis_px": self.counter.hysteresis_px,
                "segment_margin": self.counter.segment_margin,
                "dedup_radius_px": self.counter.dedup_radius_px,
                "dedup_window_s": self.counter.dedup_window_s,
                "dedup_birth_window_s": self.counter.dedup_birth_window_s,
                "max_age_s": self.counter.max_age_s,
                "count_once_per_line": self.counter.count_once_per_line,
            },
            "output": {
                "dir": self.output.dir,
                "save_video": self.output.save_video,
                "save_events": self.output.save_events,
                "save_crops": self.output.save_crops,
                "draw_trails": self.output.draw_trails,
                "trail_length": self.output.trail_length,
                "video_codec": self.output.video_codec,
                "privacy_blur": self.output.privacy_blur,
                "plate_band": self.output.plate_band,
            },
        }


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(dict(result[key]), value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path, defaults_path: str | Path | None = None) -> AppConfig:
    """Carga un YAML fusionándolo con ``configs/default.yaml``."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"No existe la configuración: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    defaults_file = Path(defaults_path) if defaults_path is not None else DEFAULT_CONFIG_PATH
    base: dict[str, Any] = {}
    if defaults_file.exists() and defaults_file.resolve() != path.resolve():
        with defaults_file.open("r", encoding="utf-8") as fh:
            base = yaml.safe_load(fh) or {}
    return AppConfig.from_dict(_deep_merge(base, raw))


def save_config(config: AppConfig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, allow_unicode=True, sort_keys=False)
    return path
