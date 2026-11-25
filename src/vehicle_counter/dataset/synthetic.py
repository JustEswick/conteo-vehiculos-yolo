"""Escena sintética de tráfico con verdad conocida.

Sirve para (1) probar el pipeline completo sin GPU ni pesos y (2) demostrar el
conteo con un error medible exactamente. No sustituye a los datos reales del
proyecto: es una herramienta de verificación.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.counter import DOWN, UP
from ..detection.detector import Detection

CLASSES = ("auto", "moto", "microbús", "camión")
BODY_COLORS = {
    "auto": [(70, 120, 210), (200, 200, 200), (60, 60, 65), (150, 170, 90)],
    "moto": [(40, 40, 220), (30, 160, 230), (200, 200, 40)],
    "microbús": [(180, 120, 40), (60, 160, 190), (220, 220, 220)],
    "camión": [(40, 90, 160), (170, 170, 170)],
}
BASE_SIZE = {  # ancho, alto en píxeles con escala 1
    "auto": (58.0, 34.0),
    "moto": (20.0, 32.0),
    "microbús": (68.0, 46.0),
    "camión": (72.0, 52.0),
}


@dataclass
class SyntheticVehicle:
    track_id: int
    cls_name: str
    lane_u: float          # posición lateral normalizada (-1 = borde izq.)
    y0: float              # y del punto de contacto en t=0
    vy: float              # px/s (positivo = baja, hacia la cámara)
    color: tuple[int, int, int] = (200, 200, 200)

    @property
    def direction(self) -> str:
        return DOWN if self.vy > 0 else UP


@dataclass
class SyntheticScene:
    width: int = 960
    height: int = 540
    duration_s: float = 12.0
    line_y_norm: float = 0.62
    horizon_norm: float = 0.30
    seed: int = 7
    vehicles: list[SyntheticVehicle] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.line_y = self.line_y_norm * self.height
        self.horizon = self.horizon_norm * self.height
        if not self.vehicles:
            self.vehicles = self._generate()

    # -------------------------------------------------------------- geometría
    def _road_center(self) -> float:
        return self.width / 2.0

    def _lane_x(self, lane_u: float, y: float) -> float:
        depth = max(0.0, min(1.0, (y - self.horizon) / (self.height - self.horizon)))
        half = self.width * (0.10 + 0.38 * depth)
        return self._road_center() + lane_u * half

    def _scale(self, y: float) -> float:
        depth = max(0.0, min(1.0, (y - self.horizon) / (self.height - self.horizon)))
        return 0.28 + 0.72 * depth

    def bbox(self, vehicle: SyntheticVehicle, time_s: float) -> tuple[float, float, float, float]:
        y = vehicle.y0 + vehicle.vy * time_s
        x = self._lane_x(vehicle.lane_u, y)
        scale = self._scale(y)
        base_w, base_h = BASE_SIZE[vehicle.cls_name]
        w, h = base_w * scale, base_h * scale
        return (x - w / 2.0, y - h, x + w / 2.0, y)

    def detections(self, time_s: float) -> list[Detection]:
        result = []
        for vehicle in self.vehicles:
            y = vehicle.y0 + vehicle.vy * time_s
            if y < self.horizon + 2 or y > self.height + 40:
                continue
            bbox = self.bbox(vehicle, time_s)
            if bbox[2] < 0 or bbox[0] > self.width:
                continue
            result.append(
                Detection(
                    bbox=bbox,
                    conf=0.99,
                    cls_id=CLASSES.index(vehicle.cls_name),
                    cls_name=vehicle.cls_name,
                    track_id=vehicle.track_id,
                )
            )
        return result

    # ----------------------------------------------------------------- verdad
    def crossing_time(self, vehicle: SyntheticVehicle) -> float | None:
        if abs(vehicle.vy) < 1e-9:
            return None
        t = (self.line_y - vehicle.y0) / vehicle.vy
        return t if 0.0 <= t <= self.duration_s else None

    def expected_events(self) -> list[dict[str, Any]]:
        events = []
        for vehicle in self.vehicles:
            t = self.crossing_time(vehicle)
            if t is None:
                continue
            x = self._lane_x(vehicle.lane_u, self.line_y)
            events.append(
                {
                    "track_id": vehicle.track_id,
                    "class": vehicle.cls_name,
                    "direction": vehicle.direction,
                    "time_s": round(t, 3),
                    "x": round(x, 2),
                }
            )
        return sorted(events, key=lambda e: e["time_s"])

    def expected_counts(self) -> dict[str, dict[str, dict[str, int]]]:
        counts: dict[str, dict[str, dict[str, int]]] = {
            "linea_principal": {DOWN: {}, UP: {}}
        }
        for event in self.expected_events():
            bucket = counts["linea_principal"][event["direction"]]
            bucket[event["class"]] = bucket.get(event["class"], 0) + 1
        return counts

    def expected_totals(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for directions in self.expected_counts().values():
            for classes in directions.values():
                for name, value in classes.items():
                    totals[name] = totals.get(name, 0) + value
        return dict(sorted(totals.items()))

    # ------------------------------------------------------------- generación
    def _generate(self) -> list[SyntheticVehicle]:
        rng = random.Random(self.seed)
        lanes = [(-0.58, 1), (-0.22, 1), (0.22, -1), (0.58, -1)]
        vehicles: list[SyntheticVehicle] = []
        track_id = 1
        for lane_u, sign in lanes:
            count = rng.randint(3, 4)
            base_times = np.linspace(0.8, self.duration_s - 1.2, count)
            for slot in base_times:
                cls_name = rng.choices(CLASSES, weights=[0.58, 0.20, 0.16, 0.06])[0]
                speed = {
                    "auto": rng.uniform(95, 140),
                    "moto": rng.uniform(120, 165),
                    "microbús": rng.uniform(70, 100),
                    "camión": rng.uniform(70, 95),
                }[cls_name]
                t_cross = float(slot) + rng.uniform(-0.35, 0.35)
                t_cross = max(0.6, min(self.duration_s - 0.6, t_cross))
                vy = sign * speed
                y0 = self.line_y - vy * t_cross
                vehicles.append(
                    SyntheticVehicle(
                        track_id=track_id,
                        cls_name=cls_name,
                        lane_u=lane_u + rng.uniform(-0.03, 0.03),
                        y0=y0,
                        vy=vy,
                        color=rng.choice(BODY_COLORS[cls_name]),
                    )
                )
                track_id += 1
        return vehicles

    # -------------------------------------------------------------- render
    def _background(self) -> np.ndarray:
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Cielo
        for y in range(int(self.horizon)):
            ratio = y / max(1, self.horizon)
            color = (int(190 + 30 * ratio), int(150 + 40 * ratio), int(110 + 40 * ratio))
            cv2.line(img, (0, y), (self.width, y), color, 1)
        # Vegetación
        cv2.rectangle(img, (0, int(self.horizon)), (self.width, self.height), (70, 120, 70), -1)
        # Asfalto (trapecio)
        road = np.array(
            [
                [self.width * 0.34, self.horizon],
                [self.width * 0.66, self.horizon],
                [self.width * 1.05, self.height],
                [-self.width * 0.05, self.height],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [road], (78, 78, 82))
        # Líneas de carril
        for u in (-0.80, -0.40, 0.0, 0.40, 0.80):
            pts = []
            for y in range(int(self.horizon) + 2, self.height, 12):
                pts.append((int(self._lane_x(u, y)), y))
            for i in range(0, len(pts) - 1, 2):
                cv2.line(img, pts[i], pts[i + 1], (220, 220, 220), 2, cv2.LINE_AA)
        # Línea central doble continua
        for u in (-0.02, 0.02):
            pts = [(int(self._lane_x(u, y)), y) for y in range(int(self.horizon) + 2, self.height, 6)]
            for i in range(len(pts) - 1):
                cv2.line(img, pts[i], pts[i + 1], (40, 190, 230), 2, cv2.LINE_AA)
        return img

    def render(self, time_s: float) -> np.ndarray:
        img = self._background()
        for vehicle in sorted(self.vehicles, key=lambda v: v.y0 + v.vy * time_s):
            y = vehicle.y0 + vehicle.vy * time_s
            if y < self.horizon or y > self.height + 60:
                continue
            bbox = self.bbox(vehicle, time_s)
            self._draw_vehicle(img, bbox, vehicle)
        return img

    def _draw_vehicle(
        self, img: np.ndarray, bbox: tuple[float, float, float, float], vehicle: SyntheticVehicle
    ) -> None:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        w, h = x2 - x1, y2 - y1
        if w < 4 or h < 4:
            return
        color = vehicle.color
        dark = tuple(int(c * 0.55) for c in color)
        light = tuple(min(255, int(c * 1.25)) for c in color)

        # Sombra
        cv2.ellipse(
            img,
            (int((x1 + x2) / 2), y2),
            (max(2, int(w * 0.55)), max(2, int(h * 0.18))),
            0, 0, 360, (45, 45, 45), -1, cv2.LINE_AA,
        )

        if vehicle.cls_name == "moto":
            cv2.circle(img, (int((x1 + x2) / 2), y2 - int(h * 0.12)), max(2, int(w * 0.45)), (25, 25, 25), -1)
            cv2.rectangle(img, (x1 + w // 3, y1 + h // 3), (x2 - w // 3, y2 - h // 4), color, -1)
            cv2.circle(img, (int((x1 + x2) / 2), y1 + int(h * 0.28)), max(2, int(w * 0.32)), (30, 30, 30), -1)
            return

        radius = max(2, min(6, h // 5))
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1)

        if vehicle.cls_name == "auto":
            cv2.rectangle(
                img,
                (x1 + int(w * 0.16), y1 + int(h * 0.12)),
                (x2 - int(w * 0.16), y1 + int(h * 0.52)),
                light, -1,
            )
            cv2.rectangle(
                img,
                (x1 + int(w * 0.10), y1 + int(h * 0.55)),
                (x2 - int(w * 0.10), y1 + int(h * 0.72)),
                dark, -1,
            )
        elif vehicle.cls_name == "microbús":
            cv2.rectangle(
                img,
                (x1 + int(w * 0.08), y1 + int(h * 0.14)),
                (x2 - int(w * 0.08), y1 + int(h * 0.44)),
                light, -1,
            )
            cv2.line(
                img,
                (x1 + int(w * 0.08), y1 + int(h * 0.62)),
                (x2 - int(w * 0.08), y1 + int(h * 0.62)),
                dark, max(1, h // 18),
            )
        elif vehicle.cls_name == "camión":
            cv2.rectangle(
                img,
                (x1 + int(w * 0.05), y1 + int(h * 0.08)),
                (x2 - int(w * 0.32), y1 + int(h * 0.85)),
                light, -1,
            )
            cv2.rectangle(
                img,
                (x2 - int(w * 0.30), y1 + int(h * 0.30)),
                (x2 - int(w * 0.04), y2 - int(h * 0.10)),
                dark, -1,
            )

        # Luces
        cv2.circle(img, (x1 + int(w * 0.16), y2 - int(h * 0.18)), max(1, w // 22), (210, 230, 255), -1)
        cv2.circle(img, (x2 - int(w * 0.16), y2 - int(h * 0.18)), max(1, w // 22), (210, 230, 255), -1)


class SyntheticDetector:
    """Detector perfecto sobre la escena sintética (sin ML)."""

    def __init__(self, scene: SyntheticScene) -> None:
        self.scene = scene

    def track(self, frame: np.ndarray, time_s: float) -> list[Detection]:
        return self.scene.detections(time_s)

    def reset(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "synthetic",
            "weights": "ground-truth",
            "imgsz": None,
            "conf": 1.0,
            "device": "cpu",
            "tracker": "oracle",
            "vehicles": len(self.scene.vehicles),
        }


def write_synthetic_demo(
    out_dir: str | Path,
    duration_s: float = 12.0,
    fps: int = 25,
    width: int = 960,
    height: int = 540,
    seed: int = 7,
    line_y: float = 0.62,
) -> dict[str, Any]:
    """Genera video sintético, verdad de referencia y plantilla de conteo manual."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = SyntheticScene(
        width=width,
        height=height,
        duration_s=duration_s,
        line_y_norm=line_y,
        seed=seed,
    )
    video_path = out_dir / "synthetic_traffic.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("No se pudo crear el video sintético (codec mp4v)")
    frames = int(round(duration_s * fps))
    for index in range(frames):
        writer.write(scene.render(index / fps))
    writer.release()

    events = scene.expected_events()
    totals = scene.expected_totals()
    (out_dir / "ground_truth.json").write_text(
        json.dumps(
            {
                "scene": {
                    "width": width,
                    "height": height,
                    "duration_s": duration_s,
                    "fps": fps,
                    "line_y": line_y,
                    "seed": seed,
                },
                "events": events,
                "counts": scene.expected_counts(),
                "totals_by_class": totals,
                "total": sum(totals.values()),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with (out_dir / "manual_count.csv").open("w", newline="", encoding="utf-8") as fh:
        writer_csv = csv.writer(fh)
        writer_csv.writerow(["class", "count", "notes"])
        for name, value in totals.items():
            writer_csv.writerow([name, value, "verdad sintética"])
        writer_csv.writerow(["total", sum(totals.values()), "verdad sintética"])

    cv2.imwrite(str(out_dir / "preview.jpg"), scene.render(duration_s / 2))
    return {
        "scene": scene,
        "video": video_path,
        "ground_truth": out_dir / "ground_truth.json",
        "manual_count": out_dir / "manual_count.csv",
        "totals": totals,
        "total": sum(totals.values()),
    }
