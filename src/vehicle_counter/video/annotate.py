"""Dibujo del video anotado: cajas, IDs, línea virtual y HUD."""

from __future__ import annotations

import math
import unicodedata

import cv2
import numpy as np

from ..core.counter import Counts, CrossingEvent, Track
from ..detection.detector import Detection
from ..core.geometry import Line

# Colores BGR por clase.
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "auto": (90, 200, 90),
    "moto": (0, 165, 255),
    "microbús": (60, 90, 235),
    "camión": (235, 160, 40),
}
DEFAULT_COLOR = (200, 200, 200)
LINE_COLOR = (0, 235, 255)
HUD_BG = (28, 28, 28)
WHITE = (245, 245, 245)
GREY = (170, 170, 170)


def class_color(name: str) -> tuple[int, int, int]:
    return CLASS_COLORS.get(name, DEFAULT_COLOR)


def ascii_text(text: str) -> str:
    """El font Hershey de OpenCV no soporta acentos: los eliminamos al dibujar."""
    normalized = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def ascii_slug(text: str) -> str:
    """Nombre de archivo seguro en ASCII (Windows/OpenCV falla con acentos)."""
    plain = ascii_text(text).lower()
    safe = "".join(ch if ch.isalnum() else "_" for ch in plain)
    return "_".join(part for part in safe.split("_") if part) or "clase"


def _scale(frame: np.ndarray) -> float:
    return max(0.45, frame.shape[1] / 1280.0)


def _text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame, ascii_text(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def _filled_label(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = WHITE,
) -> None:
    text = ascii_text(text)
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    pad = max(2, int(3 * scale))
    cv2.rectangle(frame, (x, y - th - pad), (x + tw + pad, y + baseline + pad), bg, -1)
    cv2.putText(
        frame, text, (x + pad // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA
    )


def draw_detection(
    frame: np.ndarray,
    detection: Detection,
    counted: bool = False,
    show_conf: bool = True,
) -> None:
    """Caja con esquinas resaltadas y etiqueta ``#id clase conf``."""
    x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox)
    color = class_color(detection.cls_name)
    scale = _scale(frame)
    thickness = max(1, int(2 * scale))

    # Esquinas (estilo detector moderno) en lugar de rectángulo completo.
    length = max(8, int(min(x2 - x1, y2 - y1) * 0.22))
    segments = [
        ((x1, y1), (x1 + length, y1)),
        ((x1, y1), (x1, y1 + length)),
        ((x2, y1), (x2 - length, y1)),
        ((x2, y1), (x2, y1 + length)),
        ((x1, y2), (x1 + length, y2)),
        ((x1, y2), (x1, y2 - length)),
        ((x2, y2), (x2 - length, y2)),
        ((x2, y2), (x2, y2 - length)),
    ]
    for start, end in segments:
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    label = f"#{detection.track_id} {detection.cls_name}"
    if show_conf:
        label += f" {detection.conf:.2f}"
    if counted:
        label = "OK " + label

    text_scale = 0.5 * scale
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, 1)
    top = y1 - th - baseline - 4
    if top < 0:
        top = y2 + 4
    _filled_label(frame, label, (x1, top + th), text_scale, color, (20, 20, 20))


def draw_trail(
    frame: np.ndarray, points: list[tuple[float, float]], color: tuple[int, int, int]
) -> None:
    if len(points) < 2:
        return
    pts = np.array([[int(x), int(y)] for x, y in points], dtype=np.int32)
    cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)


def _dashed_line(
    frame: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 22,
    gap: int = 14,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    total = math.hypot(x2 - x1, y2 - y1)
    if total < 1:
        return
    ux, uy = (x2 - x1) / total, (y2 - y1) / total
    pos = 0.0
    while pos < total:
        end = min(pos + dash, total)
        start_pt = (int(x1 + ux * pos), int(y1 + uy * pos))
        end_pt = (int(x1 + ux * end), int(y1 + uy * end))
        cv2.line(frame, start_pt, end_pt, color, thickness, cv2.LINE_AA)
        pos += dash + gap


def draw_line(
    frame: np.ndarray,
    line: Line,
    line_counts: dict[str, dict[str, int]] | None = None,
    show_arrows: bool = True,
) -> None:
    """Dibuja la línea, su nombre y los conteos por sentido."""
    scale = _scale(frame)
    thickness = max(2, int(3 * scale))
    p1 = (int(line.p1[0]), int(line.p1[1]))
    p2 = (int(line.p2[0]), int(line.p2[1]))

    # Sombra para contraste sobre asfalto claro u oscuro.
    cv2.line(frame, (p1[0] + 2, p1[1] + 2), (p2[0] + 2, p2[1] + 2), (20, 20, 20), thickness + 2)
    _dashed_line(frame, p1, p2, LINE_COLOR, thickness)
    cv2.circle(frame, p1, thickness + 2, LINE_COLOR, -1)
    cv2.circle(frame, p2, thickness + 2, LINE_COLOR, -1)

    down = int(sum((line_counts or {}).get("down", {}).values()))
    up = int(sum((line_counts or {}).get("up", {}).values()))
    label = f"{line.name.replace('_', ' ')}: {down + up}  (v {down} / ^ {up})"
    _filled_label(frame, label, (p1[0], max(20, p1[1] - int(10 * scale))), 0.55 * scale, (40, 40, 40))

    if show_arrows:
        nx, ny = line.unit_normal()
        arrow_len = int(55 * scale)
        for fraction, direction, sign in ((0.30, "down", 1.0), (0.70, "up", -1.0)):
            mx = int(p1[0] + (p2[0] - p1[0]) * fraction)
            my = int(p1[1] + (p2[1] - p1[1]) * fraction)
            tip = (int(mx + nx * arrow_len * sign), int(my + ny * arrow_len * sign))
            cv2.arrowedLine(frame, (mx, my), tip, LINE_COLOR, thickness, cv2.LINE_AA, tipLength=0.35)
            label = line.direction_labels.get(direction, direction).replace("_", " ")
            _text(frame, label, (tip[0] + 6, tip[1]), 0.45 * scale, LINE_COLOR)


def draw_hud(
    frame: np.ndarray,
    totals: dict[str, int],
    total: int,
    line_counts: dict[str, dict[str, dict[str, int]]] | None = None,
    model_label: str = "",
    fps: float | None = None,
) -> None:
    """Panel semitransparente con conteos por clase y total."""
    scale = _scale(frame)
    width = int(300 * scale)
    line_h = int(30 * scale)
    rows = max(1, len(totals)) + 3
    height = int(20 * scale) + rows * line_h
    x0, y0 = int(18 * scale), int(18 * scale)
    x1, y1 = x0 + width, y0 + height

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), HUD_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (80, 80, 80), 1, cv2.LINE_AA)

    pad = int(12 * scale)
    y = y0 + int(24 * scale)
    _text(frame, "CONTEO DE VEHICULOS", (x0 + pad, y), 0.52 * scale, LINE_COLOR, 1)
    y += line_h

    for cls_name in sorted(totals, key=lambda c: (-totals[c], c)):
        color = class_color(cls_name)
        cv2.rectangle(
            frame,
            (x0 + pad, y - int(12 * scale)),
            (x0 + pad + int(12 * scale), y),
            color,
            -1,
        )
        _text(frame, cls_name, (x0 + pad + int(20 * scale), y), 0.55 * scale, WHITE, 1)
        count_text = str(totals[cls_name])
        (tw, _), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 1)
        _text(
            frame,
            count_text,
            (x1 - pad - tw, y),
            0.6 * scale,
            color,
            2,
        )
        y += line_h

    cv2.line(frame, (x0 + pad, y - int(10 * scale)), (x1 - pad, y - int(10 * scale)), (90, 90, 90), 1)
    y += int(6 * scale)
    _text(frame, "TOTAL", (x0 + pad, y), 0.6 * scale, WHITE, 1)
    total_text = str(total)
    (tw, _), _ = cv2.getTextSize(total_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75 * scale, 2)
    _text(frame, total_text, (x1 - pad - tw, y), 0.75 * scale, LINE_COLOR, 2)

    y += line_h
    meta = []
    if model_label:
        meta.append(model_label)
    if fps is not None:
        meta.append(f"{fps:.1f} FPS")
    if meta:
        _text(frame, "  |  ".join(meta), (x0 + pad, y), 0.42 * scale, GREY, 1)


def draw_crossing_flash(frame: np.ndarray, events: list[CrossingEvent]) -> None:
    """Resalta el punto de cruce durante el cuadro en que ocurre."""
    scale = _scale(frame)
    for event in events:
        x, y = int(event.point[0]), int(event.point[1])
        cv2.circle(frame, (x, y), int(9 * scale), LINE_COLOR, 2, cv2.LINE_AA)
        cv2.circle(frame, (x, y), int(3 * scale), LINE_COLOR, -1, cv2.LINE_AA)
