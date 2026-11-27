"""Anonimización del video anotado y de los recortes: placas y personas.

COCO no tiene una clase "placa", así que las placas se ocultan con una **heurística
geométrica**: se pixela la franja inferior de cada caja de vehículo, que es donde van
las placas delanteras y traseras de autos, motos y microbuses. Las personas sí las
detecta YOLO (clase ``person`` de COCO) y se pixelan completas.

Es una protección práctica, no una garantía: una placa muy alta en la carrocería o
una persona que YOLO no detecte pueden quedar visibles. Revisa el video antes de
publicarlo.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

BBox = tuple[float, float, float, float]

PRIVACY_MODES = ("none", "plates", "persons", "plates_persons")


def wants_plates(mode: str) -> bool:
    return mode in ("plates", "plates_persons")


def wants_persons(mode: str) -> bool:
    return mode in ("persons", "plates_persons")


def plate_region(bbox: BBox, band: float = 0.45, width: float = 0.9) -> BBox:
    """Franja inferior-central de una caja de vehículo donde suele estar la placa.

    ``band`` es la fracción de la altura (desde abajo) y ``width`` la fracción del
    ancho (centrada) que se ocultan.
    """
    x1, y1, x2, y2 = bbox
    h = max(0.0, y2 - y1)
    w = max(0.0, x2 - x1)
    margin = w * (1.0 - width) / 2.0
    return (x1 + margin, y2 - h * band, x2 - margin, y2)


def pixelate_regions(frame: np.ndarray, regions: Iterable[BBox], block: int = 12) -> int:
    """Pixela in situ cada región de ``frame``; devuelve cuántas se modificaron."""
    import cv2

    height, width = frame.shape[:2]
    done = 0
    for x1, y1, x2, y2 in regions:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(width, int(round(x2))), min(height, int(round(y2)))
        if ix2 - ix1 < 2 or iy2 - iy1 < 2:
            continue
        roi = frame[iy1:iy2, ix1:ix2]
        small_w = max(1, (ix2 - ix1) // block)
        small_h = max(1, (iy2 - iy1) // block)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        frame[iy1:iy2, ix1:ix2] = cv2.resize(small, (ix2 - ix1, iy2 - iy1), interpolation=cv2.INTER_NEAREST)
        done += 1
    return done


def anonymize_frame(
    frame: np.ndarray,
    vehicle_boxes: Sequence[BBox],
    person_boxes: Sequence[BBox],
    mode: str,
    plate_band: float = 0.45,
) -> int:
    """Aplica el modo de privacidad a un cuadro (in situ)."""
    regions: list[BBox] = []
    if wants_plates(mode):
        regions.extend(plate_region(b, band=plate_band) for b in vehicle_boxes)
    if wants_persons(mode):
        regions.extend(person_boxes)
    return pixelate_regions(frame, regions) if regions else 0
