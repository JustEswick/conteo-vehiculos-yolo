"""Geometría de la línea virtual: lado, distancia y proyección."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Point = tuple[float, float]


def signed_distance(p1: Point, p2: Point, point: Point) -> float:
    """Distancia con signo (px) del punto a la recta p1-p2.

    Convención: para una línea horizontal dibujada de izquierda a derecha,
    un punto **debajo** de la línea tiene distancia **positiva**.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        raise ValueError("La línea tiene longitud cero")
    cross = dx * (point[1] - p1[1]) - dy * (point[0] - p1[0])
    return cross / length


def projection_param(p1: Point, p2: Point, point: Point) -> float:
    """Parámetro t de la proyección del punto sobre el segmento (0 = p1, 1 = p2)."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        raise ValueError("La línea tiene longitud cero")
    return ((point[0] - p1[0]) * dx + (point[1] - p1[1]) * dy) / denom


@dataclass(frozen=True)
class Line:
    """Línea virtual en coordenadas de píxel."""

    name: str
    p1: Point
    p2: Point
    direction_labels: dict[str, str]

    @classmethod
    def from_normalized(
        cls,
        name: str,
        p1: tuple[float, float],
        p2: tuple[float, float],
        width: int,
        height: int,
        direction_labels: dict[str, str] | None = None,
    ) -> "Line":
        return cls(
            name=name,
            p1=(p1[0] * width, p1[1] * height),
            p2=(p2[0] * width, p2[1] * height),
            direction_labels=dict(direction_labels or {"down": "entrada", "up": "salida"}),
        )

    def distance(self, point: Point) -> float:
        return signed_distance(self.p1, self.p2, point)

    def param(self, point: Point) -> float:
        return projection_param(self.p1, self.p2, point)

    def contains(self, point: Point, margin: float = 0.0) -> bool:
        t = self.param(point)
        return -margin <= t <= 1.0 + margin

    @property
    def length(self) -> float:
        return math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])

    def midpoint(self) -> Point:
        return ((self.p1[0] + self.p2[0]) / 2.0, (self.p1[1] + self.p2[1]) / 2.0)

    def unit_normal(self) -> Point:
        """Normal unitaria que apunta hacia el lado positivo (debajo en líneas horizontales)."""
        dx = self.p2[0] - self.p1[0]
        dy = self.p2[1] - self.p1[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            raise ValueError("La línea tiene longitud cero")
        # (dx, dy) rotado -90° = (dy, -dx); para línea horizontal da (0, -1) → apunta arriba.
        # Queremos que apunte al lado positivo (abajo), así que usamos (-dy, dx).
        return (-dy / length, dx / length)

    def as_array(self) -> np.ndarray:
        return np.array([self.p1, self.p2], dtype=np.float32)
