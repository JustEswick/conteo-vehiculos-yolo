"""Lógica de conteo por cruce de línea, con anti-doble-conteo."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .config import CounterConfig
from .geometry import Line

Point = tuple[float, float]
BBox = tuple[float, float, float, float]

DOWN = "down"
UP = "up"


@dataclass
class Track:
    """Detección asociada a un ID de seguimiento."""

    track_id: int
    cls_name: str
    bbox: BBox
    conf: float
    point: Point

    @classmethod
    def from_bbox(
        cls,
        track_id: int,
        cls_name: str,
        bbox: BBox,
        conf: float,
        reference: str = "bottom_center",
    ) -> "Track":
        x1, y1, x2, y2 = bbox
        if reference == "center":
            point = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        else:
            point = ((x1 + x2) / 2.0, y2)
        return cls(track_id=track_id, cls_name=cls_name, bbox=bbox, conf=conf, point=point)


@dataclass
class CrossingEvent:
    line: str
    track_id: int
    cls_name: str
    direction: str
    direction_label: str
    frame: int
    time_s: float
    point: Point
    bbox: BBox
    conf: float
    suppressed: bool = False
    reason: str = ""  # por qué se suprimió: id_switch | reverse_crossing

    def as_row(self) -> dict[str, object]:
        x1, y1, x2, y2 = self.bbox
        return {
            "frame": self.frame,
            "time_s": round(self.time_s, 3),
            "line": self.line,
            "track_id": self.track_id,
            "class": self.cls_name,
            "direction": self.direction,
            "direction_label": self.direction_label,
            "conf": round(self.conf, 4),
            "x": round(self.point[0], 2),
            "y": round(self.point[1], 2),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2),
            "suppressed": self.suppressed,
            "reason": self.reason,
        }


class Counts:
    """Conteos anidados línea → sentido → clase."""

    def __init__(self, line_names: Iterable[str]) -> None:
        self.data: dict[str, dict[str, dict[str, int]]] = {
            name: {DOWN: {}, UP: {}} for name in line_names
        }

    def add(self, line: str, direction: str, cls_name: str, n: int = 1) -> None:
        bucket = self.data.setdefault(line, {DOWN: {}, UP: {}}).setdefault(direction, {})
        bucket[cls_name] = bucket.get(cls_name, 0) + n

    def get(self, line: str, direction: str, cls_name: str) -> int:
        return self.data.get(line, {}).get(direction, {}).get(cls_name, 0)

    def totals_by_class(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for directions in self.data.values():
            for classes in directions.values():
                for cls_name, count in classes.items():
                    totals[cls_name] = totals.get(cls_name, 0) + count
        return dict(sorted(totals.items()))

    def total(self) -> int:
        return sum(self.totals_by_class().values())

    def as_dict(self) -> dict[str, dict[str, dict[str, int]]]:
        return {
            line: {direction: dict(classes) for direction, classes in directions.items()}
            for line, directions in self.data.items()
        }


@dataclass
class _TrackState:
    side: int
    distance: float
    hits: int
    first_time: float
    last_time: float
    last_point: Point
    counted: set[str] = field(default_factory=set)


class LineCounter:
    """Cuenta cruces de línea con histéresis y deduplicación espaciotemporal.

    Reglas:
    * Cada track se cuenta como máximo una vez por línea (``count_once_per_line``);
      con ``count_once_per_line=False``, una vez por sentido.
    * El cruce se acepta solo si el track acumula ``min_hits`` cuadros.
    * Se exige ``hysteresis_px`` de distancia al otro lado para evitar temblores.
    * Si dos IDs distintos cruzan casi en el mismo punto y momento (cambio de ID
      del tracker tras una oclusión), el segundo se marca como duplicado.
    """

    def __init__(self, lines: Iterable[Line], config: CounterConfig | None = None) -> None:
        self.lines = {line.name: line for line in lines}
        if not self.lines:
            raise ValueError("Se requiere al menos una línea")
        self.config = config or CounterConfig()
        self.counts = Counts(self.lines.keys())
        self.events: list[CrossingEvent] = []
        self.suppressed: list[CrossingEvent] = []
        self.counted_track_ids: set[int] = set()
        self._states: dict[tuple[str, int], _TrackState] = {}
        self._recent: deque[CrossingEvent] = deque(maxlen=512)

    # ------------------------------------------------------------------ update
    def update(self, frame: int, time_s: float, tracks: Iterable[Track]) -> list[CrossingEvent]:
        """Procesa un cuadro y devuelve los cruces nuevos aceptados."""
        self._prune(time_s)
        tracks = list(tracks)
        active_ids = {track.track_id for track in tracks}
        new_events: list[CrossingEvent] = []

        for track in tracks:
            for line in self.lines.values():
                event = self._update_track(frame, time_s, track, line, active_ids)
                if event is not None and not event.suppressed:
                    new_events.append(event)

        return new_events

    def _update_track(
        self,
        frame: int,
        time_s: float,
        track: Track,
        line: Line,
        active_ids: set[int],
    ) -> CrossingEvent | None:
        key = (line.name, track.track_id)
        distance = line.distance(track.point)
        raw_side = 1 if distance > 0 else (-1 if distance < 0 else 0)

        state = self._states.get(key)
        if state is None:
            self._states[key] = _TrackState(
                side=raw_side,
                distance=distance,
                hits=1,
                first_time=time_s,
                last_time=time_s,
                last_point=track.point,
            )
            return None

        state.hits += 1
        state.last_time = time_s
        state.last_point = track.point
        state.distance = distance

        # Solo actualizamos el lado cuando el punto se alejó lo suficiente de la línea.
        new_side = raw_side if abs(distance) >= self.config.hysteresis_px else 0
        event: CrossingEvent | None = None

        if new_side != 0 and state.side != 0 and new_side != state.side:
            direction = DOWN if new_side > 0 else UP
            margin = self.config.segment_margin
            inside = -margin <= line.param(track.point) <= 1.0 + margin
            if state.hits >= self.config.min_hits and inside and direction not in state.counted:
                # Un vehículo cruza la línea una sola vez: si ya se contó en el otro
                # sentido, este "cruce de regreso" suele ser temblor de la caja sobre la
                # línea (no un vehículo nuevo). Se registra como suprimido para auditarlo.
                reverse = self.config.count_once_per_line and bool(state.counted)
                event = CrossingEvent(
                    line=line.name,
                    track_id=track.track_id,
                    cls_name=track.cls_name,
                    direction=direction,
                    direction_label=line.direction_labels.get(direction, direction),
                    frame=frame,
                    time_s=time_s,
                    point=track.point,
                    bbox=track.bbox,
                    conf=track.conf,
                )
                state.counted.add(direction)
                if reverse:
                    event.suppressed = True
                    event.reason = "reverse_crossing"
                    self.suppressed.append(event)
                elif self._is_duplicate(event, state, active_ids):
                    event.suppressed = True
                    event.reason = "id_switch"
                    self.suppressed.append(event)
                else:
                    self.events.append(event)
                    self.counts.add(line.name, direction, track.cls_name)
                    self.counted_track_ids.add(track.track_id)
                    self._recent.append(event)

        if new_side != 0:
            state.side = new_side

        return event

    def _is_duplicate(
        self, event: CrossingEvent, state: _TrackState, active_ids: set[int]
    ) -> bool:
        """Detecta un cambio de ID del tracker, no dos vehículos distintos.

        Un duplicado exige que:
        * el track anterior ya no esté activo (desapareció),
        * el track nuevo haya nacido poco después del cruce anterior,
        * el punto de cruce esté cerca y dentro de la ventana temporal.

        Dos vehículos consecutivos del mismo carril no se confunden porque el
        que va delante sigue visible, o porque el de atrás ya existía antes del
        cruce del primero.
        """
        window = self.config.dedup_window_s
        radius = self.config.dedup_radius_px
        birth_window = self.config.dedup_birth_window_s
        for previous in reversed(self._recent):
            if event.time_s - previous.time_s > window:
                break
            if previous.line != event.line or previous.direction != event.direction:
                continue
            if previous.track_id == event.track_id:
                continue
            if previous.track_id in active_ids:
                continue
            if state.first_time < previous.time_s - 0.1:
                continue
            if state.first_time - previous.time_s > birth_window:
                continue
            if math.dist(previous.point, event.point) <= radius:
                return True
        return False

    def _prune(self, time_s: float) -> None:
        stale = [
            key
            for key, state in self._states.items()
            if time_s - state.last_time > self.config.max_age_s
        ]
        for key in stale:
            del self._states[key]

    # ----------------------------------------------------------------- consulta
    def reset(self) -> None:
        self.counts = Counts(self.lines.keys())
        self.events.clear()
        self.suppressed.clear()
        self.counted_track_ids.clear()
        self._states.clear()
        self._recent.clear()

    def summary(self) -> dict[str, object]:
        return {
            "counts": self.counts.as_dict(),
            "totals_by_class": self.counts.totals_by_class(),
            "total": self.counts.total(),
            "events": len(self.events),
            "suppressed_duplicates": len(self.suppressed),
        }

    def events_rows(self) -> list[dict[str, object]]:
        return [event.as_row() for event in self.events]

    def suppressed_rows(self) -> list[dict[str, object]]:
        return [event.as_row() for event in self.suppressed]


def counts_from_mapping(
    data: Mapping[str, Mapping[str, Mapping[str, int]]]
) -> dict[str, dict[str, dict[str, int]]]:
    """Normaliza un dict de conteos (tolera llaves faltantes)."""
    result: dict[str, dict[str, dict[str, int]]] = {}
    for line, directions in data.items():
        result[str(line)] = {
            DOWN: {str(k): int(v) for k, v in dict(directions.get(DOWN, {})).items()},
            UP: {str(k): int(v) for k, v in dict(directions.get(UP, {})).items()},
        }
    return result
