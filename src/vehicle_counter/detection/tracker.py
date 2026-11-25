"""Tracker IoU de respaldo, sin dependencia de Ultralytics.

Útil para pruebas deterministas y para correr en equipos donde no se puede
instalar ultralytics. Para el demo real se recomienda ByteTrack (mejor manejo
de oclusiones), que ya viene integrado en YOLO26.
"""

from __future__ import annotations

from dataclasses import dataclass

from .detector import Detection


def iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    last_frame: int
    hits: int = 1


class IouTracker:
    """Asignación voraz por IoU con memoria de tracks perdidos."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._frame = 0

    def update(self, detections: list[Detection]) -> list[Detection]:
        self._frame += 1
        self._prune()

        candidates: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for track_id, track in self._tracks.items():
                score = iou(det.bbox, track.bbox)
                if score >= self.iou_threshold:
                    candidates.append((score, det_idx, track_id))
        candidates.sort(reverse=True)

        assigned_dets: set[int] = set()
        assigned_tracks: set[int] = set()
        for score, det_idx, track_id in candidates:
            if det_idx in assigned_dets or track_id in assigned_tracks:
                continue
            detections[det_idx].track_id = track_id
            track = self._tracks[track_id]
            track.bbox = detections[det_idx].bbox
            track.last_frame = self._frame
            track.hits += 1
            assigned_dets.add(det_idx)
            assigned_tracks.add(track_id)

        for det_idx, det in enumerate(detections):
            if det_idx in assigned_dets:
                continue
            track_id = self._next_id
            self._next_id += 1
            det.track_id = track_id
            self._tracks[track_id] = _Track(
                track_id=track_id, bbox=det.bbox, last_frame=self._frame
            )

        return detections

    def _prune(self) -> None:
        stale = [
            track_id
            for track_id, track in self._tracks.items()
            if self._frame - track.last_frame > self.max_age
        ]
        for track_id in stale:
            del self._tracks[track_id]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._frame = 0
