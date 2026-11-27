"""Pipeline de procesamiento de video: detección, seguimiento, conteo y anotación."""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .privacy import anonymize_frame, wants_persons
from .annotate import (
    ascii_slug,
    class_color,
    draw_crossing_flash,
    draw_detection,
    draw_hud,
    draw_line,
    draw_trail,
)
from ..core.config import AppConfig, save_config
from ..core.counter import CrossingEvent, LineCounter, Track
from ..detection.detector import Detector, YoloDetector
from ..core.geometry import Line
from ..detection.tracker import IouTracker


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass
class PipelineResult:
    summary: dict[str, Any]
    events: list[CrossingEvent]
    output_video: Path | None
    summary_path: Path
    events_path: Path | None
    output_dir: Path
    suppressed: list[CrossingEvent] = field(default_factory=list)


def probe_video(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or fps > 240:
        fps = 25.0
    info = VideoInfo(
        path=str(path),
        fps=fps,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    )
    cap.release()
    return info


def build_lines(config: AppConfig, width: int, height: int) -> list[Line]:
    return [
        Line.from_normalized(
            name=line.name,
            p1=line.p1,
            p2=line.p2,
            width=width,
            height=height,
            direction_labels=line.direction_labels,
        )
        for line in config.lines
    ]


def _resize_frame(frame: np.ndarray, process_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if process_width <= 0 or width <= process_width:
        return frame
    scale = process_width / float(width)
    new_size = (int(round(width * scale)), int(round(height * scale)))
    new_size = (new_size[0] - new_size[0] % 2, new_size[1] - new_size[1] % 2)
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def _save_crop(
    frame: np.ndarray, event: CrossingEvent, out_dir: Path, index: int, padding: float = 0.35
) -> Path:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = event.bbox
    w, h = x2 - x1, y2 - y1
    px, py = w * padding, h * padding
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(width, int(x2 + px))
    cy2 = min(height, int(y2 + py))
    crop = frame[cy1:cy2, cx1:cx2].copy()
    safe_cls = ascii_slug(event.cls_name)
    path = out_dir / f"{index:04d}_{event.line}_{safe_cls}_id{event.track_id}_f{event.frame}.jpg"
    if crop.size:
        cv2.imwrite(str(path), crop)
    return path


def _write_events_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(
    video_path: str | Path,
    config: AppConfig,
    detector: Detector | None = None,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> PipelineResult:
    """Procesa un video completo y guarda video anotado, eventos y resumen."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"No existe el video: {video_path}")

    output_dir = Path(out_dir or config.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crossings"
    if config.output.save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)

    info = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")

    start_frame = int(round(config.video.start_s * info.fps))
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError("El video no contiene cuadros legibles")

    first = _resize_frame(first, config.video.process_width)
    out_h, out_w = first.shape[:2]
    lines = build_lines(config, out_w, out_h)

    fps = config.video.output_fps or (info.fps / config.video.stride if config.video.stride > 0 else info.fps)
    privacy_mode = config.output.privacy_blur
    detector = detector or YoloDetector(config.model, detect_persons=wants_persons(privacy_mode))
    model_tag = Path(str(detector.describe().get("weights", config.model.weights))).stem

    writer: cv2.VideoWriter | None = None
    output_video: Path | None = None
    if config.output.save_video:
        output_video = output_dir / f"{video_path.stem}_{model_tag}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*config.output.video_codec)
        writer = cv2.VideoWriter(str(output_video), fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            writer.release()
            writer = None
            output_video = None

    if hasattr(detector, "reset"):
        detector.reset()

    fallback_tracker = None
    if config.model.tracker == "iou":
        fallback_tracker = IouTracker()

    counter = LineCounter(lines, config.counter)
    trails: dict[int, deque[tuple[float, float]]] = defaultdict(
        lambda: deque(maxlen=config.output.trail_length)
    )

    end_frame = start_frame + config.video.max_frames if config.video.max_frames else None
    if config.video.duration_s is not None:
        duration_end = start_frame + int(round(config.video.duration_s * info.fps))
        end_frame = min(end_frame, duration_end) if end_frame else duration_end

    frame_idx = start_frame
    processed = 0
    saved_crops = 0
    t0 = time.perf_counter()

    frame = first
    while True:
        frame_ok = True
        if frame_idx > start_frame:
            frame_ok, frame = cap.read()
            if not frame_ok or frame is None:
                break
        frame = _resize_frame(frame, config.video.process_width)
        frame_idx_global = frame_idx
        frame_idx += 1

        if end_frame is not None and frame_idx_global >= end_frame:
            break
        if config.video.stride > 1 and (frame_idx_global - start_frame) % config.video.stride != 0:
            continue

        time_s = frame_idx_global / info.fps
        detections = detector.track(frame, time_s)
        if fallback_tracker is not None:
            detections = fallback_tracker.update(detections)

        tracks: list[Track] = []
        for det in detections:
            if det.track_id is None:
                continue
            tracks.append(
                Track.from_bbox(
                    track_id=det.track_id,
                    cls_name=det.cls_name,
                    bbox=det.bbox,
                    conf=det.conf,
                    reference=config.counter.reference_point,
                )
            )

        new_events = counter.update(frame_idx_global, time_s, tracks)

        if config.output.draw_trails:
            for det in detections:
                if det.track_id is not None:
                    trails[det.track_id].append(det.bottom_center)

        if privacy_mode != "none" and (
            (config.output.save_video and writer is not None) or (config.output.save_crops and new_events)
        ):
            anonymize_frame(
                frame,
                [det.bbox for det in detections],
                list(getattr(detector, "privacy_boxes", []) or []),
                privacy_mode,
                plate_band=config.output.plate_band,
            )

        if config.output.save_video and writer is not None:
            for det in detections:
                counted = det.track_id in counter.counted_track_ids if det.track_id is not None else False
                draw_detection(frame, det, counted=counted)
                if config.output.draw_trails and det.track_id is not None:
                    draw_trail(frame, list(trails[det.track_id]), class_color(det.cls_name))
            draw_crossing_flash(frame, new_events)
            for line in lines:
                draw_line(frame, line, counter.counts.data.get(line.name))
            draw_hud(
                frame,
                counter.counts.totals_by_class(),
                counter.counts.total(),
                line_counts=counter.counts.data,
                model_label=model_tag,
            )
            writer.write(frame)

        if config.output.save_crops and new_events:
            for event in new_events:
                _save_crop(frame, event, crops_dir, saved_crops)
                saved_crops += 1

        processed += 1
        if verbose and processed % 50 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  cuadro {frame_idx_global:5d} | {processed / elapsed:6.1f} fps | "
                f"eventos={len(counter.events)}"
            )

    cap.release()
    if writer is not None:
        writer.release()

    wall = time.perf_counter() - t0
    summary = {
        "video": {
            "path": str(video_path),
            "fps": info.fps,
            "frame_count": info.frame_count,
            "width": info.width,
            "height": info.height,
            "duration_s": round(info.duration_s, 3),
        },
        "processed": {
            "frames": processed,
            "start_s": config.video.start_s,
            "duration_s": config.video.duration_s,
            "stride": config.video.stride,
            "wall_time_s": round(wall, 3),
            "processing_fps": round(processed / wall, 2) if wall > 0 else None,
            "output_width": out_w,
            "output_height": out_h,
        },
        "model": detector.describe(),
        "lines_px": {
            line.name: {
                "p1": [round(line.p1[0], 2), round(line.p1[1], 2)],
                "p2": [round(line.p2[0], 2), round(line.p2[1], 2)],
                "direction_labels": line.direction_labels,
            }
            for line in lines
        },
        **counter.summary(),
        "output_video": str(output_video) if output_video else None,
        "config": config.to_dict(),
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_config(config, output_dir / "config_used.yaml")

    events_path: Path | None = None
    if config.output.save_events:
        events_path = output_dir / "events.csv"
        _write_events_csv(counter.events_rows(), events_path)
        _write_events_csv(counter.suppressed_rows(), output_dir / "suppressed.csv")

    if verbose:
        totals = counter.counts.totals_by_class()
        print("\nConteo final:", totals, "| total =", counter.counts.total())
        print("Duplicados suprimidos:", len(counter.suppressed))
        print("Resumen:", summary_path)
        if output_video:
            print("Video anotado:", output_video)

    return PipelineResult(
        summary=summary,
        events=list(counter.events),
        output_video=output_video,
        summary_path=summary_path,
        events_path=events_path,
        output_dir=output_dir,
        suppressed=list(counter.suppressed),
    )


def render_preview(
    video_path: str | Path,
    config: AppConfig,
    out_path: str | Path,
    time_s: float | None = None,
) -> Path:
    """Guarda un cuadro con la línea dibujada para ajustar coordenadas."""
    info = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if time_s is None:
        time_s = info.duration_s / 2.0 if info.duration_s else 0.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_s) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("No se pudo leer el cuadro de vista previa")
    frame = _resize_frame(frame, config.video.process_width)
    height, width = frame.shape[:2]
    for line in build_lines(config, width, height):
        draw_line(frame, line, {})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    return out_path
