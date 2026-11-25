from pathlib import Path

import cv2
import pytest

from vehicle_counter.core.config import AppConfig, CounterConfig
from vehicle_counter.core.counter import LineCounter, Track
from vehicle_counter.experiments.evaluate import evaluate_summary, load_manual_csv
from vehicle_counter.core.geometry import Line
from vehicle_counter.video.pipeline import probe_video, run_pipeline
from vehicle_counter.dataset.synthetic import SyntheticDetector, SyntheticScene, write_synthetic_demo


def _tracks(scene: SyntheticScene, time_s: float) -> list[Track]:
    return [
        Track.from_bbox(det.track_id, det.cls_name, det.bbox, det.conf)
        for det in scene.detections(time_s)
        if det.track_id is not None
    ]


def test_synthetic_expected_counts_are_consistent():
    scene = SyntheticScene(width=640, height=360, duration_s=10, seed=5)
    events = scene.expected_events()
    totals = scene.expected_totals()
    assert sum(totals.values()) == len(events)
    for event in events:
        assert event["direction"] in ("down", "up")
        assert 0.0 <= event["time_s"] <= scene.duration_s


def test_counter_matches_synthetic_ground_truth():
    scene = SyntheticScene(width=480, height=270, duration_s=8, seed=3)
    line = Line.from_normalized("linea_principal", (0.02, 0.62), (0.98, 0.62), 480, 270)
    counter = LineCounter(
        [line],
        CounterConfig(
            min_hits=1,
            hysteresis_px=1.0,
            dedup_radius_px=20.0,
            dedup_window_s=0.5,
            dedup_birth_window_s=0.6,
        ),
    )
    fps = 15
    for index in range(int(scene.duration_s * fps)):
        time_s = index / fps
        counter.update(index, time_s, _tracks(scene, time_s))

    assert counter.counts.totals_by_class() == scene.expected_totals()
    assert counter.counts.total() == len(scene.expected_events())


def test_pipeline_end_to_end_with_synthetic_video(tmp_path: Path):
    demo = write_synthetic_demo(
        tmp_path / "demo", duration_s=3.0, fps=10, width=320, height=180, seed=11
    )
    scene = demo["scene"]
    config = AppConfig.from_dict(
        {
            "model": {"weights": "synthetic", "tracker": "none"},
            "video": {"process_width": 320, "stride": 1},
            "lines": [
                {
                    "name": "linea_principal",
                    "p1": [0.02, 0.62],
                    "p2": [0.98, 0.62],
                    "direction_labels": {"down": "entrada", "up": "salida"},
                }
            ],
            "counter": {
                "min_hits": 1,
                "hysteresis_px": 1.0,
                "dedup_radius_px": 20.0,
                "dedup_window_s": 0.5,
                "dedup_birth_window_s": 0.6,
            },
            "output": {
                "dir": str(tmp_path / "run"),
                "save_video": True,
                "save_events": True,
                "save_crops": False,
            },
        }
    )
    result = run_pipeline(
        demo["video"],
        config,
        detector=SyntheticDetector(scene),
        out_dir=tmp_path / "run",
        verbose=False,
    )
    assert result.summary["totals_by_class"] == scene.expected_totals()
    assert result.summary["events"] == len(scene.expected_events())
    assert result.summary_path.exists()
    assert result.events_path is not None and result.events_path.exists()
    assert result.output_video is not None and result.output_video.exists()

    info = probe_video(result.output_video)
    assert info.width == 320
    assert info.frame_count >= 25

    manual = load_manual_csv(demo["manual_count"])
    evaluation = evaluate_summary(result.summary, manual)
    assert evaluation["overall"]["pct_error"] == 0.0
    assert evaluation["overall"]["pred"] == evaluation["overall"]["manual"]


def test_pipeline_rejects_missing_video(tmp_path: Path):
    config = AppConfig.from_dict({})
    with pytest.raises(FileNotFoundError):
        run_pipeline(tmp_path / "nope.mp4", config, out_dir=tmp_path / "out", verbose=False)
