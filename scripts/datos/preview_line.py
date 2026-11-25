"""Genera un cuadro con la línea dibujada para ajustar su posición."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vehicle_counter.core.config import load_config  # noqa: E402
from vehicle_counter.video.pipeline import probe_video, render_preview  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="data/external_videos/vehicles.mp4")
    parser.add_argument("--config", default="configs/demo_vehicles.yaml")
    parser.add_argument("--out", default="outputs/preview_line.jpg")
    parser.add_argument("--time", type=float, default=None, help="segundo del cuadro")
    parser.add_argument("--line-y", type=float, default=None)
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    config.video.process_width = args.width
    if args.line_y is not None:
        for line in config.lines:
            line.p1 = (line.p1[0], args.line_y)
            line.p2 = (line.p2[0], args.line_y)

    info = probe_video(args.video)
    out = render_preview(args.video, config, args.out, time_s=args.time)
    print(f"Video: {info.width}x{info.height} @ {info.fps:.2f} fps ({info.duration_s:.1f} s)")
    print(f"Vista previa: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
