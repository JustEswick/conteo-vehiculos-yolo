"""Experimentos de sensibilidad para el análisis de errores.

Ejecuta el mismo video con distintas líneas, stride, confianza y resolución y
guarda una tabla comparativa en ``outputs/analysis``. Sirve para explicar fallas
reales del conteo (no solo hipótesis).

Uso:
    python scripts/experimentos/run_error_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vehicle_counter.video.annotate import ascii_text  # noqa: E402
from vehicle_counter.core.config import load_config  # noqa: E402
from vehicle_counter.video.pipeline import run_pipeline  # noqa: E402

VIDEO = Path("data/external_videos/vehicles.mp4")
BASE_CONFIG = Path("configs/demo_vehicles.yaml")
OUT = Path("outputs/analysis")

VARIANTS: list[tuple[str, dict]] = [
    ("base", {}),
    ("linea_055", {"line_y": 0.55}),
    ("linea_065", {"line_y": 0.65}),
    ("stride_3", {"stride": 3}),
    ("stride_5", {"stride": 5}),
    ("conf_010", {"conf": 0.10}),
    ("conf_050", {"conf": 0.50}),
    ("ancho_640", {"width": 640}),
    ("imgsz_640", {"imgsz": 640}),
]


def apply(config, options: dict):
    for key, value in options.items():
        if key == "line_y":
            for line in config.lines:
                line.p1 = (line.p1[0], value)
                line.p2 = (line.p2[0], value)
        elif key == "width":
            config.video.process_width = int(value)
        elif key == "stride":
            config.video.stride = int(value)
        elif key == "conf":
            config.model.conf = float(value)
        elif key == "imgsz":
            config.model.imgsz = int(value)
    config.output.save_video = False
    config.output.save_crops = False
    return config


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, options in VARIANTS:
        config = apply(load_config(BASE_CONFIG), options)
        config.output.dir = str(OUT / name)
        print(f"\n=== {name} {options} ===")
        result = run_pipeline(VIDEO, config, out_dir=config.output.dir, verbose=False)
        summary = result.summary
        row = {
            "variant": name,
            "options": options,
            "line_y": config.lines[0].p1[1],
            "stride": config.video.stride,
            "conf": config.model.conf,
            "width": config.video.process_width,
            "imgsz": config.model.imgsz,
            "total": summary["total"],
            "totals_by_class": summary["totals_by_class"],
            "events": summary["events"],
            "suppressed": summary["suppressed_duplicates"],
            "processing_fps": summary["processed"]["processing_fps"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    (OUT / "sensitivity.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Sensibilidad del conteo (video real, YOLO26n)",
        "",
        "| Variante | Línea y | Stride | Conf | Ancho | Total | Auto | Camión | Eventos | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cls = row["totals_by_class"]
        lines.append(
            f"| {row['variant']} | {row['line_y']:.2f} | {row['stride']} | {row['conf']:.2f} | "
            f"{row['width']} | {row['total']} | {cls.get('auto', 0)} | {cls.get('camión', 0)} | "
            f"{row['events']} | {row['processing_fps']:.1f} |"
        )
    lines += [
        "",
        "> Cada fila procesa los 538 cuadros del clip. La variante `base` usa la",
        "> configuración del demo (línea 0.60, conf 0.25, 1280 px, imgsz 960).",
    ]
    (OUT / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Cuadro del inicio para documentar el caso límite del camión.
    cap = cv2.VideoCapture(str(VIDEO))
    ok, frame = cap.read()
    cap.release()
    if ok:
        h, w = frame.shape[:2]
        scale = 1280 / w
        small = cv2.resize(frame, (1280, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        ly = int(round(0.60 * small.shape[0]))
        cv2.line(small, (0, ly), (small.shape[1], ly), (0, 235, 255), 3)
        cv2.putText(
            small,
            ascii_text("t=0: el camion ya cruzo la linea"),
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(OUT / "boundary_t0.jpg"), small)

    print(f"\nTabla: {OUT / 'sensitivity.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
