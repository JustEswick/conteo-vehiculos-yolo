"""Genera un dataset YOLO sintético (3 clases) para probar el entrenamiento.

ADVERTENCIA: este dataset es solo una prueba de humo del pipeline de
entrenamiento. Las métricas que se obtengan con él **no** son resultados del
proyecto: los resultados reales requieren ~150 cuadros etiquetados de tu video.

Genera 5 "sesiones" (semillas distintas) de 30 cuadros cada una, divide por
sesión (sin fuga) y escribe ``data.yaml``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vehicle_counter.dataset.dataset import (  # noqa: E402
    assign_splits,
    leakage_report,
    materialize_dataset,
    split_by_session,
)
from vehicle_counter.dataset.synthetic import SyntheticScene  # noqa: E402

CLASSES = ("auto", "moto", "microbús")


def _to_yolo(bbox: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(width - 1.0, x1))
    y1 = max(0.0, min(height - 1.0, y1))
    x2 = max(0.0, min(width - 1.0, x2))
    y2 = max(0.0, min(height - 1.0, y2))
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return cx, cy, w, h


def build(out_dir: Path, sessions: int, frames_per_session: int, width: int, height: int, duration: float, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = out_dir / "_staging"
    if staging.exists():
        shutil.rmtree(staging)
    images_dir = staging / "images"
    labels_dir = staging / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    stats: dict[str, int] = {c: 0 for c in CLASSES}
    for session_index in range(sessions):
        session = f"sesion{session_index + 1:02d}"
        scene = SyntheticScene(
            width=width,
            height=height,
            duration_s=duration,
            line_y_norm=0.62,
            seed=seed + 101 * session_index,
        )
        scene.vehicles = [v for v in scene.vehicles if v.cls_name in CLASSES]
        times = np.linspace(0.3, duration - 0.3, frames_per_session)
        for frame_index, t in enumerate(times):
            stem = f"{session}_{frame_index:05d}"
            image_path = images_dir / f"{stem}.jpg"
            cv2.imwrite(str(image_path), scene.render(float(t)))
            lines = []
            for det in scene.detections(float(t)):
                if det.cls_name not in CLASSES:
                    continue
                yolo = _to_yolo(det.bbox, width, height)
                if yolo is None:
                    continue
                cls_id = CLASSES.index(det.cls_name)
                lines.append(
                    "%d %.6f %.6f %.6f %.6f" % (cls_id, yolo[0], yolo[1], yolo[2], yolo[3])
                )
                stats[det.cls_name] += 1
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            rows.append({"session": session, "image": str(image_path), "time_s": round(float(t), 3)})

    session_split = split_by_session(
        [r["session"] for r in rows], train=0.6, val=0.2, test=0.2, seed=seed
    )
    assigned = assign_splits(rows, session_split)
    data_yaml = materialize_dataset(assigned, out_dir, class_names=CLASSES, labels_src=labels_dir)
    # El fondo sintético es idéntico entre sesiones, así que el hash perceptual
    # marca falsos positivos. La garantía anti-fuga aquí es el split por sesión.
    report = leakage_report(assigned, session_split, check_hashes=False)
    (out_dir / "leakage_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "stats.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "note": "Dataset sintético para prueba de humo del entrenamiento. No usar sus métricas como resultado del proyecto.",
                "images": len(rows),
                "instances_by_class": stats,
                "sessions": session_split,
                "leakage_ok": report["ok"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "README.md").write_text(
        "# Dataset sintético (prueba de humo)\n\n"
        "Imágenes generadas por `scripts/datos/make_synthetic_dataset.py` con la escena\n"
        "sintética del proyecto. Sirven **solo** para verificar que el pipeline de\n"
        "entrenamiento corre de principio a fin (data.yaml, etiquetas, split por\n"
        "sesión, curvas, validación). No son datos reales y sus métricas no cuentan\n"
        "como resultados del proyecto.\n\n"
        f"- Imágenes: {len(rows)}\n"
        f"- Clases: {', '.join(CLASSES)}\n"
        f"- Sesiones: {json.dumps(session_split, ensure_ascii=False)}\n"
        f"- Fuga de datos: {'ninguna' if report['ok'] else 'REVISAR'}\n",
        encoding="utf-8",
    )
    return {
        "data_yaml": str(data_yaml),
        "images": len(rows),
        "instances": stats,
        "sessions": session_split,
        "leakage_ok": report["ok"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/synthetic_dataset")
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--frames-per-session", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    summary = build(
        Path(args.out),
        args.sessions,
        args.frames_per_session,
        args.width,
        args.height,
        args.duration,
        args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
