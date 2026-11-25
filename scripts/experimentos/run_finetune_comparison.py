"""Compara el modelo original (COCO) contra los modelos ajustados.

Corre el mismo video sintético con verdad conocida usando:

1. ``yolo26n.pt`` original (COCO, 80 clases mapeadas a auto/moto/microbús/camión).
2. ``synthetic_n/weights/best.pt`` ajustado (3 clases: auto/moto/microbús).
3. ``synthetic_s/weights/best.pt`` ajustado (3 clases: auto/moto/microbús).

Guarda ``outputs/analysis/finetune_comparison.{json,md}``. El video sintético
tiene 16 cruces conocidos: 10 autos, 4 motos y 2 camiones. La clase ``camión``
queda fuera del vocabulario del modelo ajustado, así que el total es la métrica
comparable principal; el desglose por clase se reporta con esa salvedad.

Uso:
    python scripts/experimentos/run_finetune_comparison.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vehicle_counter.core.config import load_config  # noqa: E402
from vehicle_counter.video.pipeline import run_pipeline  # noqa: E402

VIDEO = Path("outputs/synthetic/synthetic_traffic.mp4")
BASE_CONFIG = Path("configs/default.yaml")
OUT = Path("outputs/analysis")

MODELS: list[tuple[str, str]] = [
    ("original_coco_n", "models/yolo26n.pt"),
    ("ajustado_n", "runs/detect/synthetic_n/weights/best.pt"),
    ("ajustado_s", "runs/detect/synthetic_s/weights/best.pt"),
]

GROUND_TRUTH = {"auto": 10, "moto": 4, "camión": 2, "microbús": 0}
GT_TOTAL = 16


def main() -> int:
    if not VIDEO.exists():
        raise SystemExit(
            f"Falta {VIDEO}. Genera el video con: python -m vehicle_counter synthetic"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, weights in MODELS:
        if not Path(weights).exists():
            print(f"[omitido] {name}: no existe {weights}")
            continue
        config = load_config(BASE_CONFIG)
        config.model.weights = weights
        config.model.imgsz = 640
        config.video.process_width = 960
        config.output.save_video = False
        config.output.save_crops = False
        config.output.dir = str(OUT / f"finetune_{name}")
        print(f"\n=== {name} ({weights}) ===")
        result = run_pipeline(VIDEO, config, out_dir=config.output.dir, verbose=False)
        summary = result.summary
        totals = summary["totals_by_class"]
        row = {
            "variant": name,
            "weights": weights,
            "total": summary["total"],
            "totals_by_class": totals,
            "events": summary["events"],
            "suppressed": summary["suppressed_duplicates"],
            "processing_fps": summary["processed"]["processing_fps"],
            "abs_error_total": abs(summary["total"] - GT_TOTAL),
            "pct_error_total": round(abs(summary["total"] - GT_TOTAL) / GT_TOTAL * 100, 2),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    payload = {
        "video": str(VIDEO),
        "ground_truth": GROUND_TRUTH,
        "ground_truth_total": GT_TOTAL,
        "models": rows,
        "note": (
            "El modelo ajustado solo conoce auto/moto/microbús; los camiones del "
            "video sintético se reparten entre auto y microbús. El total es la "
            "métrica comparable principal."
        ),
    }
    (OUT / "finetune_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Original (COCO) vs. ajustado — conteo en video sintético",
        "",
        f"Video: `{VIDEO}` · verdad conocida: **{GT_TOTAL}** cruces "
        "(10 auto, 4 moto, 2 camión).",
        "",
        "| Modelo | Pesos | Total | Auto | Moto | Microbús | Camión | Error total | FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cls = row["totals_by_class"]
        lines.append(
            f"| {row['variant']} | `{row['weights']}` | {row['total']} | "
            f"{cls.get('auto', 0)} | {cls.get('moto', 0)} | {cls.get('microbús', 0)} | "
            f"{cls.get('camión', 0)} | {row['pct_error_total']:.2f} % | "
            f"{row['processing_fps']:.1f} |"
        )
    lines += [
        "",
        "> El modelo ajustado se entrenó solo con `auto`, `moto` y `microbús`;",
        "> por eso no puede etiquetar `camión`. El **total** y el conteo de",
        "> auto/moto son las comparaciones válidas. La mejora esperada del ajuste",
        "> fino es no depender de las 80 clases de COCO para estas tres clases.",
    ]
    (OUT / "finetune_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nTabla: {OUT / 'finetune_comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
