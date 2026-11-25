"""Comparación del conteo automático contra el conteo manual."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

CANONICAL_CLASSES = ("auto", "moto", "microbús", "camión")


def pct_error(pred: float, gt: float) -> float:
    """Error porcentual absoluto.

    Si el conteo manual es 0: 0 % cuando la predicción también es 0 y 100 %
    cuando se inventó al menos un vehículo.
    """
    if gt == 0:
        return 0.0 if pred == 0 else 100.0
    return abs(pred - gt) / abs(gt) * 100.0


def compare_counts(
    predicted: Mapping[str, int],
    manual: Mapping[str, int],
    classes: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Un renglón por clase con error absoluto, con signo y porcentual."""
    names = set(predicted) | set(manual)
    if classes:
        names |= set(classes)
    rows: list[dict[str, Any]] = []
    for cls_name in sorted(names):
        pred = int(predicted.get(cls_name, 0))
        gt = int(manual.get(cls_name, 0))
        rows.append(
            {
                "class": cls_name,
                "pred": pred,
                "manual": gt,
                "abs_error": abs(pred - gt),
                "signed_error": pred - gt,
                "pct_error": round(pct_error(pred, gt), 2),
                "correct": min(pred, gt),
                "missed": max(0, gt - pred),
                "extra": max(0, pred - gt),
            }
        )
    return rows


def aggregate_totals(summary: Mapping[str, Any]) -> dict[str, int]:
    """Extrae el total por clase de un summary.json (tolera variantes)."""
    totals = summary.get("totals_by_class")
    if isinstance(totals, Mapping):
        return {str(k): int(v) for k, v in totals.items()}
    counts = summary.get("counts")
    if isinstance(counts, Mapping):
        result: dict[str, int] = {}
        for directions in counts.values():
            if not isinstance(directions, Mapping):
                continue
            for classes in directions.values():
                if not isinstance(classes, Mapping):
                    continue
                for cls_name, value in classes.items():
                    result[str(cls_name)] = result.get(str(cls_name), 0) + int(value)
        return result
    raise ValueError("El summary no contiene 'totals_by_class' ni 'counts'")


def load_manual_csv(path: str | Path) -> dict[str, int]:
    """Lee un CSV con columnas ``class`` y ``count`` (o ``clase``/``conteo``)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el conteo manual: {path}")
    result: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("El CSV manual no tiene encabezado (class,count)")
        field_map = {name.strip().lower(): name for name in reader.fieldnames}
        class_key = next(
            (field_map[k] for k in ("class", "clase", "tipo", "category") if k in field_map),
            None,
        )
        count_key = next(
            (field_map[k] for k in ("count", "conteo", "manual", "total", "n") if k in field_map),
            None,
        )
        if class_key is None or count_key is None:
            raise ValueError("El CSV manual debe tener columnas 'class' y 'count'")
        for row in reader:
            cls_name = (row.get(class_key) or "").strip()
            if not cls_name or cls_name.startswith("#"):
                continue
            if cls_name.lower() in ("total", "suma", "todos"):
                continue
            raw = (row.get(count_key) or "0").strip() or "0"
            try:
                result[cls_name] = int(float(raw))
            except ValueError as exc:
                raise ValueError(f"Conteo inválido para '{cls_name}': {raw}") from exc
    return result


def write_manual_template(path: str | Path, classes: tuple[str, ...] = CANONICAL_CLASSES) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class", "count", "notes"])
        for cls_name in classes:
            writer.writerow([cls_name, 0, ""])
    return path


def evaluate_summary(
    summary: Mapping[str, Any],
    manual: Mapping[str, int],
    classes: tuple[str, ...] = CANONICAL_CLASSES,
) -> dict[str, Any]:
    """Construye el reporte completo de evaluación."""
    predicted = aggregate_totals(summary)
    rows = compare_counts(predicted, manual, classes)
    total_pred = sum(row["pred"] for row in rows)
    total_gt = sum(row["manual"] for row in rows)
    abs_error = abs(total_pred - total_gt)
    per_class_pct = [row["pct_error"] for row in rows if row["manual"] > 0 or row["pred"] > 0]
    mape = sum(per_class_pct) / len(per_class_pct) if per_class_pct else 0.0

    video = summary.get("video", {}) if isinstance(summary.get("video"), Mapping) else {}
    model = summary.get("model", {}) if isinstance(summary.get("model"), Mapping) else {}
    processed = summary.get("processed", {}) if isinstance(summary.get("processed"), Mapping) else {}

    return {
        "model": model.get("weights", "?"),
        "video": video.get("path", "?"),
        "video_duration_s": video.get("duration_s"),
        "processed_frames": processed.get("frames"),
        "per_class": rows,
        "overall": {
            "pred": total_pred,
            "manual": total_gt,
            "abs_error": abs_error,
            "signed_error": total_pred - total_gt,
            "pct_error": round(pct_error(total_pred, total_gt), 2),
            "count_accuracy": round(100.0 - pct_error(total_pred, total_gt), 2),
            "mape_per_class": round(mape, 2),
        },
        "suppressed_duplicates": summary.get("suppressed_duplicates", 0),
        "events": summary.get("events", 0),
    }


def write_evaluation(result: Mapping[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evaluation.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    overall = result["overall"]
    lines = [
        "# Evaluación: conteo automático vs. conteo manual",
        "",
        f"- Modelo: `{result.get('model')}`",
        f"- Video: `{result.get('video')}`",
        f"- Cuadros procesados: {result.get('processed_frames')}",
        "",
        "| Clase | Automático | Manual | Error abs. | Error con signo | Error % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["per_class"]:
        lines.append(
            f"| {row['class']} | {row['pred']} | {row['manual']} | {row['abs_error']} | "
            f"{row['signed_error']:+d} | {row['pct_error']:.2f} % |"
        )
    lines += [
        f"| **Total** | **{overall['pred']}** | **{overall['manual']}** | "
        f"**{overall['abs_error']}** | **{overall['signed_error']:+d}** | "
        f"**{overall['pct_error']:.2f} %** |",
        "",
        f"- Exactitud del conteo total: **{overall['count_accuracy']:.2f} %**",
        f"- MAPE por clase: **{overall['mape_per_class']:.2f} %**",
        f"- Duplicados suprimidos: {result.get('suppressed_duplicates', 0)}",
        "",
        "> El error porcentual total se calcula como `|automático - manual| / manual × 100`.",
        "> Si el conteo manual de una clase es 0 y el automático también, el error es 0 %.",
    ]
    md_path = out_dir / "evaluation.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def confusion_matrix(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> list[list[int]]:
    """Matriz de confusión multiclase sin dependencias externas."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label in index and pred_label in index:
            matrix[index[true_label]][index[pred_label]] += 1
    return matrix


def format_pct(value: float) -> str:
    if math.isinf(value) or math.isnan(value):
        return "—"
    return f"{value:.2f} %"
