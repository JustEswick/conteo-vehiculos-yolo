"""Tablas, gráficas, curvas de entrenamiento y galería de errores."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CLASS_COLORS = {
    "auto": "#4fb35a",
    "moto": "#f0a020",
    "microbús": "#2f6fe0",
    "camión": "#e07a2f",
}


def _bar_color(name: str) -> str:
    return CLASS_COLORS.get(name, "#888888")


def plot_counts(counts: Mapping[str, int], out_path: str | Path, title: str = "Vehículos contados") -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not counts:
        counts = {"sin datos": 0}
    names = sorted(counts, key=lambda c: counts[c])
    values = [counts[n] for n in names]
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.6 * len(names) + 1.2)))
    bars = ax.barh(names, values, color=[_bar_color(n) for n in names])
    ax.set_xlabel("Vehículos")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + max(0.05, max(values, default=1) * 0.02), bar.get_y() + bar.get_height() / 2,
                str(value), va="center", fontsize=10)
    ax.set_xlim(0, max(values, default=1) * 1.18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_evaluation(result: Mapping[str, Any], out_path: str | Path) -> Path:
    """Barras automático vs. manual y error porcentual por clase."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(result.get("per_class", []))
    if not rows:
        rows = [{"class": "sin datos", "pred": 0, "manual": 0, "pct_error": 0.0}]
    names = [row["class"] for row in rows]
    pred = [row["pred"] for row in rows]
    manual = [row["manual"] for row in rows]
    errors = [row["pct_error"] for row in rows]

    x = np.arange(len(names))
    width = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.bar(x - width / 2, manual, width, label="Manual", color="#9aa5b1")
    ax1.bar(x + width / 2, pred, width, label="Automático", color="#2f6fe0")
    ax1.set_xticks(x, names, rotation=15)
    ax1.set_ylabel("Vehículos")
    ax1.set_title("Conteo manual vs. automático")
    ax1.legend(frameon=False)
    ax1.spines[["top", "right"]].set_visible(False)

    bars = ax2.bar(x, errors, color=[_bar_color(n) for n in names])
    ax2.set_xticks(x, names, rotation=15)
    ax2.set_ylabel("Error (%)")
    ax2.set_title("Error porcentual por clase")
    ax2.set_ylim(0, max(5.0, max(errors, default=0) * 1.25))
    ax2.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, errors):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}%",
                 ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    out_path: str | Path,
    title: str = "Matriz de confusión",
    normalize: bool = True,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(matrix, dtype=float)
    display = data.copy()
    if normalize:
        row_sums = display.sum(axis=1, keepdims=True)
        display = np.divide(display, row_sums, out=np.zeros_like(display), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(max(4.5, 1.2 * len(labels) + 2), max(4.0, 1.2 * len(labels) + 1.5)))
    im = ax.imshow(display, cmap="Blues", vmin=0, vmax=1 if normalize else max(1, data.max()))
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = data[i, j]
            text = f"{value:.0f}"
            if normalize and value > 0:
                text += f"\n({display[i, j] * 100:.0f}%)"
            color = "white" if display[i, j] > 0.55 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def summarize_results_csv(results_csv: str | Path) -> dict[str, Any]:
    """Lee ``results.csv`` de Ultralytics y devuelve el mejor epoch y métricas."""
    path = Path(results_csv)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [{k.strip(): v for k, v in row.items() if k is not None} for row in reader]
    if not rows:
        return {}

    def find(*candidates: str) -> str | None:
        for key in rows[0]:
            low = key.lower()
            if any(c.lower() in low for c in candidates):
                return key
        return None

    map_key = find("mAP50-95", "map50-95")
    map50_key = find("mAP50(", "map50(")
    precision_key = find("precision")
    recall_key = find("recall")
    epoch_key = find("epoch")

    def as_float(row: Mapping[str, Any], key: str | None) -> float | None:
        if not key:
            return None
        try:
            return float(row[key])
        except (TypeError, ValueError, KeyError):
            return None

    best = None
    best_score = -1.0
    for row in rows:
        score = as_float(row, map_key)
        if score is None:
            score = as_float(row, map50_key)
        if score is not None and score > best_score:
            best_score = score
            best = row
    best = best or rows[-1]
    return {
        "epochs": len(rows),
        "best_epoch": as_float(best, epoch_key),
        "map50_95": as_float(best, map_key),
        "map50": as_float(best, map50_key),
        "precision": as_float(best, precision_key),
        "recall": as_float(best, recall_key),
        "final_row": best,
        "results_csv": str(path),
    }


def plot_training_curves(results_csv: str | Path, out_path: str | Path) -> Path:
    """Curvas de pérdida y mAP a partir de ``results.csv``."""
    path = Path(results_csv)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}")
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [{k.strip(): v for k, v in row.items() if k is not None} for row in reader]
    if not rows:
        raise ValueError("results.csv vacío")

    def series(predicate) -> list[tuple[str, list[float]]]:
        result = []
        for key in rows[0]:
            if predicate(key.lower()):
                try:
                    values = [float(row[key]) for row in rows]
                except (TypeError, ValueError):
                    continue
                result.append((key, values))
        return result

    loss_series = series(lambda k: "loss" in k and k.startswith("train"))
    metric_series = series(lambda k: "map" in k or "precision" in k or "recall" in k)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax_loss, ax_metric = axes
    epochs = list(range(1, len(rows) + 1))
    for key, values in loss_series:
        ax_loss.plot(epochs, values, label=key.split("/")[-1])
    ax_loss.set_title("Pérdidas de entrenamiento")
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(frameon=False, fontsize=8)
    ax_loss.spines[["top", "right"]].set_visible(False)

    for key, values in metric_series:
        ax_metric.plot(epochs, values, label=key.split("/")[-1])
    ax_metric.set_title("Métricas de validación")
    ax_metric.set_xlabel("Época")
    ax_metric.set_ylabel("Valor")
    ax_metric.legend(frameon=False, fontsize=8)
    ax_metric.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


COMPARISON_HEADERS = [
    "Modelo",
    "mAP@50 val",
    "mAP@50-95 val",
    "Precisión",
    "Recall",
    "Tiempo entreno (s)",
    "Latencia (ms/cuadro)",
    "FPS",
    "Notas",
]


def write_comparison_table(
    rows: Iterable[Mapping[str, Any]], out_md: str | Path, out_csv: str | Path
) -> tuple[Path, Path]:
    """Escribe la tabla comparativa en Markdown y CSV."""
    out_md, out_csv = Path(out_md), Path(out_csv)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    # Columnas en el orden en que aparecen en las filas (p. ej. "mAP@50 test");
    # sin filas se usa el encabezado estándar.
    headers: list[str] = []
    for row in rows:
        headers.extend(k for k in row if k not in headers)
    headers = headers or list(COMPARISON_HEADERS)

    def fmt(value: Any, decimals: int = 3) -> str:
        if value is None or value == "":
            return "—"
        if isinstance(value, float):
            return f"{value:.{decimals}f}"
        return str(value)

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(h)) for h in headers) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in headers})
    return out_md, out_csv


def _imread(path: str | Path) -> np.ndarray | None:
    """cv2.imread robusto en Windows: lee bytes y decodifica (soporta rutas no ASCII)."""
    import cv2

    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def make_contact_sheet(
    images: Sequence[str | Path],
    out_path: str | Path,
    cols: int = 3,
    thumb_width: int = 420,
    captions: Sequence[str] | None = None,
    title: str | None = None,
) -> Path:
    """Hoja de contactos para revisar cuadros o fallas de detección."""
    import cv2

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for image in images:
        img = _imread(image)
        if img is None:
            continue
        scale = thumb_width / img.shape[1]
        thumbs.append(cv2.resize(img, (thumb_width, int(img.shape[0] * scale))))
    if not thumbs:
        raise ValueError("No se pudieron leer imágenes para la hoja de contactos")

    cols = max(1, min(cols, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    thumb_h = max(t.shape[0] for t in thumbs)
    caption_h = 34 if captions else 0
    header_h = 44 if title else 0
    margin = 10
    width = cols * thumb_width + (cols + 1) * margin
    height = header_h + rows * (thumb_h + caption_h + margin) + margin
    sheet = np.full((height, width, 3), 245, dtype=np.uint8)

    if title:
        cv2.putText(sheet, title, (margin, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)

    for i, thumb in enumerate(thumbs):
        row, col = divmod(i, cols)
        x = margin + col * (thumb_width + margin)
        y = header_h + margin + row * (thumb_h + caption_h + margin)
        sheet[y:y + thumb.shape[0], x:x + thumb.shape[1]] = thumb
        if captions and i < len(captions):
            text = captions[i][:70]
            cv2.putText(sheet, text, (x + 4, y + thumb.shape[0] + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), sheet)
    return out_path
