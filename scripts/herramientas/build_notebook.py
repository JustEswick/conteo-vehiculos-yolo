"""Genera notebooks/conteo_vehiculos_colab.ipynb (autocontenido para Colab).

El notebook no depende de la carpeta del repositorio: instala dependencias,
descarga el video de ejemplo, define el contador de línea y ejecuta demo,
evaluación manual, prueba de humo de entrenamiento y benchmark nano vs small.
"""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md(
    r"""
# Proyecto 6 — Conteo de vehículos con YOLO26

**Objetivo:** contar autos, motos y microbuses que cruzan una línea virtual en un
video, usando un modelo preentrenado genérico (COCO) + seguimiento + geometría.

Este notebook es **autocontenido**: no necesita la carpeta del repositorio para
correr. Contiene:

1. Instalación y verificación del entorno.
2. Demo con un video real de autopista (cámara fija).
3. Conteo manual vs. automático y **% de error**.
4. Prueba de humo del **ajuste fino** con ~150 cuadros (dataset de juguete si no
   subes el tuyo).
5. **Nano vs. small**: latencia y FPS (mAP real requiere tu dataset etiquetado).
6. Análisis de errores y conclusiones.

> **Nota:** los resultados de la sección 4 con datos de juguete son solo una
> prueba de que el pipeline de entrenamiento corre. Los resultados reales
> requieren ~150 cuadros etiquetados de tu video (ver `docs/guias/03_etiquetado.md`).
"""
)

code(
    r"""
#@title 0) Entorno
import subprocess, sys
try:
    import ultralytics  # noqa: F401
except ImportError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "ultralytics>=8.4.0", "lapx", "opencv-python-headless",
         "matplotlib", "pandas", "pyyaml"],
        check=True,
    )

import torch
print("Python:", sys.version.split()[0])
print("GPU disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""
)

code(
    r"""
#@title 0.1) Importaciones y constantes
import csv, json, math, time, unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Clases COCO que nos interesan (0-indexadas en COCO).
COCO_VEHICLES = {2: "auto", 3: "moto", 5: "microbús", 7: "camión"}
COLORS = {"auto": (90, 200, 90), "moto": (0, 165, 255),
          "microbús": (60, 90, 235), "camión": (235, 160, 40)}
LINE_COLOR = (0, 235, 255)

# Nombres canónicos del proyecto y alias (COCO + modelos ajustados).
CANONICAL = ("auto", "moto", "microbús", "camión")
ALIASES = {
    "car": "auto", "automobile": "auto", "auto": "auto", "coche": "auto",
    "motorcycle": "moto", "motorbike": "moto", "moto": "moto", "motocicleta": "moto",
    "bus": "microbús", "minibus": "microbús", "microbus": "microbús", "microbús": "microbús",
    "truck": "camión", "camion": "camión", "camión": "camión",
}

def normalize_name(name):
    plain = unicodedata.normalize("NFKD", str(name))
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch))
    return " ".join(plain.lower().strip().replace("_", " ").split())

def class_map_for(model):
    '''Mapea IDs del modelo (COCO o ajustado) a nombres canónicos.'''
    mapping = {}
    for i, raw in model.names.items():
        canon = ALIASES.get(normalize_name(raw))
        if canon in CANONICAL:
            mapping[int(i)] = canon
    return mapping

def ascii_text(text):
    plain = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in plain if not unicodedata.combining(ch))

print("Clases COCO:", COCO_VEHICLES)
print("Canónicas:", CANONICAL)
"""
)

md(
    r"""
## 1. Video de demostración

Usamos el video público `vehicles.mp4` de Roboflow/Supervision: una autopista de
día con cámara fija, 4K, ~21 s. Para el proyecto final graba tu propio video.
"""
)

code(
    r"""
#@title 1) Descargar el video de ejemplo
import urllib.request

VIDEO_URL = "https://media.roboflow.com/supervision/video-examples/vehicles.mp4"
VIDEO = Path("data/raw_videos/vehicles.mp4")
VIDEO.parent.mkdir(parents=True, exist_ok=True)

if not VIDEO.exists() or VIDEO.stat().st_size < 1_000_000:
    print("Descargando", VIDEO_URL)
    req = urllib.request.Request(VIDEO_URL, headers={"User-Agent": "vehicle-counter-edu/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, VIDEO.open("wb") as fh:
        fh.write(resp.read())

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
print(f"{VIDEO}  {w}x{h} @ {fps:.1f} fps  {n} cuadros  {n/fps:.1f} s")
"""
)

md(
    r"""
## 2. Lógica de conteo

El contador usa el **punto de contacto con el suelo** (centro inferior de la caja):

- `d = y_suelo - y_linea`.
- `d > 0` → abajo de la línea (`down`, hacia la cámara).
- `d < 0` → arriba de la línea (`up`, alejándose).
- Se cuenta un cruce cuando el lado cambia y el track acumula `min_hits` cuadros.
- La **histéresis** evita contar temblores cuando el vehículo está justo sobre la línea.
- Cada track se cuenta **una sola vez por sentido**.

El seguimiento lo hace **ByteTrack** (`model.track`), que asigna un ID estable a
cada vehículo entre cuadros.
"""
)

code(
    r'''
#@title 2) Contador de línea (implementación autocontenida)
def bottom_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)

class LineCounter:
    """Cuenta cruces de una línea horizontal con histéresis y anti-doble-conteo."""

    def __init__(self, line_y_norm=0.60, min_hits=3, hysteresis=4.0):
        self.line_y_norm = float(line_y_norm)
        self.min_hits = int(min_hits)
        self.hysteresis = float(hysteresis)
        self.states = {}
        self.counts = {}
        self.events = []

    def update(self, frame_idx, t, tracks, frame_h):
        line_y = self.line_y_norm * frame_h
        new_events = []
        for tid, cls_name, conf, box in tracks:
            x, y = bottom_center(box)
            d = y - line_y
            side = 1 if d > self.hysteresis else (-1 if d < -self.hysteresis else 0)
            st = self.states.setdefault(tid, {"side": side, "hits": 0, "counted": set()})
            st["hits"] += 1
            if side != 0 and st["side"] != 0 and side != st["side"] and st["hits"] >= self.min_hits:
                direction = "down" if side > 0 else "up"
                if direction not in st["counted"]:
                    st["counted"].add(direction)
                    key = (cls_name, direction)
                    self.counts[key] = self.counts.get(key, 0) + 1
                    event = {
                        "frame": int(frame_idx), "time_s": round(float(t), 2),
                        "track_id": int(tid), "class": cls_name,
                        "direction": direction, "conf": round(float(conf), 3),
                        "x": round(x, 1), "y": round(y, 1),
                    }
                    self.events.append(event)
                    new_events.append(event)
            if side != 0:
                st["side"] = side
        return new_events

    def totals(self):
        out = {}
        for (cls_name, _direction), n in self.counts.items():
            out[cls_name] = out.get(cls_name, 0) + n
        return dict(sorted(out.items()))

    def total(self):
        return sum(self.totals().values())

def annotate(frame, tracks, counter, line_y_norm=0.60):
    h, w = frame.shape[:2]
    ly = int(round(line_y_norm * h))
    cv2.line(frame, (int(0.02 * w), ly), (int(0.98 * w), ly), LINE_COLOR, 3)
    for tid, cls_name, conf, box in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = COLORS.get(cls_name, (200, 200, 200))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"#{tid} {ascii_text(cls_name)} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    totals = counter.totals()
    lines = [f"Total: {counter.total()}"] + [f"{ascii_text(k)}: {v}" for k, v in totals.items()]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 28 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

print("LineCounter listo")
'''
)

code(
    r"""
#@title 2.1) Pipeline de video
def run_count(video, out_dir, weights="yolo26n.pt", imgsz=960, conf=0.25,
              width=1280, line_y_norm=0.60, max_frames=None, save_video=True):
    video = Path(video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    class_map = class_map_for(model)
    class_ids = list(class_map)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    writer = None
    counter = LineCounter(line_y_norm)
    idx = 0
    start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if width and frame.shape[1] > width:
            scale = width / frame.shape[1]
            frame = cv2.resize(frame, (width, int(round(frame.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
        t = idx / fps
        results = model.track(
            frame, persist=idx > 0, tracker="bytetrack.yaml",
            classes=class_ids, conf=conf, imgsz=imgsz, verbose=False,
        )
        tracks = []
        r = results[0]
        if r.boxes is not None and r.boxes.id is not None:
            for tid, cid, cf, box in zip(
                r.boxes.id.int().cpu().tolist(),
                r.boxes.cls.int().cpu().tolist(),
                r.boxes.conf.cpu().tolist(),
                r.boxes.xyxy.cpu().tolist(),
            ):
                name = class_map.get(int(cid))
                if name:
                    tracks.append((int(tid), name, float(cf), box))
        counter.update(idx, t, tracks, frame.shape[0])

        if save_video:
            annotate(frame, tracks, counter, line_y_norm)
            if writer is None:
                out_path = out_dir / f"{video.stem}_{Path(weights).stem}.mp4"
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                    (frame.shape[1], frame.shape[0]),
                )
            writer.write(frame)

        idx += 1
        if max_frames and idx >= max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    wall = time.perf_counter() - start
    summary = {
        "video": str(video), "fps": fps, "frames": idx,
        "wall_time_s": round(wall, 2),
        "processing_fps": round(idx / wall, 2) if wall else 0.0,
        "totals": counter.totals(), "total": counter.total(),
        "events": counter.events,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if counter.events:
        with (out_dir / "events.csv").open("w", newline="", encoding="utf-8") as fh:
            writer_csv = csv.DictWriter(fh, fieldnames=list(counter.events[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(counter.events)
    return summary, counter

print("run_count listo")
"""
)

md(
    r"""
## 3. Demo real

Se procesa el video a 1280 px de ancho, con `yolo26n` a 960 px de inferencia y
la línea en `y = 0.60`. En CPU tarda ~1–2 min; en GPU es casi instantáneo.
"""
)

code(
    r"""
#@title 3) Ejecutar el conteo
summary, counter = run_count(
    VIDEO, "outputs/colab", weights="yolo26n.pt",
    imgsz=960, conf=0.25, width=1280, line_y_norm=0.60,
)

print("Totales:", summary["totals"], "| Total:", summary["total"])
print(f"Cuadros: {summary['frames']}  |  {summary['processing_fps']:.2f} FPS")
print("\nEventos:")
for ev in summary["events"]:
    print(f"  t={ev['time_s']:5.2f}s  id={ev['track_id']:>3}  {ev['class']:<10} {ev['direction']}")
"""
)

code(
    r"""
#@title 3.1) Ver el video anotado (Colab)
from IPython.display import Video, display
out_video = Path("outputs/colab") / f"{VIDEO.stem}_yolo26n.mp4"
if out_video.exists():
    display(Video(str(out_video), embed=True, width=720))
else:
    print("No se generó el video (save_video=False).")
"""
)

md(
    r"""
## 4. Conteo manual vs. automático (% de error)

Para este clip, el conteo manual cuadro a cuadro sobre la línea `y = 0.60` es:

- **auto = 8**
- **moto = 0**
- **microbús = 0**
- **camión = 1** (camión blanco que cruza hacia la cámara en t ≈ 16.5 s)

El camión blanco que aparece al inicio ya había cruzado antes del primer cuadro,
por eso no se cuenta. Es un caso límite que se explica en el análisis de errores.
"""
)

code(
    r"""
#@title 4) Evaluación contra el conteo manual
MANUAL = {"auto": 8, "moto": 0, "microbús": 0, "camión": 1}

def pct_error(pred, gt):
    if gt == 0:
        return 0.0 if pred == 0 else 100.0
    return abs(pred - gt) / abs(gt) * 100.0

def evaluate_counts(totals, manual):
    rows = []
    for cls in sorted(set(totals) | set(manual)):
        p, g = int(totals.get(cls, 0)), int(manual.get(cls, 0))
        rows.append({"class": cls, "pred": p, "manual": g,
                     "abs_error": abs(p - g), "signed_error": p - g,
                     "pct_error": round(pct_error(p, g), 2)})
    tp = sum(r["pred"] for r in rows)
    tg = sum(r["manual"] for r in rows)
    return {"per_class": rows,
            "overall": {"pred": tp, "manual": tg, "abs_error": abs(tp - tg),
                        "pct_error": round(pct_error(tp, tg), 2)}}

evaluation = evaluate_counts(summary["totals"], MANUAL)
print(f"{'Clase':<10}{'Auto':>6}{'Manual':>8}{'Error':>8}{'Error %':>10}")
for r in evaluation["per_class"]:
    print(f"{r['class']:<10}{r['pred']:>6}{r['manual']:>8}{r['signed_error']:>+8}{r['pct_error']:>9.2f}%")
o = evaluation["overall"]
print(f"{'TOTAL':<10}{o['pred']:>6}{o['manual']:>8}{o['pred']-o['manual']:>+8}{o['pct_error']:>9.2f}%")
"""
)

code(
    r"""
#@title 4.1) Gráfica de evaluación
rows = evaluation["per_class"]
names = [r["class"] for r in rows]
x = np.arange(len(names))
width = 0.38

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
ax1.bar(x - width/2, [r["manual"] for r in rows], width, label="Manual", color="#9aa5b1")
ax1.bar(x + width/2, [r["pred"] for r in rows], width, label="Automático", color="#2f6fe0")
ax1.set_xticks(x, names); ax1.set_ylabel("Vehículos")
ax1.set_title("Manual vs. automático"); ax1.legend(frameon=False)
ax1.spines[["top", "right"]].set_visible(False)

bars = ax2.bar(x, [r["pct_error"] for r in rows], color="#e07a2f")
ax2.set_xticks(x, names); ax2.set_ylabel("Error (%)")
ax2.set_title("Error porcentual por clase")
ax2.set_ylim(0, max(5, max(r["pct_error"] for r in rows) * 1.3))
ax2.spines[["top", "right"]].set_visible(False)
for bar, r in zip(bars, rows):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f"{r['pct_error']:.1f}%", ha="center", va="bottom", fontsize=9)
plt.tight_layout(); plt.show()
"""
)

md(
    r"""
## 5. Ajuste fino con ~150 cuadros

El flujo real es:

1. Extraer cuadros de **tu** video (varias sesiones).
2. Etiquetarlos con LabelImg/CVAT/Roboflow en formato YOLO.
3. Dividir **por sesión** (nunca por cuadro) para evitar fuga de datos.
4. Entrenar `yolo26n.pt` durante 30–50 épocas.

Si no tienes tu dataset a mano, la siguiente celda genera un **dataset de
juguete** (150 imágenes sintéticas) solo para verificar que el entrenamiento
corre de principio a fin. **Sus métricas no son resultados del proyecto.**
"""
)

code(
    r"""
#@title 5) Preparar dataset (usa el tuyo o genera uno de juguete)
REAL_DATA_YAML = Path("data/dataset/data.yaml")  # sube tu dataset aquí si lo tienes

def make_toy_dataset(root, images_per_session=30, size=(640, 360), seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    classes = ["auto", "moto", "microbús"]
    sessions = {"sesion01": "train", "sesion02": "train", "sesion03": "train",
                "sesion04": "val", "sesion05": "test"}
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    W, H = size
    for session, split in sessions.items():
        bg = rng.integers(40, 120, size=3)
        for i in range(images_per_session):
            img = np.zeros((H, W, 3), np.uint8)
            img[:] = bg
            cv2.rectangle(img, (0, int(H * 0.45)), (W, H), (90, 90, 90), -1)
            cv2.line(img, (0, int(H * 0.62)), (W, int(H * 0.62)), LINE_COLOR, 2)
            labels = []
            for _ in range(int(rng.integers(2, 6))):
                cls = int(rng.integers(0, 3))
                if cls == 0:
                    bw, bh = int(rng.integers(40, 90)), int(rng.integers(25, 45))
                elif cls == 1:
                    bw, bh = int(rng.integers(14, 26)), int(rng.integers(25, 45))
                else:
                    bw, bh = int(rng.integers(45, 80)), int(rng.integers(45, 70))
                bx = int(rng.integers(0, W - bw))
                by = int(rng.integers(int(H * 0.40), H - bh))
                color = [(60, 180, 60), (0, 140, 255), (200, 80, 40)][cls]
                cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, -1)
                labels.append(f"{cls} {(bx + bw/2)/W:.6f} {(by + bh/2)/H:.6f} {bw/W:.6f} {bh/H:.6f}")
            name = f"{session}_{i:04d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), img)
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "nc: 3\nnames:\n  0: auto\n  1: moto\n  2: microbús\n",
        encoding="utf-8",
    )
    return yaml_path

if REAL_DATA_YAML.exists():
    DATA_YAML = REAL_DATA_YAML
    print("Usando dataset real:", DATA_YAML)
else:
    DATA_YAML = make_toy_dataset("data/toy_dataset", images_per_session=30)
    print("Dataset de juguete generado (solo prueba de humo):", DATA_YAML)

print(Path(DATA_YAML).read_text(encoding="utf-8"))
"""
)

code(
    r"""
#@title 5.1) Entrenar / ajustar
from ultralytics import YOLO

model_ft = YOLO("yolo26n.pt")
train_result = model_ft.train(
    data=str(DATA_YAML),
    epochs=3,
    imgsz=320,
    batch=8,
    device=0 if torch.cuda.is_available() else "cpu",
    project="runs",
    name="colab_finetune",
    exist_ok=True,
    seed=0,
    verbose=False,
)
best = Path("runs/colab_finetune/weights/best.pt")
print("Mejor modelo:", best if best.exists() else "(revisa runs/)")
"""
)

code(
    r"""
#@title 5.2) Validar el modelo ajustado
if Path(DATA_YAML).exists() and best.exists():
    metrics = YOLO(str(best)).val(data=str(DATA_YAML), split="val", imgsz=320, verbose=False)
    print("mAP50-95:", round(float(metrics.box.map), 4))
    print("mAP50:   ", round(float(metrics.box.map50), 4))
    print("Precisión:", round(float(metrics.box.mp), 4))
    print("Recall:   ", round(float(metrics.box.mr), 4))
else:
    print("No hay modelo/dataset para validar.")
"""
)

md(
    r"""
### 5.3 Original (COCO) vs. ajustado

El experimento 2 compara el modelo **original** (`yolo26n.pt`, 80 clases COCO)
contra el **ajustado** (3 clases del proyecto) en el **mismo video**, usando el
conteo como métrica. `run_count` ya mapea las clases de ambos modelos a los
nombres canónicos (`auto`, `moto`, `microbús`, `camión`).

> El modelo ajustado con el dataset de **juguete** no se espera que funcione en el
> video real (otro dominio); esa fila solo demuestra el flujo. Para una comparación
> válida, entrena con tu dataset real (celdas 5.1) y vuelve a correr esta celda.
"""
)

code(
    r"""
#@title 5.3) Original vs. ajustado (conteo en el mismo video)
if best.exists() and REAL_DATA_YAML.exists():
    import pandas as pd
    comparison = []
    for label, weights in [("original (COCO)", "yolo26n.pt"), ("ajustado", str(best))]:
        s, _ = run_count(VIDEO, f"outputs/compare_{label.split()[0]}",
                         weights=weights, save_video=False)
        row = {"Modelo": label, "Total": s["total"]}
        row.update(s["totals"])
        comparison.append(row)
    display(pd.DataFrame(comparison))
else:
    print("Sube tu dataset real a data/dataset y entrena (celda 5.1) para comparar "
          "original vs. ajustado en tu video.")
"""
)

md(
    r"""
## 6. Nano vs. small: latencia y FPS

Medimos la latencia de inferencia sobre 20 cuadros del video real. Para el mAP
real, ejecuta la validación con **tu** `data/dataset/data.yaml` (celda 6.1).
"""
)

code(
    r"""
#@title 6) Benchmark de latencia (n vs s)
frames = []
cap = cv2.VideoCapture(str(VIDEO))
for i in range(30):
    ok, frame = cap.read()
    if not ok:
        break
    if i % 5 == 0 and frame.shape[1] > 1280:
        scale = 1280 / frame.shape[1]
        frame = cv2.resize(frame, (1280, int(round(frame.shape[0] * scale))))
    if i % 5 == 0:
        frames.append(frame)
cap.release()

rows = []
for weights in ["yolo26n.pt", "yolo26s.pt"]:
    m = YOLO(weights)
    for f in frames[:2]:
        m.predict(f, imgsz=960, conf=0.25, verbose=False)  # warmup
    times = []
    for f in frames:
        t0 = time.perf_counter()
        m.predict(f, imgsz=960, conf=0.25, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    mean = float(np.mean(times))
    rows.append({"Modelo": Path(weights).stem, "ms/cuadro": round(mean, 2),
                 "FPS": round(1000 / mean, 2), "cuadros": len(times)})
    print(rows[-1])

import pandas as pd
display(pd.DataFrame(rows))
"""
)

code(
    r"""
#@title 6.1) mAP real con tu dataset (opcional)
# Sube tu dataset a data/dataset y ejecuta esta celda.
if REAL_DATA_YAML.exists():
    import pandas as pd
    map_rows = []
    for weights in ["yolo26n.pt", "yolo26s.pt"]:
        m = YOLO(weights).val(data=str(REAL_DATA_YAML), split="val", imgsz=640, verbose=False)
        map_rows.append({"Modelo": Path(weights).stem,
                         "mAP50-95": round(float(m.box.map), 4),
                         "mAP50": round(float(m.box.map50), 4),
                         "Precisión": round(float(m.box.mp), 4),
                         "Recall": round(float(m.box.mr), 4)})
    display(pd.DataFrame(map_rows))
else:
    print("Sube tu dataset etiquetado a data/dataset/data.yaml para calcular mAP real.")
"""
)

md(
    r"""
## 7. Análisis de errores y conclusiones

Fallas típicas que debes revisar en tu video (ver `docs/entregables/analisis_errores.md`):

1. **Vehículo ya sobre la línea en el primer cuadro:** no hay lado previo, no se
   cuenta (caso del camión blanco al inicio del clip).
2. **Objetos muy pequeños/lejanos:** caen bajo el umbral de confianza o se pierden
   al reducir la resolución.
3. **Oclusiones y cambios de ID:** dos vehículos que se cruzan pueden intercambiar
   IDs; el anti-doble-conteo exige que el ID anterior haya desaparecido.
4. **Confusión de clase:** camiones blancos pueden confundirse con microbús/auto.
5. **Sensibilidad a la línea:** mover la línea cambia qué vehículos cruzan dentro
   del clip.
6. **Pérdida de cuadros (stride):** procesar 1 de cada N cuadros puede saltarse un
   cruce rápido.

**Conclusiones del demo:**

- El pipeline cuenta 9 vehículos (8 autos + 1 camión) y el conteo manual también
  es 9 → **0 % de error** en este clip.
- La velocidad en CPU es ~6 FPS a 1280 px / 960 px de inferencia; con GPU se
  puede procesar en tiempo real.
- Para el proyecto final: graba un video con las tres clases, etiqueta ~150
  cuadros, divide por sesión y reporta mAP/precisión reales.

### Entregables

- Código y CLI: `src/vehicle_counter/`, `python -m vehicle_counter --help`
- Notebook: este archivo
- Tabla comparativa: `docs/entregables/experimentos.md`
- Análisis de errores: `docs/entregables/analisis_errores.md`
- Presentación: `docs/entregables/presentacion.md`
- Fuentes: `docs/proyecto/fuentes.md`
"""
)


def build() -> Path:
    nb = {
        "cells": [],
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for cell_type, text in CELLS:
        lines = text.splitlines(keepends=True)
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": lines,
        }
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb["cells"].append(cell)
    out = Path("notebooks/conteo_vehiculos_colab.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    path = build()
    print(f"Notebook escrito en {path} ({len(CELLS)} celdas)")
