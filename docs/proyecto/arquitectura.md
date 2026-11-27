# Arquitectura del código

El paquete `src/vehicle_counter/` está dividido por **etapa del problema**. Cada
subcarpeta responde a una pregunta.

```
src/vehicle_counter/
├── cli.py                 Punto de entrada: `python -m vehicle_counter <comando>`
├── core/                  ¿Cuándo se cuenta un vehículo?
│   ├── config.py          Lee y valida el YAML (modelo, video, líneas, contador)
│   ├── geometry.py        Línea virtual: de qué lado está un punto, proyección
│   └── counter.py         Cruce de línea, histéresis, anti‑doble‑conteo
├── detection/             ¿Dónde hay vehículos y cuál es cuál?
│   ├── detector.py        YOLO26 + traducción de clases COCO → auto/moto/microbús/camión
│   └── tracker.py         Tracker IoU de respaldo (ByteTrack viene de Ultralytics)
├── video/                 ¿Cómo se procesa un video completo?
│   ├── pipeline.py        Lee cuadros → detecta/sigue → cuenta → escribe salidas
│   ├── annotate.py        Dibuja cajas, IDs, línea, contadores y HUD
│   └── privacy.py         Pixela placas (franja inferior del vehículo) y personas
├── dataset/               ¿De dónde salen los datos de entrenamiento?
│   ├── dataset.py         Extrae cuadros, split por sesión, auditoría de fuga, remapeo a COCO
│   └── synthetic.py       Escena sintética con verdad conocida (pruebas sin GPU)
└── experiments/           ¿Qué tan bien funciona?
    ├── finetune.py        Entrenamiento, validación (mAP) y latencia
    ├── evaluate.py        Conteo automático vs. manual, % de error
    └── report.py          Tablas, gráficas, hoja de contactos
```

## Flujo de un cuadro

```
video ──► pipeline.py ──► detector.py (YOLO26 + ByteTrack)
                              │ cajas + clase + ID de track
                              ▼
                          counter.py ── usa geometry.py
                              │ ¿el punto inferior cambió de lado de la línea?
                              │ ¿ya se contó este vehículo (mismo ID o ID nuevo cerca)?
                              ▼
                     eventos de cruce ──► annotate.py (video) + events.csv + summary.json
```

## Dependencias entre subpaquetes

| Subpaquete | Usa |
|---|---|
| `core` | — (nada del proyecto) |
| `detection` | `core` |
| `video` | `core`, `detection` |
| `dataset` | `core`, `detection` (solo `synthetic.py`) |
| `experiments` | — (solo entre sus propios módulos) |

`core` no depende de nadie (por eso se prueba fácil). `cli.py` es el único que conoce
a todos.

## Fuera del paquete

| Carpeta | Contenido |
|---|---|
| `configs/` | YAML: `default.yaml` (valores base), `demo_vehicles.yaml` (clip público) |
| `scripts/datos/` | Descarga del demo, vista previa de línea, plantilla de conteo manual, dataset sintético |
| `scripts/experimentos/` | Original vs. ajustado, sensibilidad (análisis de errores) |
| `tests/` | Pruebas unitarias y de integración (`python -m pytest -q`) |
| `notebooks/` | Notebook de Colab (entregable 1); clona este repositorio y usa el paquete real |

## Comandos de la CLI

| Comando | Módulo principal | Para qué |
|---|---|---|
| `count` | `video/pipeline.py` | Contar vehículos en un video |
| `preview` | `video/pipeline.py` | Ver dónde queda la línea |
| `info` | `video/pipeline.py` | Datos del video y configuración |
| `evaluate` | `experiments/evaluate.py` | % de error vs. conteo manual |
| `extract` | `dataset/dataset.py` | Sacar cuadros para etiquetar |
| `split` | `dataset/dataset.py` | Armar el dataset YOLO sin fuga |
| `audit` | `dataset/dataset.py` | Validar etiquetas |
| `remap-coco` | `dataset/dataset.py` | Copiar el dataset con índices COCO para medir el modelo original |
| `train` | `experiments/finetune.py` | Ajuste fino |
| `benchmark` | `experiments/finetune.py` | mAP + velocidad de varios modelos |
| `synthetic` | `dataset/synthetic.py` | Demo de punta a punta sin GPU |
| `report` | `experiments/report.py` | Gráficas a partir de un `summary.json` |
