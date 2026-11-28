# Guía 05 — Ajuste fino y comparación de modelos (experimentos 1–3)

Requisito previo: dataset propio en `data/dataset/` con `data.yaml` y
`leakage_report.json` con `"ok": true` (ver [guía 03](03_etiquetado.md)).

## La forma rápida: sección 10 del notebook

El notebook de Colab (`notebooks/conteo_vehiculos_colab.ipynb`) hace todo este flujo:

1. Sube a Google Drive la carpeta (o un `.zip`) que generó `vehicle_counter split`
   (`data.yaml`, `images/`, `labels/`, `leakage_report.json`) o un export YOLO de
   Roboflow. Si una sesión quedó en el split equivocado, corrígelo antes con
   `python -m vehicle_counter reassign --data <data.yaml> --out <carpeta nueva> --move SESION=test`.
2. En la celda 10.1 apunta `DATASET_SOURCE` a esa carpeta y ejecuta 10.1 → 10.5.
3. La tabla comparativa (4 modelos × val y test + tiempo de entrenamiento) queda en
   `outputs/reports/ajustado/tabla_comparativa.md`; cópiala a `docs/entregables/experimentos.md`.

Las secciones siguientes explican lo que hace cada celda, por si quieres correrlo a mano.

## Condiciones comparables (lo que evalúa la rúbrica)

Todos los modelos se entrenan y miden con **lo mismo**: mismo `data.yaml`, misma
semilla, mismas épocas, mismo `imgsz`, mismo `batch`, mismo hardware. Si cambias una
cosa, cámbiala para todos o explícalo.

## Experimento 1 — Ajuste fino (nano y small)

En Colab (GPU), desde la raíz del repo clonado o subido:

```bash
python -m vehicle_counter train --data data/dataset/data.yaml --weights models/yolo26n.pt --epochs 50 --imgsz 640 --batch 16 --seed 0 --name ajustado_n
python -m vehicle_counter train --data data/dataset/data.yaml --weights models/yolo26s.pt --epochs 50 --imgsz 640 --batch 16 --seed 0 --name ajustado_s
```

Cada corrida deja en `runs/detect/<nombre>/`: `weights/best.pt`, `results.png`
(curvas), `confusion_matrix.png` y `training_meta.json` (tiempo de entrenamiento).
Descarga esa carpeta a tu equipo; copia `results.png` y `confusion_matrix.png` a
`docs/figures/`.

Cómo leer las curvas: la pérdida de entrenamiento y validación deben bajar; si la de
validación sube mientras la de entrenamiento sigue bajando, hay sobreajuste (usa
menos épocas o más datos). `--patience 20` detiene el entrenamiento si no mejora.

## Experimento 2 — Original vs. ajustado

- **Por conteo** (ya funciona): corre la [guía 04](04_conteo_y_evaluacion.md) con
  `models/yolo26n.pt` y con `runs/detect/ajustado_n/weights/best.pt` sobre el video de
  test y el mismo conteo manual.
- **Por mAP:** el modelo original tiene 80 clases COCO; sus índices no coinciden con
  `auto/moto/microbús`. `remap-coco` copia tu dataset con los índices de COCO
  (`auto→car`, `moto→motorcycle`, `microbús→bus`) para medir **las mismas imágenes y
  cajas**:

  ```bash
  python -m vehicle_counter remap-coco --data data/dataset/data.yaml --out data/dataset_coco
  python -m vehicle_counter benchmark --weights models/yolo26n.pt models/yolo26s.pt --data data/dataset_coco/data.yaml --classes 2 3 5 --split val --out outputs/reports/orig_val
  python -m vehicle_counter benchmark --weights models/yolo26n.pt models/yolo26s.pt --data data/dataset_coco/data.yaml --classes 2 3 5 --split test --out outputs/reports/orig_test
  ```

  La tabla nombra a cada modelo ajustado por su corrida (`ajustado_n`) y toma el
  tiempo de entrenamiento de `training_meta.json`. Ejemplo completo con datos
  sintéticos en [`experimentos.md` §5.1](../entregables/experimentos.md).

## Experimento 3 — Nano vs. small (precisión y velocidad)

```bash
python -m vehicle_counter benchmark --weights runs/detect/ajustado_n/weights/best.pt runs/detect/ajustado_s/weights/best.pt --data data/dataset/data.yaml --split val --video data/raw_videos/sesion03_test_5min.mp4 --out outputs/reports/val
python -m vehicle_counter benchmark --weights runs/detect/ajustado_n/weights/best.pt runs/detect/ajustado_s/weights/best.pt --data data/dataset/data.yaml --split test --video data/raw_videos/sesion03_test_5min.mp4 --out outputs/reports/test
```

Cada corrida escribe `comparison.md` / `comparison.csv` con mAP@50, mAP@50‑95,
precisión, recall, latencia y FPS. Mide la velocidad en GPU (Colab) **y** en CPU
(tu equipo) y dilo en la tabla: la diferencia nano/small cambia mucho entre ambos.

## Tabla comparativa final (entregable 2)

Un renglón por modelo, en `docs/entregables/experimentos.md`:

| Modelo | mAP@50 val | mAP@50‑95 val | mAP@50 test | mAP@50‑95 test | Tiempo entreno | FPS GPU | FPS CPU | Error conteo 5 min |
|---|---|---|---|---|---|---|---|---|
| yolo26n original | | | | | — | | | |
| yolo26s original | | | | | — | | | |
| yolo26n ajustado | | | | | | | | |
| yolo26s ajustado | | | | | | | | |
