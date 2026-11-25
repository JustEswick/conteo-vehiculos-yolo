# Guía 03 — Extraer cuadros, etiquetar y dividir sin fuga de datos

Objetivo: obtener **~150 cuadros etiquetados** de tu propio video para ajustar
`yolo26n.pt` a las clases del proyecto (`auto`, `moto`, `microbús`).

## 1. Clases

| ID | Clase | Qué incluir | Qué NO incluir |
|---:|---|---|---|
| 0 | `auto` | Automóviles, SUV, camionetas, taxis | Motos, buses, camiones grandes |
| 1 | `moto` | Motocicletas y scooters con o sin conductor | Bicicletas |
| 2 | `microbús` | Microbuses, combis, vans de pasajeros, buses | Camiones de carga |
| (3) | `camión` *(opcional)* | Camiones de carga, tractocamiones | — |

> Si tu video no tiene las tres clases, igual puedes etiquetar las que aparezcan.
> El pipeline acepta cualquier subconjunto; solo ajusta `nc` y `names` en `data.yaml`.

### Reglas de dibujo

1. **Caja ajustada** al vehículo visible (sin sombras ni postes).
2. **Vehículo ocluido:** etiqueta solo la parte visible si se reconoce la clase;
   si no se reconoce, no lo etiquetes.
3. **Vehículos muy lejanos** (< 10 px de ancho): no los etiquetes; el modelo no
   puede aprenderlos y el conteo manual tampoco los consideraría.
4. **Un objeto = una caja.** No etiquetes el mismo vehículo dos veces.
5. **Consistencia temporal:** el mismo vehículo debe conservar la misma clase en
   todos los cuadros en que aparezca.
6. **Placas y rostros:** no son clases; si publicas recortes, difumínalos.

## 2. Extraer cuadros del video

```bash
python -m vehicle_counter extract \
  --video data/raw_videos/mi_video.mp4 \
  --out data/frames/sesion01 \
  --session sesion01 \
  --every-s 1.0 \
  --max-frames 60 \
  --width 1280
```

- `--every-s 1.0`: un cuadro por segundo (ajusta según la duración).
- `--session`: nombre de la sesión/video. **Es la unidad del split.**
- Se genera `data/frames/sesion01/frames.csv` con el manifiesto.

Repite con cada video/sesión distinta (por ejemplo, mañana y tarde, o dos cámaras)
usando nombres de sesión distintos.

## 3. Etiquetar

Herramientas recomendadas (todas exportan YOLO):

- **LabelImg** — <https://github.com/HumanSignal/labelImg>
- **CVAT** — <https://www.cvat.ai/>
- **Roboflow Annotate** — <https://roboflow.com/>
- **Ultralytics HUB** — <https://hub.ultralytics.com/>

Formato de cada línea (`.txt`):

```
clase cx cy w h
```

con `cx, cy, w, h` normalizados a `[0, 1]`. Ejemplo:

```
0 0.512 0.631 0.084 0.117
```

Guarda un `.txt` por imagen con el mismo nombre base:

```
data/frames/sesion01/images/sesion01_00000.jpg
data/frames/sesion01/labels/sesion01_00000.txt
```

## 4. Dividir por sesión (sin fuga)

**Regla de oro:** nunca pongas cuadros del mismo video en `train` y en `val/test`.
El split se hace por **sesión completa**, no por cuadro.

```bash
python -m vehicle_counter split \
  --manifest data/frames/sesion01/frames.csv \
  --labels-src data/frames/sesion01/labels \
  --out data/dataset \
  --classes auto,moto,microbús \
  --train 0.70 --val 0.15 --test 0.15 \
  --seed 0
```

**Varias sesiones (lo normal):** `split` recibe **un** manifiesto y **una** carpeta de
etiquetas. Une los `frames.csv` de todas las sesiones y copia todas las etiquetas a una
sola carpeta:

```powershell
python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f) for f in glob.glob('data/frames/sesion*/frames.csv')]).to_csv('data/frames/todas.csv', index=False)"
New-Item -ItemType Directory -Force data/frames/todas_labels
Copy-Item data/frames/sesion*/labels/*.txt data/frames/todas_labels/
python -m vehicle_counter split --manifest data/frames/todas.csv --labels-src data/frames/todas_labels --out data/dataset --classes auto,moto,microbús --seed 0
```

> Con 3 sesiones, el split asigna **una sesión completa** a cada parte
> (train/val/test), elegida al azar con la semilla. Revisa en `leakage_report.json`
> qué sesión quedó en `test`; si quieres que el test sea la sesión de 5 min, prueba
> otra `--seed` o usa 4+ sesiones. Con 2 sesiones no hay `test`.

El comando:

1. Asigna sesiones completas a `train/val/test`.
2. Copia imágenes y etiquetas a la estructura YOLO.
3. Escribe `data.yaml`.
4. Genera `leakage_report.json` con:
   - `session_overlaps`: debe estar vacío.
   - `cross_split_duplicates`: hashes perceptuales casi idénticos entre splits.
   - `ok`: `true` si no hay fuga.

**Criterio de aceptación:** `"ok": true`. Si `ok` es `false`, revisa el reporte:
lo más probable es que hayas repetido una foto o mezclado sesiones.

## 5. Validar etiquetas

```bash
python -m vehicle_counter audit --labels data/dataset/labels --nc 3
```

Debe devolver `"ok": true` (5 columnas, clase válida, coordenadas 0–1, área > 0).

## 6. Ajuste fino

```bash
python -m vehicle_counter train \
  --data data/dataset/data.yaml \
  --weights models/yolo26n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 8 \
  --device auto \
  --name conteo_vehiculos
```

Salidas en `runs/detect/conteo_vehiculos/`:

- `weights/best.pt` y `weights/last.pt`
- `results.csv` (curvas de pérdida y mAP)
- `results.png`, `confusion_matrix.png`, `PR_curve.png`
- `training_meta.json` (tiempo de pared, dispositivo, métricas)

## 7. Buenas prácticas

- **150 cuadros** es un mínimo razonable para ajustar un modelo nano; si puedes,
  etiqueta 300–500 y usa varias sesiones.
- Incluye variedad: día/noche, sol/sombra, lluvia, distintas cámaras y ángulos.
- Mantén una **sesión de test reservada** que nunca veas durante el desarrollo.
- No uses aumentos agresivos si el video es de cámara fija; el modelo ya ve el
  mismo fondo. El aumento por defecto de Ultralytics está bien para empezar.
- Guarda el `data.yaml` y el `leakage_report.json` junto con los resultados.
