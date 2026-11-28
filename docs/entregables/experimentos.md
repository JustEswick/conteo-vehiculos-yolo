# Experimentos y resultados

Este documento reúne los cuatro experimentos pedidos por la ficha del proyecto:

1. Ajuste fino con ~150 cuadros.
2. Original (COCO) vs. ajustado.
3. Nano vs. small (precisión y velocidad).
4. Conteo automático vs. conteo manual (% de error).

> **Dónde están los resultados reales:** la sección 0 usa **nuestros videos y
> etiquetas** (notebook `Proyecto6.ipynb`). Las secciones 2 a 6 son la prueba de humo
> con un clip público y un dataset sintético: demuestran que el pipeline funciona,
> pero **no** son resultados del proyecto.

---

## 0. Resultados con datos propios

### 0.1 Dataset

Export de Roboflow "Vehículos de tráfico v1" (formato YOLOv8), cuadros de 7 videos propios. Roboflow
duplicó las imágenes de **train** con aumento (brillo ±10 %, desenfoque ≤ 1 px); val y test no tienen copias.
Los cuadros de `Demo` se **excluyen** del dataset: `Demo.mp4` queda como video nunca visto para la demo en vivo.

| Split | Sesiones | Imágenes | auto | moto | microbús | Resolución |
|---|---|---:|---:|---:|---:|---|
| train | Sesion_02, Sesion_03, Sesion_04, Sesion_noche | 300 (150 × 2) | 1206 | 26 | 222 | 1920×1080, 1032×576, 848×476 |
| val | Sesion_01 | 30 | 455 | 5 | 2 | 1920×1080 |
| test | Sesion_05 | 30 | 265 | 2 | **0** | 848×476 |

Fuga de datos: ninguna sesión repetida entre splits; el hash perceptual no encontró casi‑duplicados
(umbral 5; a distancia 6 aparece un par Sesion_03↔Sesion_05 que son escenas distintas).
**Limitación:** moto y microbús tienen ≤ 5 instancias en val/test, así que su mAP no es confiable y el de
microbús en test no se puede calcular. Por eso se reporta además el mAP de **auto** por separado.

### 0.2 Tabla comparativa (experimentos 1–3)

Corrida completa de `notebooks/proyecto6_conteo_vehiculos.ipynb` en Colab (GPU Tesla T4). Entrenamiento:
50 épocas máx., `imgsz 640`, `batch 16`, semilla 0, `patience 20`, mismos datos para n y s. El modelo
original se mide con las etiquetas remapeadas a COCO (auto→car, moto→motorcycle, microbús→bus) sobre
**las mismas imágenes y cajas**. Los mAP se reprodujeron idénticos en dos corridas independientes.

| Modelo | mAP@50 val | mAP@50‑95 val | mAP@50‑95 **auto** val | mAP@50 test | mAP@50‑95 test | mAP@50‑95 **auto** test | Tiempo entreno | FPS GPU (T4) | FPS CPU* | Error conteo 5 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo26n` original | 0.536 | 0.429 | 0.371 | 0.606 | 0.433 | 0.764 | — | 70.9 | **7.3** | 37.6 % |
| `yolo26s` original | **0.687** | **0.551** | **0.539** | 0.541 | 0.421 | **0.792** | — | 55.8 | 2.4 | **34.4 %** |
| `yolo26n` ajustado | 0.373 | 0.251 | 0.385 | **0.947** | 0.460 | 0.663 | 213 s | **74.7** | 5.5 | 39.8 % |
| `yolo26s` ajustado | 0.551 | 0.376 | 0.475 | 0.721 | **0.551** | 0.748 | 393 s | 60.5 | 2.6 | 38.7 % |

\*CPU de Colab (2 núcleos). Latencia medida con 30 cuadros de Sesion_01 a 1280 px, `imgsz 960`.

**Lectura:**

- **El promedio de clases engaña; la columna `auto` es la confiable.** moto y microbús tienen ≤ 5
  instancias en val/test: acertar las 2 motos de test da AP = 1.0 y sube el promedio. Por eso nano ajustado
  parece ganar en test (mAP@50 0.947) aunque en `auto` cae de 0.764 a 0.663.
- **El ajuste fino no superó al modelo original en autos** (experimento 2). En test, small original obtiene
  0.792 contra 0.748 del ajustado; en val solo nano ajustado mejora apenas (0.385 vs. 0.371). La pérdida de
  validación fue mínima en la **época 1** y nano se detuvo por *early stopping* en la 26 (mejor época: 6):
  con 150 cuadros únicos de 4 sesiones el modelo se especializa en esas escenas y pierde parte de lo que COCO
  ya sabía de autos pequeños y lejanos. Lo que sí aporta el ajuste es **nombrar las clases del proyecto**
  (microbús en lugar de bus/truck), algo que el original no puede hacer.
- **Nano vs. small** (experimento 3): small tiene mejor mAP en casi todo, cuesta ~1.3× en GPU (56–60 vs.
  71–75 FPS, ambos sobrados para tiempo real) y ~3× en CPU (2.4–2.6 vs. 5.5–7.3 FPS). En el conteo la ventaja
  de small es pequeña (34.4 % vs. 37.6 % en originales).

### 0.3 Conteo de 5 minutos vs. manual (experimento 4)

Video: `Sesion_01.mp4` (300 s, 9090 cuadros, cámara fija elevada sobre la avenida), línea en `y = 0.60`.
Conteo manual hecho por los dos integrantes por separado y conciliado. **Limitación:** Sesion_01 es la sesión
de *val* del dataset (no se entrenó con ella, pero sí se usó para elegir la mejor época); es el único video de
5 min continuos (Sesion_05, la de test, dura 59 s).

| Modelo | auto | moto | microbús | camión | Total | Error total | Error auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yolo26n` original | 54 | 3 | 0 | 1 | 58 | 37.6 % | 35.7 % |
| `yolo26s` original | 56 | 3 | 0 | 2 | 61 | **34.4 %** | 33.3 % |
| `yolo26n` ajustado | 56 | 0 | 0 | 0 | 56 | 39.8 % | 33.3 % |
| `yolo26s` ajustado | 55 | 2 | 0 | 0 | 57 | 38.7 % | 34.5 % |
| **Manual (A / B / conciliado)** | 85 / 84 / **84** | 5 | 2 | 2 | **93** | — | — |

**Lectura:** los cuatro modelos cuentan **casi lo mismo** (56–61) y todos quedan ~35 % por debajo del manual.
Si la causa fuera el detector, los modelos diferirían mucho más entre sí. La sensibilidad (celda 10.1, primer
minuto) apunta a la **geometría de la línea**: subirla de `y = 0.60` a `0.55` cambia el conteo de 14 a 17
(+21 %), mientras que stride, confianza, ancho de proceso e `imgsz` no lo mueven. Ver el análisis de errores.

---

## 1. Resumen

| # | Experimento | Datos propios (sección 0) | Prueba de humo (secciones 2–6) |
|---|---|---|---|
| 1 | Ajuste fino | 150 cuadros únicos de 4 sesiones (300 con aumento); 213 s (n) y 393 s (s) en T4 | 150 imágenes sintéticas |
| 2 | Original vs. ajustado | En `auto` el original gana (test 0.792 vs. 0.748) | Ajustado gana (sintético) |
| 3 | Nano vs. small | Small mejor mAP; nano 1.3× más rápido en GPU y ~3× en CPU | Ambos 9/9; nano 1.8× más rápido |
| 4 | Automático vs. manual | 56–61 vs. 93 (error 34–40 %); mejor: small original | 0 % error en `vehicles.mp4` (9 vs. 9) |

---

## 2. Demo real

**Video:** `data/external_videos/vehicles.mp4` — autopista, cámara fija, 3840×2160,
25 fps, 538 cuadros, 21.5 s.

**Configuración:** `configs/demo_vehicles.yaml`

| Parámetro | Valor |
|---|---|
| Modelo | `yolo26n.pt` (COCO) |
| `imgsz` | 960 |
| `conf` / `iou` | 0.25 / 0.50 |
| Ancho de proceso | 1280 px |
| Línea | `y = 0.60` (normalizada) |
| Punto de referencia | centro inferior de la caja |
| Tracker | ByteTrack |

**Resultado:**

| Clase | Abajo (`hacia_la_camara`) | Arriba (`alejandose`) | Total |
|---|---:|---:|---:|
| Auto | 5 | 3 | **8** |
| Camión | 1 | 0 | **1** |
| Moto | 0 | 0 | **0** |
| Microbús | 0 | 0 | **0** |
| **Total** | **6** | **3** | **9** |

- Eventos: 9 · Duplicados suprimidos: 0.
- Tiempo de pared: 84.9 s → **6.34 FPS** en CPU (Ryzen 5 2600).
- Video anotado: `outputs/demo/vehicles_yolo26n.mp4`.
- Recortes auditables: `outputs/demo/crossings/*.jpg`.

**Eventos (frame, tiempo, clase, sentido):**

| Frame | t (s) | Clase | Sentido | ID |
|---:|---:|---|---|---:|
| 9 | 0.36 | auto | down | 2 |
| 18 | 0.72 | auto | up | 1 |
| 18 | 0.72 | auto | down | 10 |
| 81 | 3.24 | auto | up | 22 |
| 209 | 8.36 | auto | down | 20 |
| 345 | 13.80 | auto | down | 13 |
| 412 | 16.48 | camión | down | 32 |
| 421 | 16.84 | auto | up | 58 |
| 480 | 19.20 | auto | down | 56 |

---

## 3. Conteo manual y % de error (experimento 4)

El conteo manual se hizo cuadro a cuadro sobre la línea `y = 0.60`, apoyado en la
hoja de contactos (`docs/figures/contact_sheet.jpg`) y el kymograph
(`docs/figures/kymograph.jpg`).

| Clase | Automático | Manual | Error abs. | Error % |
|---|---:|---:|---:|---:|
| Auto | 8 | 8 | 0 | 0.00 % |
| Camión | 1 | 1 | 0 | 0.00 % |
| Moto | 0 | 0 | 0 | 0.00 % |
| Microbús | 0 | 0 | 0 | 0.00 % |
| **Total** | **9** | **9** | **0** | **0.00 %** |

- Exactitud del conteo total: **100 %**.
- MAPE por clase: **0 %**.
- Archivos: `outputs/demo/manual_count.csv`, `outputs/demo/evaluation/`.

![Evaluación automático vs. manual](../figures/evaluation_demo.png)

**Caso límite:** el camión blanco que aparece en el primer cuadro ya tenía la
rueda/bumper por debajo de la línea; es decir, había cruzado antes de `t = 0`. Por
eso el conteo manual tampoco lo cuenta. Está documentado en
`docs/entregables/analisis_errores.md`.

> **Limitación del clip:** no contiene motos ni microbuses. La escena sintética
> (`python -m vehicle_counter synthetic`) sí cubre las tres clases y verifica el
> conteo con verdad conocida (16 vehículos, 0 % error).

### 3.1 Conteo de 5 minutos (requisito del proyecto)

La ficha pide un conteo automático vs. manual de **5 minutos**. El clip público
incluido dura 21.5 s, así que el número de 5 minutos debe salir de **tu propio
video**. El procedimiento es el mismo y ya está automatizado:

```bash
# 1) graba 5 min con cámara fija (o recorta un video largo a 300 s)
# 2) cuenta (el pipeline procesa el video completo)
python -m vehicle_counter count \
  --video data/raw_videos/mi_video_5min.mp4 \
  --weights models/yolo26n.pt --out outputs/mi_video_5min

# 3) conteo manual (edita el CSV con lo que veas en el video)
python scripts/datos/make_manual_count.py --out outputs/mi_video_5min/manual_count.csv

# 4) % de error
python -m vehicle_counter evaluate \
  --pred outputs/mi_video_5min/summary.json \
  --manual outputs/mi_video_5min/manual_count.csv \
  --out outputs/mi_video_5min/evaluation
```

- A ~6 FPS en CPU, 5 min de video a 25 fps (7500 cuadros) tardan ~20 min; en GPU
  (Colab T4) baja a ~1–2 min.
- El resultado de 21.5 s (9/9, 0 %) valida el pipeline y el criterio de conteo;
  el % de error de 5 min se reporta con el video propio usando exactamente estos
  comandos.
- Para revisar el conteo manual con apoyo visual, usa los recortes
  `crossings/*.jpg` y `events.csv` que genera el paso 2.

---

## 4. Experimento 1 — Ajuste fino con ~150 cuadros

### 4.1 Dataset sintético (prueba de humo)

Generado con:

```bash
python scripts/datos/make_synthetic_dataset.py --out data/synthetic_dataset
```

| Propiedad | Valor |
|---|---|
| Imágenes | 150 (5 sesiones × 30) |
| Clases | auto (175 instancias), moto (52), microbús (49) |
| Split | train: sesiones 01–03 (90) · val: sesión 05 (30) · test: sesión 04 (30) |
| Fuga de datos | **ninguna** (`leakage_report.json`, `ok: true`) |
| Validación de etiquetas | `ok: true` (0 líneas inválidas) |

El split es **por sesión completa**; el chequeo de hashes se desactiva solo para
este dataset porque todas las sesiones comparten el mismo fondo sintético (daría
falsos positivos). La garantía real es que ninguna sesión aparece en dos splits.

### 4.2 Entrenamiento

```bash
python -m vehicle_counter train \
  --data data/synthetic_dataset/data.yaml \
  --weights models/yolo26n.pt \
  --epochs 20 --imgsz 320 --batch 8 --device cpu \
  --project runs/detect --name synthetic_n --seed 0
```

Se entrenaron **dos** variantes (nano y small) con los mismos datos y semilla
(`seed = 0`, 20 épocas, `imgsz = 320`, `batch = 8`, CPU):

| Modelo base | Tiempo de pared | Mejor época | mAP@50 | mAP@50-95 | Precisión | Recall |
|---|---:|---:|---:|---:|---:|---:|
| `yolo26n` (`synthetic_n`) | 194.12 s | 15 | 0.940 | 0.688 | 0.902 | 0.933 |
| `yolo26s` (`synthetic_s`) | 422.40 s | 15 | 0.995 | 0.809 | 0.984 | 0.981 |

- `yolo26s` tarda **2.18×** más que `yolo26n` (422.4 s vs. 194.1 s) y mejora el
  mAP@50-95 en **+0.121** (0.809 vs. 0.688) sobre la validación sintética.
- Ambas curvas descienden de forma monótona en pérdida y estabilizan la métrica
  alrededor de la época 15; no hay sobreajuste evidente en 20 épocas.
- Pesos: `runs/detect/synthetic_n/weights/best.pt`,
  `runs/detect/synthetic_s/weights/best.pt`.

> **Aviso:** estas cifras son una **prueba de humo** sobre datos sintéticos. Sirven
> para verificar el pipeline de entrenamiento, el split por sesión y la generación
> de curvas; **no** son el mAP del proyecto sobre tráfico real.

![Curvas de entrenamiento — yolo26n](../figures/training_n_results.png)

![Curvas de entrenamiento — yolo26s](../figures/training_s_results.png)

Curvas y artefactos: `runs/detect/synthetic_n/results.png` · `results.csv` ·
`training_meta.json` (ídem para `synthetic_s`). Matrices de confusión:
`docs/figures/confusion_n.png` y `docs/figures/confusion_s.png`.

---

## 5. Experimento 2 — Original vs. ajustado

Se compara `yolo26n.pt` **original** (COCO, 80 clases) contra los modelos
**ajustados** con las 3 clases del proyecto (`auto`, `moto`, `microbús`). Se usan
dos vistas complementarias.

### 5.1 Tabla comparativa: mAP en validación y prueba (sintético, mismas imágenes)

Para medir el modelo original sobre **las mismas imágenes y cajas** que el ajustado,
el dataset se copia con los índices de COCO (`auto→car`, `moto→motorcycle`,
`microbús→bus`) y se valida limitando las métricas a esas clases:

```bash
python -m vehicle_counter remap-coco --data data/synthetic_dataset/data.yaml --out data/synthetic_dataset_coco
python -m vehicle_counter benchmark --weights models/yolo26n.pt models/yolo26s.pt   --data data/synthetic_dataset_coco/data.yaml --classes 2 3 5 --split test --imgsz 320
python -m vehicle_counter benchmark   --weights runs/detect/synthetic_n/weights/best.pt runs/detect/synthetic_s/weights/best.pt   --data data/synthetic_dataset/data.yaml --split test --imgsz 320
```

Un renglón por modelo (mismas 30 imágenes de val y 30 de test, `imgsz = 320`, CPU):

| Modelo | mAP@50 val | mAP@50‑95 val | mAP@50 test | mAP@50‑95 test | Precisión test | Recall test | Tiempo entreno | Latencia CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo26n` original (COCO) | 0.248 | 0.129 | 0.245 | 0.117 | 0.228 | 0.419 | — | ~84 ms |
| `yolo26s` original (COCO) | 0.178 | 0.109 | 0.251 | 0.140 | 0.615 | 0.320 | — | ~208 ms |
| `yolo26n` ajustado | 0.940 | 0.688 | 0.947 | 0.695 | 0.900 | 0.942 | 194 s | ~81 ms |
| `yolo26s` ajustado | 0.995 | 0.809 | 0.995 | 0.777 | 0.979 | 0.980 | 422 s | ~204 ms |

Fuentes: `outputs/reports/orig_{val,test}/` y `outputs/reports/ajust_{val,test}/`.

**Lectura:** el original casi no reconoce los vehículos sintéticos (mAP@50 ≈ 0.25):
son dibujos sencillos, muy distintos de las fotos de COCO. El ajuste fino sube el
mAP@50 de prueba a 0.95–0.995. Small mejora el mAP@50‑95 de validación (+0.12),
pero en prueba la ventaja baja a +0.08 y tarda 2.2× más en entrenar y ~2.5× más por
cuadro. Val y test dan cifras parecidas, señal de que no hay fuga entre sesiones.

> ⚠️ Es una **prueba de humo**: valida el método de comparación, no el desempeño en
> la calle. Con el dataset propio se corren exactamente los mismos comandos.

### 5.2 Conteo en el video sintético (verdad conocida)

El video `outputs/synthetic/synthetic_traffic.mp4` tiene **16 cruces** conocidos
(10 autos, 4 motos, 2 camiones). Se corre el mismo pipeline con cada modelo:

| Modelo | Pesos | Total | Auto | Moto | Microbús | Camión | Error total | FPS (CPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| original COCO (n) | `models/yolo26n.pt` | 0 | 0 | 0 | 0 | 0 | 100.00 % | 12.6 |
| ajustado (n) | `runs/detect/synthetic_n/weights/best.pt` | 16 | 12 | 4 | 0 | 0 | 0.00 % | 16.3 |
| ajustado (s) | `runs/detect/synthetic_s/weights/best.pt` | 16 | 12 | 4 | 0 | 0 | 0.00 % | 7.9 |

- El modelo COCO no detecta nada en la escena sintética (dominio muy distinto a
  fotos reales): el ajuste fino es lo que hace funcionar el conteo aquí.
- Una corrida anterior daba 12 autos y **0 motos** por un bug de alias
  (`moto: motocicleta` en `configs/default.yaml`) que descartaba la clase `moto`
  del modelo ajustado. Ya está corregido y cubierto por una prueba.
- Fuente: `outputs/analysis/finetune_comparison.md` (`scripts/experimentos/run_finetune_comparison.py`).

> El modelo ajustado solo conoce `auto/moto/microbús`; los 2 camiones del video
> se reparten entre esas clases. Por eso el **total** y el conteo de auto/moto
> son las métricas comparables; el desglose de camión no aplica al ajustado.
> El modelo original (COCO) sí distingue `truck`, pero puede confundir clases.

---

## 6. Experimento 3 — Nano vs. small

### 6.1 Latencia real (video `vehicles.mp4`, 1280 px, imgsz 960)

Medida con `python -m vehicle_counter benchmark` sobre 20 cuadros del video real.

| Modelo | Parámetros | Latencia media (ms/cuadro) | FPS (CPU) |
|---|---:|---:|---:|
| `yolo26n` | 2.4 M | 86.09 | 11.62 |
| `yolo26s` | 9.5 M | 207.79 | 4.81 |

`yolo26s` es **~2.4× más lento** que `yolo26n` en CPU, con ~4× más parámetros.

### 6.2 mAP en COCO128 (sanity check, **no** validación limpia)

COCO128 es un subconjunto de `train2017` de COCO, por lo que los modelos
preentrenados ya vieron esas imágenes. Sirve solo como **sanity check** de que
los pesos y la evaluación funcionan; **no** es una estimación honesta de
generalización.

| Modelo | mAP@50 | mAP@50-95 | Precisión | Recall |
|---|---:|---:|---:|---:|
| `yolo26n` | 0.558 | 0.426 | 0.621 | 0.523 |
| `yolo26s` | 0.677 | 0.509 | 0.658 | 0.631 |

Clases evaluadas: `car` (2), `motorcycle` (3), `bus` (5), `truck` (7).

### 6.3 Comparación real de conteo (video `vehicles.mp4`)

| Modelo | Total | Auto | Camión | Error vs. manual | FPS CPU | Tiempo de pared |
|---|---:|---:|---:|---:|---:|---:|
| `yolo26n` | 9 | 8 | 1 | **0 %** | **6.34** | 84.9 s |
| `yolo26s` | 9 | 8 | 1 | **0 %** | 3.54 | 152.0 s |

Ambos modelos cuentan exactamente los mismos 9 vehículos (8 autos + 1 camión),
pero `yolo26s` tarda **1.8× más** en CPU. Para este video, el modelo nano es
suficiente; el small no mejora el conteo.

Eventos de `yolo26s`: 9, con los mismos tiempos (0.36, 0.72, 0.76, 3.24, 8.36,
13.84, 16.48, 16.84, 19.20 s) y 0 duplicados suprimidos.

### 6.4 mAP limpio

Para el mAP real del proyecto, ejecuta con **tu** dataset etiquetado:

```bash
python -m vehicle_counter benchmark \
  --weights models/models/yolo26n.pt models/yolo26s.pt \
  --data data/dataset/data.yaml --split val \
  --video data/raw_videos/mi_video.mp4 \
  --out outputs/reports
```

---

## 7. Reproducibilidad

```bash
# 1) entorno
python -m pip install -r requirements.txt

# 2) demo real
python scripts/datos/download_data.py --demo
python -m vehicle_counter count --config configs/demo_vehicles.yaml

# 3) evaluación manual
python -m vehicle_counter evaluate \
  --pred outputs/demo/summary.json \
  --manual outputs/demo/manual_count.csv \
  --out outputs/demo/evaluation

# 4) dataset sintético + entrenamiento
python scripts/datos/make_synthetic_dataset.py --out data/synthetic_dataset
python -m vehicle_counter train --data data/synthetic_dataset/data.yaml \
  --weights models/yolo26n.pt --epochs 20 --imgsz 320 --batch 8 --device cpu \
  --project runs/detect --name synthetic_n

# 4.1) original vs. ajustado (conteo con verdad conocida)
python scripts/experimentos/run_finetune_comparison.py

# 4.2) mAP del ajustado en test (val + test en la tabla)
python -m vehicle_counter benchmark \
  --weights runs/detect/synthetic_n/weights/best.pt \
          runs/detect/synthetic_s/weights/best.pt \
  --data data/synthetic_dataset/data.yaml --split test --imgsz 320 \
  --video outputs/synthetic/synthetic_traffic.mp4 --frames 5 \
  --out outputs/reports/test

# 5) benchmark n vs s
python -m vehicle_counter benchmark \
  --weights models/models/yolo26n.pt models/yolo26s.pt \
  --data coco128.yaml --classes 2 3 5 7 \
  --video data/external_videos/vehicles.mp4 \
  --out outputs/reports

# 6) análisis de errores
python scripts/experimentos/run_error_analysis.py
```

---

## 8. Limitaciones

- **Datos reales:** el ajuste fino con datos reales requiere ~150 cuadros
  etiquetados del video propio; el dataset incluido es sintético (prueba de humo).
- **COCO128:** sus métricas están infladas porque pertenece a `train2017` de COCO.
- **Clases ausentes en el clip real:** no hay motos ni microbuses; el demo
  sintético cubre las tres clases.
- **CPU:** ~6 FPS; para tiempo real se recomienda GPU (Colab T4).
- **Privacidad:** los recortes de cruces pueden contener placas; no se versionan.
