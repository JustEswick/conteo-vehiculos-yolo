# Proyecto 6 — Conteo de vehículos

Cuenta **autos, motos y microbuses** que cruzan una **línea virtual** en un video de
cámara fija, por tipo y por sentido. Usa **Ultralytics YOLO26** para detectar,
**ByteTrack** para seguir a cada vehículo entre cuadros y una regla geométrica para
contar cada vehículo **una sola vez**.

Proyecto final del curso de Machine Learning. La ficha del curso es material del
profesor y no se publica; sus requisitos están resumidos en
[`docs/proyecto/checklist_entrega.md`](docs/proyecto/checklist_entrega.md).

---

## Cómo funciona

```
 video ─► YOLO26 ─────────► ByteTrack ──────────► línea virtual ──────► contador
          ¿qué hay y dónde?  ¿es el mismo vehículo   ¿su punto inferior    auto / moto /
          (cajas + clase)    del cuadro anterior?     cambió de lado?       microbús / camión
                             (ID por vehículo)        + anti‑doble‑conteo   por sentido
```

1. **Detección:** YOLO26 (preentrenado en COCO, ajustado con cuadros propios) encuentra
   vehículos y les asigna clase. Las clases COCO se traducen: `car→auto`,
   `motorcycle→moto`, `bus→microbús`, `truck→camión`.
2. **Seguimiento:** ByteTrack le da a cada vehículo un ID estable entre cuadros.
3. **Conteo:** cuando el punto inferior‑central de la caja pasa de un lado de la línea
   al otro (con un margen para ignorar temblores), se registra un cruce. Si el tracker
   cambia el ID del mismo vehículo, un filtro espacio‑temporal evita contarlo dos veces.
4. **Salidas:** video anotado, `summary.json`, `events.csv` y un recorte de cada
   vehículo contado para auditar.

## Inicio rápido

```powershell
python -m pip install -r requirements.txt
python scripts/datos/download_data.py                              # clip público de demo
python -m vehicle_counter count --config configs/demo_vehicles.yaml   # → outputs/demo/
```

Sin GPU ni descargas: `python -m vehicle_counter synthetic --out outputs/synthetic`
corre todo el pipeline sobre una escena sintética con verdad conocida.

Con tu propio video: ver las [guías](docs/README.md), empezando por
[grabar el video](docs/guias/02_grabar_video.md).

## Estructura

```
├── README.md                este archivo
├── configs/                 YAML: modelo, línea virtual, umbrales del contador
├── src/vehicle_counter/     el paquete (ver docs/proyecto/arquitectura.md)
│   ├── cli.py               `python -m vehicle_counter <comando>`
│   ├── core/                reglas del conteo: config, geometría, cruce de línea
│   ├── detection/           YOLO26 + seguimiento
│   ├── video/               procesar el video y dibujar
│   ├── dataset/             cuadros, split por sesión sin fuga, datos sintéticos
│   └── experiments/         ajuste fino, benchmark, % de error, reportes
├── scripts/
│   ├── datos/               descargar demo, vista previa de línea, plantilla de conteo manual
│   └── experimentos/        original vs. ajustado, sensibilidad
├── tests/                   pruebas (`python -m pytest -q`)
├── notebooks/               notebook de Colab (entregable 1)
├── docs/
│   ├── README.md            índice de la documentación
│   ├── guias/               01 instalación → 07 demo en vivo
│   ├── entregables/         experimentos, análisis de errores, presentación
│   ├── proyecto/            arquitectura, estado y roadmap, checklists, fuentes
│   ├── enunciado/           PDF de la ficha (solo local, no se publica)
│   └── figures/             imágenes de los documentos
│
│   ── no se versionan (se generan o son pesados) ──
├── data/
│   ├── raw_videos/          VIDEOS PROPIOS (datos del proyecto)
│   ├── external_videos/     clips públicos de demo
│   ├── frames/              cuadros extraídos para etiquetar
│   ├── dataset/             dataset YOLO propio (train/val/test por sesión)
│   └── synthetic_dataset/   150 imágenes sintéticas (prueba de humo)
├── models/                  pesos COCO: yolo26n.pt, yolo26s.pt
├── runs/detect/             entrenamientos (best.pt, curvas)
├── datasets/                descargas de Ultralytics (coco128)
├── outputs/                 videos anotados, métricas, reportes
└── privado/                 notas personales
```

## Entregables y experimentos

| Ficha del curso | Dónde | Estado |
|---|---|---|
| **Notebook entregable** | [`notebooks/proyecto6_conteo_vehiculos.ipynb`](notebooks/proyecto6_conteo_vehiculos.ipynb) | Ejecutado completo en Colab (T4) con datos propios: 4 modelos, mAP val/test, conteo de 5 min vs. manual, sensibilidad y demo |
| Notebook ligero | [`notebooks/conteo_vehiculos_colab.ipynb`](notebooks/conteo_vehiculos_colab.ipynb) | Clona el repo; conteo con video propio y experimentos por secciones |
| Tabla comparativa | [`docs/entregables/experimentos.md`](docs/entregables/experimentos.md) | Con datos sintéticos/públicos; falta la versión con datos propios |
| Análisis de errores | [`docs/entregables/analisis_errores.md`](docs/entregables/analisis_errores.md) | 8 fallas en el clip público; falta repetir con el video propio |
| Presentación | [`docs/entregables/presentacion.md`](docs/entregables/presentacion.md) | Guion listo; faltan diapositivas y ensayo |
| Exp. 1 — ajuste fino ~150 cuadros | `vehicle_counter train` | Probado con datos sintéticos |
| Exp. 2 — original vs. ajustado | `vehicle_counter remap-coco` + `benchmark`, `scripts/experimentos/run_finetune_comparison.py` | mAP val/test y conteo, probados con datos sintéticos |
| Exp. 3 — nano vs. small | `vehicle_counter benchmark` | Probado (COCO128 + clip público) |
| Exp. 4 — conteo vs. manual 5 min | `vehicle_counter evaluate` | Probado con 21.5 s (0 % de error) |

**Lo que falta son los datos propios.** La lista exacta de lo que hay que generar está
en [`docs/proyecto/checklist_datos_propios.md`](docs/proyecto/checklist_datos_propios.md)
y el plan por fases en [`docs/proyecto/estado_y_roadmap.md`](docs/proyecto/estado_y_roadmap.md).

## Comandos principales

| Comando | Para qué |
|---|---|
| `python -m vehicle_counter count --config <yaml> --video <mp4>` | Contar vehículos |
| `python -m vehicle_counter preview --config <yaml> --video <mp4>` | Ver dónde queda la línea |
| `python -m vehicle_counter evaluate --pred <summary.json> --manual <csv>` | % de error vs. conteo manual |
| `python -m vehicle_counter extract / split / audit` | Preparar el dataset sin fuga |
| `python -m vehicle_counter remap-coco --data <data.yaml> --out <dir>` | Medir el modelo COCO original sobre tu dataset |
| `python -m vehicle_counter train --data <data.yaml>` | Ajuste fino |
| `python -m vehicle_counter benchmark --weights <a.pt> <b.pt>` | mAP y velocidad |

`python -m vehicle_counter <comando> --help` muestra todas las opciones.

## Pruebas

```powershell
python -m pytest -q
```

Cubren geometría de la línea, anti‑doble‑conteo, cambio de ID del tracker, cálculo del
% de error, split sin fuga, alias de clases y un pipeline completo con detector simulado.

## Privacidad y fuentes

- El video anotado y los recortes pixelan la zona de placas de cada vehículo (y, opcional, a las personas: `output.privacy_blur`). Es una heurística: revisa el video antes de mostrarlo. Videos, recortes y salidas no se versionan.
- Se usan pesos genéricos COCO (permitido por la ficha); **no** un modelo ya entrenado
  para contar vehículos.
- Datasets y modelos citados en [`docs/proyecto/fuentes.md`](docs/proyecto/fuentes.md).
