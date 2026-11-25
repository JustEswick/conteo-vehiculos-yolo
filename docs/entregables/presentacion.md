# Presentación — Proyecto 6: Conteo de vehículos

> Formato de diapositivas: cada bloque separado por `---` es una diapositiva.
> Para exportar a PDF/HTML puedes usar Marp, Pandoc o PowerPoint.

---

## Diapositiva 1 — Título

# Conteo de vehículos que cruzan una línea virtual

**Proyecto 6 — Machine Learning**

- Detección: YOLO26 (COCO)
- Seguimiento: ByteTrack
- Conteo: geometría de línea + anti-doble-conteo

Autor: Isaac · 2026

---

## Diapositiva 2 — Problema

**¿Cuántos vehículos de cada tipo cruzan una línea en un video?**

- Clases objetivo: **auto**, **moto**, **microbús** (+ camión como extra).
- Video de cámara fija (autopista o calle).
- Se necesita un conteo automático, reproducible y auditable.

**Dificultades:**

- Oclusiones y cambios de ID del tracker.
- Vehículos pequeños/lejanos.
- Vehículos que ya están sobre la línea al inicio.
- Distintas iluminaciones y ángulos.

---

## Diapositiva 3 — Objetivos y requisitos

1. Demo funcional con video anotado, línea virtual y contadores por tipo.
2. Ajuste fino con **~150 cuadros** etiquetados.
3. Comparar **original vs. ajustado**.
4. Comparar **nano vs. small** (precisión y velocidad).
5. Comparar **conteo automático vs. manual** (% de error).
6. Análisis de **≥5 fallas** explicadas.
7. Sin fuga de datos: split por **sesión/video**, no por cuadro.
8. Privacidad: sin placas ni caras legibles.

---

## Diapositiva 4 — Pipeline

```
Video
  │
  ▼
YOLO26 (detección de auto/moto/microbús/camión)
  │
  ▼
ByteTrack (ID estable por vehículo)
  │
  ▼
Punto de contacto con el suelo (centro inferior)
  │
  ▼
Contador de línea (histéresis + anti-doble-conteo)
  │
  ├──▶ Video anotado (cajas, IDs, línea, HUD)
  ├──▶ events.csv (un renglón por cruce)
  └──▶ summary.json (conteos por clase y sentido)
```

---

## Diapositiva 5 — Lógica de conteo

- Línea horizontal `y = 0.60` (normalizada).
- Punto de referencia: **centro inferior** de la caja.
- `d = y_suelo − y_línea`:
  - `d > 0` → abajo (`down`, hacia la cámara).
  - `d < 0` → arriba (`up`, alejándose).
- Se cuenta cuando el lado cambia y el track tiene `≥ min_hits` cuadros.
- **Histéresis** de 4 px para evitar temblores.
- **Anti-doble-conteo:** si dos IDs cruzan casi en el mismo punto y tiempo
  (cambio de ID tras una oclusión), el segundo se marca como duplicado.

---

## Diapositiva 6 — Demo real

**Video:** autopista 4K, cámara fija, 21.5 s, 538 cuadros.

| Clase | Automático | Manual | Error |
|---|---:|---:|---:|
| Auto | 8 | 8 | 0 % |
| Moto | 0 | 0 | 0 % |
| Microbús | 0 | 0 | 0 % |
| Camión | 1 | 1 | 0 % |
| **Total** | **9** | **9** | **0 %** |

- **YOLO26n**, 1280 px de proceso, 960 px de inferencia.
- **~6.3 FPS en CPU** (Ryzen 5 2600).
- 0 duplicados suprimidos; 9 eventos auditables con recorte.

> El camión blanco del inicio ya había cruzado antes del primer cuadro; por eso
> no se cuenta (caso límite documentado).

---

## Diapositiva 7 — Experimentos

| # | Experimento | Estado |
|---|---|---|
| 1 | Ajuste fino con ~150 cuadros | **Hecho** (prueba de humo): 150 sint., 20 épocas, nano y small |
| 2 | Original vs. ajustado | **Hecho**: conteo en video con verdad conocida + mAP en val |
| 3 | Nano vs. small | **Hecho**: latencia real + COCO128 (sanity) + conteo |
| 4 | Automático vs. manual | **Hecho**: 9/9, 0 % en el clip; 5 min con tu video |

**Split sin fuga:** sesiones completas a train/val/test + auditoría de hashes.
El clip de demo dura 21.5 s; el conteo de 5 min se corre con el video propio
(mismos comandos, `--video` de 300 s).

| Modelo | Entrenamiento | Evaluación | mAP@50 | mAP@50-95 | Precisión | Conteo demo real | FPS CPU | Tiempo entreno |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `yolo26n` | COCO (original) | COCO128* | 0.558 | 0.426 | 0.621 | **9/9 (0 %)** | **6.34** | — |
| `yolo26s` | COCO (original) | COCO128* | 0.677 | 0.509 | 0.658 | **9/9 (0 %)** | 3.54 | — |
| `yolo26n` ajustado | 150 sint. | val sintética† | 0.940 | 0.688 | 0.902 | ver sección 5 | — | 194 s |
| `yolo26s` ajustado | 150 sint. | val sintética† | 0.995 | 0.809 | 0.984 | ver sección 5 | — | 422 s |

\* COCO128 es subconjunto de COCO `train2017`: **sanity check**, no validación limpia.
† Prueba de humo sobre datos sintéticos; no sustituye el mAP con tu dataset real.
Las métricas de filas distintas **no** son comparables entre sí (distintos datos);
la comparación válida es dentro de cada bloque (n vs. s, original vs. ajustado).

---

## Diapositiva 8 — Análisis de errores (resumen)

1. **Caso límite al inicio:** vehículo ya sobre la línea en el cuadro 0.
2. **Sensibilidad a la línea:** mover `y` cambia qué vehículos cruzan.
3. **Pérdida por stride:** procesar 1 de cada N cuadros puede saltar cruces rápidos.
4. **Umbral de confianza:** vehículos lejanos caen bajo `conf`.
5. **Resolución:** a 640 px se pierden objetos pequeños.
6. **Confusión de clase:** camiones blancos vs. microbús/auto.
7. **Oclusión / cambio de ID:** el dedup lo mitiga, pero no es infalible.

> Detalle con evidencia y tablas en `docs/entregables/analisis_errores.md`.

---

## Diapositiva 9 — Limitaciones y privacidad

- El video de ejemplo no tiene motos ni microbuses; el demo real cubre autos y
  un camión. La escena sintética cubre las tres clases.
- El mAP real del proyecto requiere etiquetar ~150 cuadros del video propio.
- En CPU no es tiempo real; en GPU (Colab T4) sí.
- No se publican placas ni caras; los recortes de auditoría no se versionan.

---

## Diapositiva 10 — Conclusiones

- Pipeline modular y reproducible: detección + tracking + conteo + reportes.
- **0 % de error** en el clip de demo (9/9) con `yolo26n` en CPU.
- `yolo26s` es más preciso pero ~2.4× más lento en CPU.
- El ajuste fino y la comparación n/s quedan listos para ejecutarse con el
  dataset real del proyecto.
- El análisis de errores es cuantitativo: mover la línea ±0.05 da 7–10 vehículos
  y `stride = 5` pierde 3 de 9 cruces; la configuración del demo (línea 0.60,
  `stride = 1`, `conf = 0.25`, 1280 px) es la más estable.

**Trabajo futuro:** dataset propio con las 3 clases, GPU, y despliegue en vivo.

---

## Diapositiva 11 — Referencias

- Ultralytics YOLO26 — <https://docs.ultralytics.com/models/yolo26/>
- COCO — <https://cocodataset.org/>
- ByteTrack — <https://arxiv.org/abs/2110.06864>
- Roboflow Supervision — <https://github.com/roboflow/supervision>
- Detalle completo: `docs/proyecto/fuentes.md`
