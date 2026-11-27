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

Integrantes: Isaac y **[nombre de tu pareja]** · 2026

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
- **Una vez por línea:** si el mismo ID "regresa" sobre la línea (temblor de la
  caja), ese cruce de regreso no se cuenta; queda en `suppressed.csv` como
  `reverse_crossing`.
- **Anti-doble-conteo:** si dos IDs cruzan casi en el mismo punto y tiempo
  (cambio de ID tras una oclusión), el segundo se marca como duplicado (`id_switch`).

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

## Diapositiva 7 — Experimentos (estado real)

| # | Experimento | Estado |
|---|---|---|
| 1 | Ajuste fino con ~150 cuadros | **Prueba de humo** con 150 imágenes sintéticas. **Pendiente** con cuadros propios |
| 2 | Original vs. ajustado | **Prueba de humo**: mAP en val y test sobre las mismas imágenes (clases COCO remapeadas) y conteo con verdad conocida. **Pendiente** con datos propios |
| 3 | Nano vs. small | Latencia CPU y GPU medida; mAP solo sintético. **Pendiente** con datos propios |
| 4 | Automático vs. manual (5 min) | Clip público 21.5 s: 9/9. Video propio de 5 min ya contado automáticamente; **pendiente el conteo manual** |

**Tabla comparativa — prueba de humo (dataset sintético, mismas imágenes, `imgsz` 320, CPU)**

| Modelo | mAP@50 val | mAP@50‑95 val | mAP@50 test | mAP@50‑95 test | Tiempo entreno | Latencia CPU |
|---|---:|---:|---:|---:|---:|---:|
| `yolo26n` original (COCO) | 0.248 | 0.129 | 0.245 | 0.117 | — | ~84 ms |
| `yolo26s` original (COCO) | 0.178 | 0.109 | 0.251 | 0.140 | — | ~208 ms |
| `yolo26n` ajustado | 0.940 | 0.688 | 0.947 | 0.695 | 194 s | ~81 ms |
| `yolo26s` ajustado | 0.995 | 0.809 | 0.995 | 0.777 | 422 s | ~204 ms |

> ⚠️ Datos **sintéticos**: demuestran que el flujo de entrenamiento y evaluación
> funciona y es comparable (mismas imágenes y cajas para los 4 modelos), **no** el
> desempeño en la calle. Esta tabla se reemplaza con la del dataset propio.

**Video propio (5 min, Colab T4):** 63 cruces automáticos (59 autos, 3 motos,
1 camión, 0 microbuses) con la versión anterior del contador, que contaba dos
veces los regresos por temblor. Hay que volver a correrlo y hacer el conteo manual.
Velocidad en GPU: nano 16 ms/cuadro (61 FPS), small 19 ms (52 FPS).

---

## Diapositiva 8 — Análisis de errores (resumen)

Fallas **observadas** (con evidencia):

1. **Caso límite al inicio:** vehículo ya sobre la línea en el cuadro 0.
2. **Sensibilidad a la línea:** mover `y` ±0.05 cambia el total de 7 a 10.
3. **Pérdida por stride:** con `stride = 5` se pierden 3 de 9 cruces.
4. **Resolución de inferencia:** `imgsz = 640` pierde 1 de 9.
5. **Mismo vehículo contado dos veces (video propio):** el ID 3882 cruzó bajando
   y "subiendo" 0.3 s después por temblor de la caja → corregido contando una vez
   por línea.
6. **Confusión de clase:** camión vs. microbús/auto; 0 microbuses en 5 min de
   calle sugiere que COCO los etiqueta como `car`/`truck` (por verificar con recortes).

Riesgos **no observados** en los datos actuales: umbral de confianza, oclusión
con cambio de ID, entradas/salidas en los bordes.

> Detalle con evidencia y tablas en `docs/entregables/analisis_errores.md`.

---

## Diapositiva 9 — Limitaciones y privacidad

- El clip público no tiene motos ni microbuses; la escena sintética cubre las tres clases.
- El mAP real del proyecto requiere etiquetar ~150 cuadros del video propio.
- En CPU no es tiempo real (~6 FPS); en GPU (Colab T4) sí (~16 FPS con todo el pipeline).
- **Privacidad:** el video anotado y los recortes pixelan la franja inferior de cada
  vehículo (placas) y, opcionalmente, a las personas (`output.privacy_blur`). Es una
  heurística: se revisa el video antes de mostrarlo. Videos y recortes no se versionan.

---

## Diapositiva 10 — Conclusiones

- Pipeline modular y reproducible: detección + seguimiento + conteo + reportes, con 61 pruebas automáticas.
- En el clip público: 9/9 con `yolo26n`; `yolo26s` da el mismo conteo y es ~2.4× más lento en CPU.
- En GPU la diferencia nano/small es pequeña (16 vs. 19 ms/cuadro).
- El análisis de errores es cuantitativo: la posición de la línea, el `stride` y el
  `imgsz` son las decisiones que más cambian el conteo.
- Un error real del video propio (doble conteo por temblor) llevó a una corrección
  del contador con prueba de regresión.

**Pendiente para la entrega:** dataset propio etiquetado, tabla con datos propios y
conteo manual de 5 min.

---

## Diapositiva 11 — Referencias

- Ultralytics YOLO26 — <https://docs.ultralytics.com/models/yolo26/>
- COCO — <https://cocodataset.org/>
- ByteTrack — <https://arxiv.org/abs/2110.06864>
- Roboflow Supervision — <https://github.com/roboflow/supervision>
- Detalle completo: `docs/proyecto/fuentes.md`
