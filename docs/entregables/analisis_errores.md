# Análisis de errores

El objetivo de esta sección es explicar **por qué** el conteo puede fallar, con
evidencia del video real y experimentos de sensibilidad. No basta con decir
"el modelo se equivoca": cada falla se documenta con su causa, su efecto en el
conteo y una mitigación.

## A. Fallas en nuestro video (Sesion_01, corrida de Colab)

Evidencia: `notebooks/proyecto6_conteo_vehiculos.ipynb`, celdas 8.2 (conteo de 5 min con 4 modelos),
10.1 (sensibilidad, primer minuto, `ajustado_n`) y 10.2 (cruces suprimidos y de menor confianza).
Las secciones B en adelante son el análisis previo con el clip público `vehicles.mp4`.

### A1 — Subconteo sistemático por la geometría de la línea (efecto principal)

**Qué pasa:** los cuatro modelos cuentan 56–61 vehículos contra 93 del conteo manual (error 34–40 %).
**Evidencia:** tabla de la celda 8.2; sensibilidad de la celda 10.1:

| Variante (1.er minuto) | Línea `y` | Total |
|---|---:|---:|
| `base` | 0.60 | 14 |
| `linea_menos_0.05` | 0.55 | **17** (+21 %) |
| `linea_mas_0.05` | 0.65 | 14 |
| `stride_3`, `stride_5`, `conf_0.10`, `conf_0.50`, `ancho_640`, `imgsz_640` | 0.60 | 14 |

**Causa:** modelos muy distintos (nano/small, COCO/ajustado) fallan casi igual, y solo la posición de la
línea mueve el conteo; el problema es de **geometría**, no de detección. Hipótesis más probable (no
verificada vehículo por vehículo): en la vista elevada de Sesion_01 parte de los vehículos no cruzan
`y = 0.60` dentro del cuadro (dan vuelta, se incorporan o salen por un lado), mientras que el conteo
manual registró todos los que pasan por la avenida.
**Efecto:** −32 a −37 vehículos en 5 min.
**Mitigación:** calibrar la línea contra el conteo manual en un minuto distinto, usar una línea por sentido
de circulación o un polígono en lugar de una línea horizontal, y definir por escrito el criterio del conteo
manual ("cuenta si cruza la línea amarilla").

### A2 — Clases minoritarias: motos, microbuses y camiones

**Qué pasa:** ningún modelo cuenta los 2 microbuses; `ajustado_n` cuenta 0 de 5 motos y los ajustados
0 de 2 camiones.
**Evidencia:** celda 8.2 (error 100 % en microbús para los 4 modelos; moto 40–100 %).
**Causa:** el dataset tiene ~13 cajas originales de moto en train y el ajustado no tiene clase camión (no
se etiquetó); en COCO un microbús suele salir como `bus` o `truck` y no siempre supera el umbral.
**Efecto:** −2 a −9 vehículos según el modelo; el error por clase es mucho peor que el total.
**Mitigación:** etiquetar más motos/microbuses (o sobremuestrearlos) y agregar la clase camión.

### A3 — El mismo vehículo cerca de contarse dos veces (anti‑doble‑conteo en acción)

**Qué pasa:** 4 cruces fueron suprimidos por `ajustado_n` (t = 8.4 s, 115.7 s, 260.1 s y 291.6 s). El
ID 6558 cruza hacia abajo en 04:50 con confianza 0.30 y vuelve a "cruzar" hacia arriba en 04:51.
**Evidencia:** `suppressed.csv` y `events.csv` (celda 10.2).
**Causa:** temblor de la caja sobre la línea y cambios de ID del tracker.
**Efecto:** sin `count_once_per_line` y la deduplicación habrían sido +4 vehículos.
**Mitigación:** ya aplicada (una vez por línea + radio/ventana de deduplicación).

### A4 — Cruces de baja confianza (posible clase equivocada o falso positivo)

**Qué pasa:** cruces contados con confianza 0.30 (04:50, ID 6558) y 0.36 (03:51, ID 5005).
**Evidencia:** celda 10.2, tabla "cruces con menor confianza".
**Causa:** vehículo lejano o parcialmente tapado por otro; la confianza baja suele venir de oclusión.
**Efecto:** riesgo de sumar un vehículo que no es o de asignarle mal la clase.
**Mitigación:** exigir más detecciones del mismo ID antes de contar (`min_hits`) o una confianza mínima
al momento del cruce.

### A5 — Cambio de dominio entre sesiones (por qué el ajuste fino no ayudó en autos)

**Qué pasa:** en `auto`, el ajustado queda por debajo del original en test (0.748 vs. 0.792 en small).
**Evidencia:** tabla de la sección 0.2 de `experimentos.md`; la pérdida de validación es mínima en la época 1.
**Causa:** 150 cuadros únicos de 4 sesiones con 3 resoluciones distintas (1920×1080, 1032×576, 848×476);
val es una vista elevada y test una esquina a nivel de calle. El modelo se especializa en las escenas de
train y olvida parte de lo aprendido en COCO.
**Mitigación:** más sesiones por tipo de vista, misma resolución de grabación, congelar el backbone o
menos épocas.

### Riesgos no medidos en el conteo

- **Noche:** `Sesion_noche` solo está en train; no hay conteo nocturno con conteo manual.
- **Sombras y oclusión fuerte:** no se aislaron casos con minuto y segundo en el video anotado
  (`docs/figures/falla_N.jpg` quedan como pendiente; la celda 10.3 los genera al anotar `mm:ss`).

---

# B. Análisis con el clip público `vehicles.mp4`

## Metodología

1. **Auditoría de los 9 cruces** del demo real con recortes individuales
   (`outputs/demo/crossings/`).
2. **Hoja de contactos** cada 0.4 s y **kymograph** de la línea
   (`docs/figures/contact_sheet.jpg`, `docs/figures/kymograph.jpg`).
3. **Experimentos de sensibilidad** (mismo video, una variable a la vez):
   posición de la línea, `stride`, umbral de confianza y resolución.
4. **Revisión de casos límite** en los extremos del clip (`t≈0` y `t≈21.5 s`).

Los experimentos se reproducen con:

```bash
python scripts/experimentos/run_error_analysis.py
```

Salidas: `outputs/analysis/sensitivity.md`, `sensitivity.json`, `boundary_t0.jpg`.

---

## Falla 1 — Vehículo que ya está sobre la línea en el primer cuadro

**Qué pasa:** el camión blanco (MAN) que aparece en `t = 0` tiene el bumper por
debajo de la línea `y = 0.60`. El contador necesita un **lado previo** para
detectar el cambio; si el track nace ya del lado de abajo, no hay cruce que
contar.

**Evidencia:** `docs/figures/boundary_t0.jpg` y `docs/figures/zoom_00.00.jpg`. En el
primer cuadro la línea cruza la cabina y el bumper ya está por debajo.

**Efecto:** si un humano lo contara, el total sería 10 y el error sería
`|9 − 10| / 10 = 10 %`. Se decidió **no contarlo** porque el cruce ocurrió antes
del inicio del clip; el conteo manual sigue el mismo criterio.

**Mitigación:** empezar a grabar antes de la línea, o inicializar el estado con
la posición del vehículo y marcarlo como "ya cruzó" (no contarlo). Documentar el
criterio en el reporte.

---

## Falla 2 — Sensibilidad a la posición de la línea

**Qué pasa:** mover la línea cambia qué vehículos la cruzan dentro del clip y
cuánto tarda el punto de contacto en alcanzarla.

**Evidencia:** variantes `linea_055` y `linea_065` del experimento de
sensibilidad (misma detección, misma confianza).

| Variante | Línea `y` | Total | Auto | Camión | Eventos |
|---|---:|---:|---:|---:|---:|
| `base` | 0.60 | **9** | 8 | 1 | 9 |
| `linea_055` | 0.55 | **7** | 6 | 1 | 7 |
| `linea_065` | 0.65 | **10** | 8 | 2 | 10 |

**Lectura:** mover la línea solo ±0.05 cambia el total de **7 a 10** (±22 %).
Con `y = 0.55` se pierden dos autos que cruzan cerca del borde inferior; con
`y = 0.65` aparece un segundo camión (el MAN del inicio queda del lado de abajo y
ahora sí se cuenta). Es decir, el conteo **no es robusto a la posición de la
línea** en un clip tan corto: la línea debe fijarse en una zona estable, lejos de
donde los vehículos aparecen/desaparecen, y reportarse siempre su posición.

**Mitigación:** fijar la línea en una región con buena visibilidad; usar dos
líneas y verificar consistencia; reportar el conteo con la línea elegida.

---

## Falla 3 — Pérdida de cruces por `stride` (submuestreo temporal)

**Qué pasa:** procesar 1 de cada N cuadros reduce el costo, pero también reduce
la cantidad de muestras por track. Con `min_hits = 3`, un vehículo rápido que
cruza en menos de 3 muestras puede no alcanzar el mínimo y **no contarse**.

**Evidencia:** variantes `stride_3` y `stride_5`.

| Variante | Stride | Total | Auto | Camión | FPS |
|---|---:|---:|---:|---:|---:|
| `base` | 1 | **9** | 8 | 1 | 6.41 |
| `stride_3` | 3 | **9** | 8 | 1 | 3.76 |
| `stride_5` | 5 | **6** | 5 | 1 | 2.84 |

**Lectura:** con `stride = 3` el total se mantiene (9), pero con `stride = 5` se
pierden **3 de 9** cruces (6/9). La causa es doble: menos muestras por track y
`min_hits = 3`, que exige al menos 3 cuadros procesados antes de aceptar el
cruce. Procesar 1 de cada 5 cuadros baja el tiempo de pared de 83.9 s a 38.0 s
(~2.2× más rápido) a cambio de un **33 % de error** en el conteo. Para contar,
usa `stride = 1`.

**Mitigación:** usar `stride = 1` para conteo; si se necesita velocidad,
reducir `min_hits` proporcionalmente o interpolar la trayectoria entre muestras.

---

## Falla 4 — Umbral de confianza y objetos pequeños/lejanos *(riesgo no observado)*

**Qué pasa:** los vehículos lejanos ocupan pocos píxeles y su confianza baja.
Con `conf = 0.50` se pierden; con `conf = 0.10` aparecen más falsos positivos.

**Evidencia:** variantes `conf_010`, `conf_050` (y la corrida base `conf = 0.25`).

| Variante | Conf | Total | Auto | Camión | FPS |
|---|---:|---:|---:|---:|---:|
| `conf_010` | 0.10 | **9** | 8 | 1 | 6.73 |
| `base` | 0.25 | **9** | 8 | 1 | 6.41 |
| `conf_050` | 0.50 | **9** | 8 | 1 | 6.73 |

**Lectura:** en este clip el conteo es **invariante** al umbral (9 en los tres
casos): no hay vehículos que crucen la línea con confianza entre 0.10 y 0.50.
Esto es bueno para este video, pero **no** garantiza robustez general: en una
escena con vehículos lejanos o de noche, `conf = 0.50` puede perderlos y
`conf = 0.10` puede agregar falsos positivos. El umbral óptimo depende de la
cámara y la distancia a la línea.

**Mitigación:** usar `conf ≈ 0.25–0.35`; aumentar `imgsz`; ajustar el modelo con
ejemplos de vehículos pequeños; validar con conteo manual.

---

## Falla 5 — Resolución de proceso e `imgsz`

**Qué pasa:** reducir el ancho de proceso (640 px) o el tamaño de inferencia
(640 px) hace que los objetos pequeños se pierdan o se fusionen.

**Evidencia:** variantes `ancho_640` e `imgsz_640`.

| Variante | Ancho de proceso | `imgsz` | Total | Auto | Camión | FPS |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 1280 | 960 | **9** | 8 | 1 | 6.4 |
| `ancho_640` | 640 | 960 | **9** | 8 | 1 | 7.3 |
| `imgsz_640` | 1280 | 640 | **8** | 7 | 1 | 9.2 |

**Lectura:** bajar el **ancho de proceso** a 640 px mantuvo el conteo correcto
(9) y subió la velocidad a 7.3 FPS (+14 %). En cambio, bajar el **`imgsz` de
inferencia** a 640 px perdió un auto (8 en total, −11 %) aunque fue el más rápido
(9.2 FPS, +44 %). Es decir, el `imgsz` es el parámetro más sensible: la red ve
menos detalle en los vehículos lejanos y uno de ellos no alcanza a cruzar con
detecciones estables. El demo usa 1280 px de proceso y 960 px de inferencia
justamente para conservar ese detalle; si se necesita más velocidad, conviene
bajar primero el ancho de proceso, no el `imgsz`.

**Mitigación:** 1280 px o más; inferencia por mosaico (tiling) si la cámara es
muy abierta; recortar la región de interés alrededor de la línea.

---

## Falla 6 — Confusión de clase (camión vs. microbús/auto)

**Qué pasa:** COCO distingue `car`, `motorcycle`, `bus` y `truck`, pero un camión
blanco de caja grande puede parecerse a un microbús o a un auto grande. En el
demo, el camión blanco se detectó como `camión` con confianza **0.705**; es una
detección correcta pero no holgada.

**Evidencia:** recorte `outputs/demo/crossings/0006_*camion*_id32_f412.jpg`;
mAP por clase en COCO128 (sección 6.2 de `experimentos.md`), donde `car` es más
fácil que `bus`/`truck`.

**Efecto:** si el camión se clasifica como `microbús`, el total por clase cambia
aunque el total global no. Para el proyecto, `camión` es una clase extra; las
tres obligatorias son `auto`, `moto`, `microbús`.

**Mitigación:** ajuste fino con las clases del proyecto; reglas de tamaño/aspecto
para separar microbús de camión; reportar la matriz de confusión.

---

## Falla 7 — Oclusión y cambio de ID del tracker *(riesgo no observado)*

**Qué pasa:** cuando dos vehículos se cruzan o uno tapa a otro, ByteTrack puede
asignar un ID nuevo al vehículo o intercambiar IDs. El contador podría contar el
mismo vehículo dos veces.

**Evidencia:** en este clip **no se observó**: `suppressed_duplicates = 0` y
ningún vehículo se contó dos veces. (Que los números de ID cambien entre corridas
distintas, p. ej. `58` vs. `56` en `t≈16.8 s`, es normal y no indica inestabilidad.)
Se documenta como riesgo porque el mecanismo existe y está probado en
`tests/test_counter.py`.

**Cómo lo mitiga el código:** `_is_duplicate` solo suprime si:

1. el track anterior **ya no está activo**,
2. el track nuevo **nació poco después** del cruce anterior (`≤ 0.8 s`),
3. el punto de cruce está **cerca** (`≤ 90 px`) y dentro de la ventana temporal
   (`≤ 1.5 s`).

Así no se confunden dos vehículos consecutivos del mismo carril (el de adelante
sigue activo o el de atrás ya existía antes del cruce).

**Riesgo residual:** si el track viejo sigue "activo" durante la oclusión, el
duplicado no se suprime; si un vehículo nuevo aparece justo en el punto de cruce,
puede suprimirse por error. Los tests unitarios cubren ambos casos
(`tests/test_counter.py`).

**Mitigación:** afinar `dedup_radius_px`, `dedup_window_s` y `max_age_s`; usar
BoT-SORT con ReID; contar por trayectoria completa en lugar de por ID puntual.

---

## Falla 8 — Vehículos que entran o salen cerca de la línea

**Qué pasa:** un vehículo que aparece justo sobre la línea o sale del cuadro
antes de acumular `min_hits` no se cuenta. Es el mismo mecanismo de la Falla 1,
pero en los bordes laterales o al final del clip.

**Evidencia:** revisión de los últimos cuadros (`docs/figures/zoom_21.20.jpg`): no hay
vehículos nuevos cruzando después de `t≈19.3 s`; el clip termina sin cruces
pendientes.

**Mitigación:** grabar con margen antes/después de la línea; usar `min_hits = 2`
si el video es corto; revisar los extremos manualmente.

---

## Falla 9 — El mismo vehículo contado dos veces por temblor (video propio)

**Qué pasa:** en el video propio de 5 min (Colab, YOLO26n), el **ID 3882** se contó
bajando en `t = 276.54 s` y subiendo en `t = 276.87 s`. En 0.3 s un vehículo no
regresa: la caja "tembló" sobre la línea más de los 4 px de histéresis. El ID 4631
también aparece contado en ambos sentidos (`t = 247.5 s` y `260.1 s`).

**Evidencia:** `events.csv` de esa corrida (filas con `track_id` 3882 y 4631).

**Causa:** el contador permitía contar un mismo ID **una vez por sentido**. Un
regreso aparente sobre la línea sumaba un segundo vehículo.

**Efecto:** sobreconteo (+1 por cada caso; al menos +2 en los 63 del video).

**Mitigación (aplicada):** `counter.count_once_per_line: true` cuenta cada ID una
sola vez por línea. El cruce de regreso ya no suma y queda en `suppressed.csv` con
`reason = reverse_crossing` para auditarlo. Prueba de regresión:
`tests/test_counter.py::test_reverse_crossing_by_jitter_counted_once`. Pendiente:
volver a correr el video de 5 min y confirmar el nuevo total contra el conteo manual.

---

## Tabla resumen de fallas

| # | Falla | Evidencia | Efecto | Mitigación |
|---:|---|---|---|---|
| 1 | Vehículo ya sobre la línea al inicio | `boundary_t0.jpg` | Subconteo (9 vs. 10) | Empezar antes / documentar |
| 2 | Posición de la línea | `sensitivity.md` | Total 7–10 según `y` (±22 %) | Línea en zona estable |
| 3 | `stride` alto | `sensitivity.md` | `stride_5`: 6/9 (pierde 3) | `stride = 1` |
| 4 | `conf` alto *(no observado)* | `sensitivity.md` | Sin efecto en este clip | `conf ≈ 0.25–0.35` |
| 5 | Resolución baja | `sensitivity.md` | Pierde objetos pequeños | 1280 px / tiling |
| 6 | Confusión de clase | Recorte camión + mAP | Cambia conteo por clase | Ajuste fino / reglas |
| 7 | Oclusión / cambio de ID *(no observado)* | `suppressed = 0` | Doble conteo potencial | Dedup / ReID |
| 8 | Entrada/salida en bordes | `zoom_21.20.jpg` | Subconteo puntual | Márgenes / `min_hits` |
| 9 | Doble conteo por temblor (video propio) | `events.csv`, ID 3882 | Sobreconteo (+2 o más) | Contar una vez por línea (aplicado) |

---

## Conclusión

El conteo del demo es correcto (9/9, 0 % error), pero el análisis muestra que la
robustez depende de cuatro decisiones de diseño: **posición de la línea**,
**resolución**, **umbral de confianza** y **estabilidad del tracker**. Los
experimentos de sensibilidad cuantifican ese riesgo y quedan como guía para
elegir la configuración en el video final del proyecto.
