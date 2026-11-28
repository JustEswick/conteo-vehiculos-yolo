# Guía de estudio del equipo: Proyecto 6, conteo de vehículos

**Autores:** César Augusto Sánchez Monroy e Isaac Sánchez Camacho

Esta guía sirve para preparar la presentación y defender el proyecto ante el profesor. Explica:

- qué problema resolvimos;
- cómo lo resolvimos y por qué tomamos cada decisión;
- qué resultados obtuvimos y cómo interpretarlos con honestidad;
- qué preguntas es probable que nos hagan.

Todas las cifras vienen de la corrida completa del notebook
[`notebooks/proyecto6_conteo_vehiculos.ipynb`](../notebooks/proyecto6_conteo_vehiculos.ipynb) en Colab, con una
GPU Tesla T4. El detalle está en [`experimentos.md`](entregables/experimentos.md) y
[`analisis_errores.md`](entregables/analisis_errores.md). La presentación está en
[`presentacion_proyecto6.pdf`](entregables/presentacion_proyecto6.pdf).

---

## 1. La problemática

### Qué se pide

Contar automáticamente los **autos, motos y microbuses** que cruzan una línea imaginaria en un video grabado
por nosotros con cámara fija, y comparar ese conteo con uno hecho a mano.

### Por qué no es trivial

| Reto | Por qué complica el conteo |
|---|---|
| El mismo vehículo aparece en decenas de cuadros | Si contamos detecciones, un auto se cuenta 30 veces |
| Oclusión: un vehículo tapa a otro | El detector lo pierde y el seguidor puede cambiarle el ID |
| La caja de detección "tiembla" | Un auto sobre la línea parece cruzarla de ida y de vuelta |
| Clases parecidas (microbús, camioneta, auto grande) | El conteo por clase se equivoca aunque el total esté bien |
| Escenas distintas: ángulo, resolución, luz, noche | Un modelo entrenado en unas escenas falla en otras |
| Pocos datos etiquetados (~150 cuadros) | Riesgo de sobreajuste: el modelo memoriza en lugar de generalizar |
| Privacidad | No se pueden publicar placas ni caras legibles |

### Por qué es un problema de **detección** y no de clasificación

La clasificación responde "¿qué hay en la imagen?" con una sola etiqueta. Nosotros necesitamos saber **cuántos**
objetos hay, **dónde está cada uno** y **cómo se mueve**. Eso exige una caja por objeto (detección) y una
identidad que persista entre cuadros (seguimiento).

---

## 2. La solución en una frase

> **YOLO26 detecta** cada vehículo en cada cuadro, **ByteTrack le asigna un ID** que se mantiene en el tiempo,
> y una **regla geométrica cuenta** cada ID una sola vez cuando el punto inferior central de su caja cruza la
> línea virtual.

```
Video ─► YOLO26 (cajas + clase) ─► ByteTrack (IDs) ─► ¿cruzó la línea? ─► conteo por clase y sentido
```

### 2.1 Detección: YOLO26

- Es un detector **de una sola etapa**. En una sola pasada de la red predice, para toda la imagen, las cajas,
  la clase y la confianza de cada objeto. Por eso es rápido y sirve para video.
- Usamos dos tamaños:
  - **nano (`yolo26n`, ~2.4 M de parámetros)**: rápido;
  - **small (`yolo26s`, ~9.5 M de parámetros)**: más preciso.
- Partimos de **pesos preentrenados en COCO**, 80 clases genéricas, de las que nos interesan `car`,
  `motorcycle`, `bus` y `truck`. Esto es **transferencia de aprendizaje**. La regla del curso lo permite,
  porque son pesos genéricos y no un modelo ya entrenado para contar vehículos.
- **Parámetros clave:**
  - `conf = 0.25`: confianza mínima para aceptar una detección;
  - `iou = 0.50`: umbral de NMS, que elimina cajas duplicadas del mismo objeto;
  - `imgsz = 960`: tamaño con el que la red ve la imagen.

### 2.2 Seguimiento: ByteTrack

- Une las detecciones de cuadros consecutivos en **trayectorias**. Predice dónde estará cada caja con un
  filtro de Kalman y asocia por solapamiento (IoU).
- Su idea clave es que **también usa las detecciones de baja confianza** para no perder vehículos
  parcialmente tapados, lo que reduce los cambios de ID.
- Sin seguimiento no hay conteo: el tracker convierte "30 detecciones" en "1 vehículo".

### 2.3 Regla de conteo: la geometría

- La línea se define por dos puntos en coordenadas normalizadas (0 a 1). En nuestro video está en `y = 0.60`.
- **Punto de referencia: el centro inferior de la caja**, que es donde la llanta toca el piso. Es más estable
  que el centro de la caja, porque no depende de la altura del vehículo.
- Un vehículo **cruza** cuando ese punto cambia de lado de la línea. Usamos el signo de un producto cruz.
- **Protecciones contra errores:**
  - **`min_hits = 3`**: el ID debe aparecer al menos 3 veces antes de poder contarse, lo que filtra
    detecciones fugaces;
  - **histéresis de 4 px**: hay que alejarse de la línea un poco para cambiar de lado, lo que evita contar
    el temblor de la caja;
  - **`count_once_per_line`**: cada ID cuenta **una sola vez** por línea, aunque "regrese";
  - **deduplicación**: si aparece un ID nuevo cerca (90 px) y poco después (1.5 s) de un cruce, se considera
    el mismo vehículo con otro ID y se suprime.
- El conteo se separa por **sentido**: `hacia_la_camara` y `alejandose`.

### 2.4 Privacidad

El pipeline **pixela la franja inferior de cada vehículo**, donde está la placa, en el video anotado y en
los recortes. Los cuadros del video `Demo` se excluyeron del dataset, de modo que la demo corre sobre un video
que el modelo nunca vio.

---

## 3. Los datos

| Split | Sesiones (videos) | Imágenes | auto | moto | microbús |
|---|---|---:|---:|---:|---:|
| train | Sesion_02, Sesion_03, Sesion_04, Sesion_noche | 300 (150 únicas × 2) | 1206 | 26 | 222 |
| val | Sesion_01 | 30 | 455 | 5 | 2 |
| test | Sesion_05 | 30 | 265 | 2 | 0 |

- **Etiquetado:** en Roboflow, formato YOLO (una línea por caja: `clase x_centro y_centro ancho alto`,
  normalizados de 0 a 1).
- **Aumento de datos:** Roboflow duplicó **solo** las imágenes de train, con brillo ±10 % y un desenfoque leve.
  Val y test no tienen copias, porque evaluar con imágenes duplicadas inflaría las métricas.
- **División por sesión, no por cuadro:** dos cuadros del mismo video son casi idénticos. Si uno queda en
  train y otro en test, el modelo "ya vio" el examen: eso es **fuga de datos**. Por eso cada video completo
  va a un solo split. Además, un hash perceptual busca imágenes casi iguales entre splits. Resultado:
  **0 sesiones repetidas**.
- **Limitación honesta:** moto y microbús tienen 5 instancias o menos en val y test. Su mAP no es confiable y
  el de microbús en test no se puede calcular. Por eso reportamos aparte el mAP de **auto**.

---

## 4. Los cuatro experimentos y cómo leerlos

### Métricas que hay que saber explicar

- **Precisión:** de lo que el modelo detectó, qué fracción era real. Si es baja, hay falsos positivos.
- **Recall:** de lo que había, qué fracción detectó. Si es bajo, se le escapan vehículos.
- **IoU:** solapamiento entre la caja predicha y la real (intersección / unión).
- **mAP@50:** precisión promedio con una tolerancia "generosa" (IoU ≥ 0.5), promediada entre clases.
- **mAP@50‑95:** promedio de la misma métrica con umbrales de IoU de 0.50 a 0.95. Exige cajas más exactas,
  así que siempre es menor que mAP@50.
- **Error de conteo:** `|automático − manual| / manual × 100`.

### Experimento 1: ajuste fino (*fine‑tuning*)

- **Pregunta:** ¿mejora el detector si lo reentrenamos con nuestras imágenes?
- **Diseño justo:** nano y small entrenados con lo mismo: 50 épocas máximo, `imgsz 640`, `batch 16`,
  semilla 0, `patience 20` y los mismos datos.
- **Resultado:**
  - nano tardó **213 s** y small **393 s** en la T4;
  - nano se detuvo por *early stopping* en la época 26, y su mejor época fue la 6;
  - la pérdida de validación fue mínima en la **época 1** y luego subió, una señal clara de **sobreajuste**
    con pocos datos.

### Experimento 2: original contra ajustado

- **Truco metodológico:** el modelo original conoce 80 clases de COCO con otros números (2 = car). Para
  medirlo sobre **las mismas imágenes y cajas**, copiamos el dataset con las etiquetas traducidas a COCO
  (`remap-coco`: auto→car, moto→motorcycle, microbús→bus).
- **Resultado** (mAP@50‑95 de la clase **auto**):

| Modelo | val | test |
|---|---:|---:|
| nano original | 0.371 | 0.764 |
| small original | **0.539** | **0.792** |
| nano ajustado | 0.385 | 0.663 |
| small ajustado | 0.475 | 0.748 |

- **Lectura:** **el ajuste fino no superó al original en autos.** Con 150 cuadros de 4 escenas, el modelo
  se especializa en esas escenas y "olvida" parte de lo que COCO sabía de autos pequeños y lejanos.
- **Lo que sí aporta el ajuste:** nombra las clases del proyecto (*microbús*), algo que el original no puede.
- **Trampa que hay que saber explicar:** nano ajustado tiene mAP@50 = 0.947 en test, que parece excelente.
  En realidad lo inflan las **2 motos** de test: acertar ambas da AP = 1.0 y sube el promedio de clases.
  En `auto`, nano ajustado baja de 0.764 a 0.663.

### Experimento 3: nano contra small

| Modelo | FPS GPU (T4) | FPS CPU (Colab) |
|---|---:|---:|
| nano original | 70.9 | 7.3 |
| small original | 55.8 | 2.4 |
| nano ajustado | 74.7 | 5.5 |
| small ajustado | 60.5 | 2.6 |

- **Lectura:**
  - small tiene **mejor mAP** casi siempre;
  - nano es **~1.3× más rápido en GPU** y **~3× en CPU**;
  - en GPU los dos sobran para tiempo real (> 30 FPS);
  - en una laptop sin GPU, nano es el único práctico.
- Es el **compromiso clásico entre precisión y velocidad**.

### Experimento 4: conteo automático contra manual (5 minutos)

- **Video:** `Sesion_01.mp4` (300 s, 9090 cuadros, cámara fija elevada). Es el único video de 5 minutos
  continuos, porque Sesion_05 dura 59 s.
- **Limitación declarada:** Sesion_01 es la sesión de **val**. No se entrenó con ella, pero sí se usó para
  elegir la mejor época.
- **Conteo manual:** lo hicimos **los dos por separado**: A contó 85 autos y B contó 84. Conciliado:
  **93 vehículos** (84 autos, 5 motos, 2 microbuses, 2 camiones).

| Modelo | Total | Error total |
|---|---:|---:|
| nano original | 58 | 37.6 % |
| small original | 61 | **34.4 %** |
| nano ajustado | 56 | 39.8 % |
| small ajustado | 57 | 38.7 % |

- **Lectura clave:** **los cuatro modelos fallan casi igual** (56–61). Si el problema fuera el detector, los
  modelos diferirían mucho más. La prueba de **sensibilidad** lo confirma:
  - mover la línea de `y = 0.60` a `0.55` sube el conteo del primer minuto de 14 a 17 (**+21 %**);
  - stride, confianza, ancho de proceso e `imgsz` no lo cambian.
- La causa principal es la **geometría de la línea**. Hipótesis: parte de los vehículos no cruza esa línea
  dentro del cuadro (dan vuelta, se incorporan o salen por un lado), mientras que el conteo manual registró
  todo lo que pasó por la avenida.

---

## 5. Análisis de errores (5 fallas)

| # | Falla | Evidencia | Efecto | Mitigación |
|---:|---|---|---|---|
| 1 | Geometría de la línea | Sensibilidad: 14 → 17 al mover la línea | −32 a −37 vehículos | Calibrar la línea con el conteo manual; una línea por sentido o un polígono |
| 2 | Clases minoritarias | 0 de 2 microbuses en los 4 modelos; nano ajustado: 0 de 5 motos | Error por clase alto | Etiquetar más motos y microbuses; agregar la clase camión |
| 3 | Doble conteo frenado | 4 cruces suprimidos; ID 6558 de ida y vuelta en 04:50 | Habrían sido +4 | Ya aplicado: una vez por línea y deduplicación |
| 4 | Cruces de baja confianza | Confianza 0.30 y 0.36 (04:50, 03:51) | Posible falso positivo o clase errónea | Exigir más detecciones o una confianza mínima al cruzar |
| 5 | Cambio de dominio | 3 resoluciones y vistas distintas entre sesiones | El ajuste no generaliza | Más sesiones por tipo de vista, misma resolución, congelar el backbone |

**Riesgos no medidos:** noche (Sesion_noche solo está en train y no tiene conteo manual) y sombras u oclusión
fuerte aisladas con su minuto y segundo.

---

## 6. Conclusiones para decir en voz alta

1. **El pipeline funciona de punta a punta:** detecta, sigue y cuenta en tiempo real (56–75 FPS en GPU) con
   datos propios y sin fuga.
2. **Más datos antes que más épocas:** 150 cuadros no bastan para superar a COCO en autos. El ajuste fino sí
   nos da nuestras clases, pero hacen falta más motos y microbuses.
3. **La línea pesa más que el modelo:** el error de 34–40 % se explica sobre todo por la geometría. Calibrar
   la línea es la mejora más barata y de mayor impacto.

Un resultado "negativo" bien explicado **también es un resultado**. Lo que se evalúa es que el experimento
esté bien diseñado y que entendamos por qué salió así.

---

## 7. Guion sugerido (10 diapositivas, ~12 minutos)

Alternen las diapositivas; los dos deben poder explicar **todas**.

| # | Diapositiva | Quién | Idea que no puede faltar |
|---:|---|---|---|
| 1 | Portada | A | Qué contamos y con qué |
| 2 | Cómo contamos | A | Detectar no basta: hace falta seguir y una regla geométrica |
| 3 | Datos | B | División por sesión para evitar fuga; clases minoritarias escasas |
| 4 | Experimento 1 | B | Mismas condiciones para n y s; sobreajuste temprano |
| 5 | Experimentos 2 y 3 | A | Original gana en autos; el promedio de clases engaña; precisión contra velocidad |
| 6 | Experimento 4 | A | Los 4 modelos fallan igual, así que la causa es la línea (+21 %) |
| 7 | Análisis de errores | B | Cada falla con evidencia, efecto y mitigación |
| 8 | Demo | B | Video nunca visto, placas pixeladas, video de respaldo |
| 9 | Conclusiones | A y B | Tres mensajes y los siguientes pasos |
| 10 | Referencias | — | — |

**Plan B de la demo:** si falla Colab o la conexión, mostrar el video de respaldo
(`Drive/conteo_vehiculos/resultados/outputs/demo_nuevo/respaldo_Demo_best.mp4`).

---

## 8. Banco de preguntas probables (con respuesta)

**¿Por qué no basta YOLO sin tracker?**
Porque YOLO ve el mismo auto en muchos cuadros. Sin un ID que lo identifique en el tiempo, lo contaríamos
una vez por cuadro.

**¿Cómo evitan contar dos veces el mismo vehículo?**
Con cuatro protecciones: `min_hits` (mínimo 3 detecciones), histéresis de 4 px, contar una sola vez por
línea y por ID, y la deduplicación espacio‑temporal (90 px y 1.5 s). En nuestro video se suprimieron
4 cruces dobles.

**¿Por qué el punto inferior de la caja y no el centro?**
Porque es donde el vehículo toca el piso. Un camión alto y un auto bajo cruzan la línea en el mismo lugar
físico, y su centro estaría a alturas distintas.

**¿Qué significa mAP@50‑95 y por qué es menor que mAP@50?**
Es el promedio de la precisión con 10 umbrales de IoU, de 0.50 a 0.95. Pide cajas cada vez más ajustadas,
así que baja.

**¿Cómo saben que no hay fuga de datos?**
Dividimos por sesión completa, sin repartir los cuadros de un mismo video entre splits. Además, comparamos
imágenes con hash perceptual: 0 sesiones repetidas.

**¿Por qué ajustar si COCO ya tiene la clase `car`?**
Para tener las clases del proyecto (microbús) y adaptarnos a nuestras escenas. El experimento mostró que,
con 150 cuadros, no mejora en autos. Ese es justo el hallazgo.

**Si el ajustado es peor en autos, ¿por qué lo usan en la demo?**
Porque cuenta con las clases del proyecto y su error de conteo es casi igual (39.8 % contra 37.6 % de nano
original). Para un uso real elegiríamos **small original** (menor error, 34.4 %) o ajustaríamos con más datos.

**¿Cómo midieron el modelo original si tiene otras clases?**
Copiamos el dataset con las etiquetas traducidas a los números de COCO (auto→2, moto→3, microbús→5) y lo
evaluamos sobre las mismas imágenes, limitado a esas clases.

**¿Por qué el error de conteo es tan alto (35 %)?**
Porque los cuatro modelos fallan casi igual, y la única variable que mueve el conteo es la posición de la
línea (+21 % al subirla 0.05). Es un problema de geometría y de criterio de conteo, no del detector.

**¿Qué pasa de noche?**
No lo medimos en el conteo: Sesion_noche solo está en train. Es un riesgo declarado. Los faros y el
desenfoque bajan la confianza del detector.

**¿Por qué Sesion_01 para el conteo si es de validación?**
Porque es el único video de 5 minutos continuos con cámara fija (Sesion_05 dura 59 s). Lo declaramos como
limitación: no se entrenó con ella, pero se usó para elegir la mejor época.

**¿Por qué los conteos manuales A y B difieren en 1 auto?**
Por un caso dudoso, por ejemplo un vehículo que apenas toca la línea o que sale por el borde. Por eso se
cuenta por separado y se concilia.

**¿Qué harían con más tiempo?**
Calibrar la línea por sentido de circulación, etiquetar más motos y microbuses, medir de noche con conteo
manual, grabar todo a la misma resolución y probar a congelar el backbone durante el ajuste.

**¿Cómo protegieron la privacidad?**
Pixelando la franja de las placas en el video y en los recortes. No publicamos el dataset crudo, y el
proyecto de Roboflow es privado.

**¿Qué es la transferencia de aprendizaje y dónde la usaron?**
Es reutilizar lo que una red aprendió en un problema grande (COCO) para uno pequeño (nuestra calle). Partimos
de los pesos de COCO en lugar de entrenar desde cero.

**¿Qué es el *early stopping*?**
Es detener el entrenamiento si la métrica de validación no mejora en `patience` épocas (20). Nano se detuvo
en la 26, con su mejor época en la 6.

---

## 9. Glosario rápido

| Término | Definición corta |
|---|---|
| Detección | Encontrar objetos con su caja y su clase |
| Seguimiento (*tracking*) | Mantener la identidad de un objeto entre cuadros |
| ID switch | El tracker le cambia el ID a un mismo vehículo |
| NMS | Elimina cajas duplicadas del mismo objeto |
| Confianza | Qué tan seguro está el modelo de una detección |
| Ajuste fino | Reentrenar un modelo preentrenado con datos propios |
| Sobreajuste | Memorizar train y fallar en datos nuevos |
| Fuga de datos | Información de test que se cuela en el entrenamiento |
| Aumento de datos | Variar imágenes (brillo, desenfoque) para tener más ejemplos |
| Cambio de dominio | Diferencia entre las condiciones de entrenamiento y las de uso |
| Histéresis | Margen para no cambiar de estado por ruido |

---

## 10. Dónde está cada cosa

| Qué | Dónde |
|---|---|
| Notebook ejecutado (entregable) | `notebooks/proyecto6_conteo_vehiculos.ipynb` |
| Presentación | `docs/entregables/presentacion_proyecto6.pptx` / `.pdf` |
| Resultados de los experimentos | `docs/entregables/experimentos.md` §0 |
| Análisis de errores | `docs/entregables/analisis_errores.md` §A |
| Código del contador | `src/vehicle_counter/core/counter.py` (regla de cruce) y `detection/` (YOLO + ByteTrack) |
| Artefactos (pesos, videos anotados, reportes) | `Drive/conteo_vehiculos/resultados/` |
| Repositorio | https://github.com/JustEswick/conteo-vehiculos-yolo |

**Pendientes antes de entregar:**

- capturas `falla_N.jpg` con su minuto y segundo (celda 10.3);
- `NOTAS_CASOS_DUDOSOS` (por qué A y B difieren en 1 auto);
- enlace público a los datos.
