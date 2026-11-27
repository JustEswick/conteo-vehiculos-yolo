# Estado del proyecto y plan para terminar

Proyecto 6 — Conteo de vehículos (autos, motos y microbuses que cruzan una línea).
Corte: 25/11/2026. Referencia: `docs/enunciado/proyectos_vision.pdf` (diap. 9–12).

---

## 1. Qué hay hecho (avance heredado)

### Código — sólido, probado

| Pieza | Dónde | Estado |
|---|---|---|
| Detección YOLO26 + mapeo COCO → auto/moto/microbús/camión | `src/vehicle_counter/detector.py` | ✅ |
| Seguimiento ByteTrack (+ tracker IoU de respaldo) | `tracker.py`, `pipeline.py` | ✅ |
| Cruce de línea, histéresis, anti‑doble‑conteo | `counter.py`, `geometry.py` | ✅ |
| Video anotado (cajas, IDs, línea, contador por tipo) | `annotate.py` | ✅ |
| Conteo manual vs. automático, % de error | `evaluate.py`, `scripts/datos/make_manual_count.py` | ✅ |
| Extracción de cuadros, split por sesión, auditoría de fuga | `dataset.py` | ✅ |
| Entrenamiento y benchmark (mAP + latencia) | `finetune.py` | ✅ |
| CLI (`count`, `extract`, `split`, `audit`, `train`, `benchmark`, …) | `cli.py` | ✅ |
| Pruebas | `tests/` | ✅ 49 pasan |
| Notebook de Colab | `notebooks/conteo_vehiculos_colab.ipynb` | ✅ clona el repo; probado en Colab con video propio de 5 min |

### Resultados — solo de prueba, no con datos propios

| Experimento de la ficha | Qué se corrió | Por qué no basta |
|---|---|---|
| 1. Ajuste fino ~150 cuadros | 150 imágenes **sintéticas** | La ficha pide datos propios etiquetados |
| 2. Original vs. ajustado | Conteo en video sintético | Datos sintéticos; sin mAP comparable del modelo original |
| 3. Nano vs. small | COCO128 (contaminado: es train de COCO) + clip público | No es validación limpia ni datos propios |
| 4. Conteo vs. manual **5 min** | Clip público de **21.5 s** (9 vehículos, 0 % error) | No son 5 min ni video propio; sin motos ni microbuses |
| Análisis de errores | 8 fallas sobre el clip público y sensibilidad | Hay que repetirlo con fallas reales del video propio |
| Presentación | Guion en Markdown | Falta convertir a diapositivas y ensayar demo en vivo |

### Corregido en esta reestructura

- **Doble conteo por temblor (video propio, ID 3882):** el contador contaba un mismo
  ID una vez por sentido; ahora una sola vez por línea (`count_once_per_line`), y el
  regreso queda en `suppressed.csv` como `reverse_crossing`.
- **mAP del modelo original:** `remap-coco` permite compararlo con el ajustado sobre
  las mismas imágenes; tabla de 4 modelos con val y test en `experimentos.md` §5.1.
- **Privacidad:** pixelado de placas (por defecto) y personas (opcional).
- **Presentación:** sin "Hecho" en experimentos que solo son prueba de humo; dos integrantes.

- **Bug de alias:** `configs/default.yaml` tenía `moto: motocicleta`, así que un
  modelo ajustado (clase `moto`) **descartaba todas las motos**. Por eso el
  experimento 2 daba 0 motos. Se corrigió y se añadió una prueba de regresión;
  al re-correrlo, el ajustado cuenta 16/16 (12 autos + 4 motos) en el video sintético
  (`tests/test_config.py::test_default_yaml_aliases_map_to_target_classes`).
- Raíz ordenada: pesos → `models/`, PDF → `docs/enunciado/`, clips públicos →
  `data/external_videos/` (así `data/raw_videos/` queda solo para **video propio**,
  que es lo que evalúa la rúbrica), volcado temporal `_nb_dump.txt` eliminado.

---

## 2. Brechas contra la rúbrica

| Criterio (peso) | Nivel actual estimado | Qué lo sube a "Excelente" |
|---|---|---|
| Experimentos comparativos (30 %) | Suficiente | Los 4 experimentos con **datos propios** y condiciones iguales |
| Datos (20 %) | **Insuficiente** — no hay datos propios | Video propio + ~150 cuadros bien etiquetados, split por sesión |
| Análisis de errores (20 %) | Suficiente–Excelente | 5 fallas **del video propio** con causa (sombras, noche, oclusión, doble conteo) |
| Demo funcional (15 %) | Suficiente (solo clip visto) | Correr en vivo sobre un video **nuevo** no usado en entrenamiento |
| Presentación (15 %) | Pendiente | Diapositivas + ensayo; ambos integrantes dominan el proyecto |

El cuello de botella es **uno solo: los datos propios**. Todo lo demás ya está
automatizado y solo hay que volver a correrlo con ellos.

---

## 3. Plan para terminar

Cada fase indica su salida verificable. Las fases 1–2 bloquean a todas las demás.

### Fase 1 — Grabar video propio (bloqueante)

- [ ] Grabar desde casa con cámara fija (trípode/apoyo), calle con autos, motos y microbuses.
- [ ] **Al menos 3 sesiones distintas** (días u horas diferentes), p. ej.:
      `sesion01` mañana, `sesion02` tarde con sombras, `sesion03` noche.
      Sesiones distintas = split sin fuga (train / val / test por sesión).
- [ ] Una de ellas de **≥ 5 min continuos** para el experimento 4 → reservarla como **test**.
- [ ] Un video extra corto, **no usado en nada**, para la demo en vivo.
- [ ] Guardar en `data/raw_videos/sesionNN_<descripcion>.mp4`.
- [ ] Ajustar la línea: `python scripts/datos/preview_line.py --video ... --config ...` y
      crear `configs/mi_calle.yaml`.

Salida: videos en `data/raw_videos/` + `configs/mi_calle.yaml`.

### Fase 2 — Dataset etiquetado (~150 cuadros)

- [ ] Extraer cuadros espaciados: `python -m vehicle_counter extract ...`
      (ver `docs/guias/03_etiquetado.md`).
- [ ] Etiquetar en Roboflow / CVAT / Label Studio con 3 clases: `auto`, `moto`, `microbús`.
- [ ] Exportar en formato YOLO y armar el split **por sesión**:
      `python -m vehicle_counter split ...` → `data/dataset/data.yaml`.
- [ ] `python -m vehicle_counter audit ...` → `leakage_report.json` con `ok: true`.
- [ ] Revisar balance de clases (motos y microbuses suelen ser minoría; si faltan,
      elegir más cuadros donde aparezcan).

Salida: `data/dataset/` + reporte de fuga + conteo de instancias por clase.

### Fase 3 — Experimentos 1–3 en Colab (GPU)

- [ ] **Exp 1:** ajustar `yolo26n` y `yolo26s` con la misma semilla, épocas e `imgsz`;
      guardar curvas (`results.png`) y tiempo de entrenamiento.
- [ ] **Exp 2:** original vs. ajustado.
  - [x] Código: `vehicle_counter remap-coco` permite medir el mAP del modelo COCO
        sobre el dataset de 3 clases (probado con el sintético, `experimentos.md` §5.1).
  - [ ] mAP en val y test del original y del ajustado con el dataset propio.
  - [ ] Conteo de ambos modelos sobre el video de test.
- [ ] **Exp 3:** nano vs. small: mAP en val y test del dataset propio + FPS en GPU y CPU.
- [ ] Llenar la **tabla comparativa** (un renglón por modelo: original n, original s,
      ajustado n, ajustado s) con mAP val, mAP test, precisión, tiempo de entrenamiento, FPS.

Salida: `outputs/reports/comparison.md` con datos propios + curvas en `docs/figures/`.

### Fase 4 — Experimento 4: conteo de 5 min

- [ ] Correr `count` sobre el video de 5 min con el mejor modelo (y con el original).
- [ ] Conteo manual independiente (idealmente cada integrante cuenta por separado y
      se concilian diferencias) → `manual_count.csv`.
- [ ] `python -m vehicle_counter evaluate ...` → % de error por clase y total.

Salida: `outputs/mi_video_5min/evaluation/`.

### Fase 5 — Análisis de errores con fallas reales

- [ ] Revisar `events.csv`, `suppressed.csv` y `crossings/*.jpg` del video de 5 min.
- [ ] Elegir **≥ 5 fallas reales** y explicar causa, efecto y mitigación. Cubrir los
      retos de la ficha: vehículo tapado, sombras, noche, mismo vehículo contado dos
      veces, y confusión moto/auto o microbús/auto (matriz de confusión del ajustado).
- [ ] Explicar **por qué gana** un modelo (ajustado vs. original, n vs. s).
- [ ] Mantener las 8 fallas del clip público como anexo.

Salida: `docs/entregables/analisis_errores.md` actualizado.

### Fase 6 — Privacidad, notebook y presentación

- [x] Código de privacidad: `output.privacy_blur` pixela la franja de placas de cada
      vehículo (por defecto) y, con `plates_persons`, también a las personas.
- [ ] Revisar a ojo el video anotado antes de mostrarlo (la franja de placas es una heurística).
- [ ] Notebook: cambiar el video de demo por el enlace al video propio y al dataset
      (Drive/Roboflow), correrlo completo en Colab y guardar con salidas.
- [ ] Convertir `docs/entregables/presentacion.md` en diapositivas: problema, datos, resultados, demo.
- [ ] Ensayar la demo en vivo con el video extra no visto; tener un video pregrabado de
      respaldo.
- [ ] Actualizar `docs/proyecto/checklist_entrega.md` y `docs/proyecto/fuentes.md`.

### Fase 7 — Cierre

- [ ] `python -m pytest -q` en verde.
- [ ] Primer commit del repositorio (hoy no hay ninguno) y respaldo remoto.
- [ ] Revisar que no se versionen videos, pesos ni recortes con placas.

---

## 4. Orden y dependencias

```
Fase 1 (video) ──► Fase 2 (etiquetar) ──► Fase 3 (exp 1–3) ──┐
      │                                                       ├─► Fase 5 (errores) ─► Fase 6 ─► Fase 7
      └──────────────► Fase 4 (5 min, no necesita etiquetas) ─┘
Código ya listo: remapeo COCO, privacidad y conteo una vez por línea.
```

Reparto sugerido para la pareja: una persona etiqueta (Fase 2) mientras la otra hace
el conteo manual de 5 min (Fase 4); luego
ambos revisan resultados y fallas juntos para dominar todo el proyecto.
