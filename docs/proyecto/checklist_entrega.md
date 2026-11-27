# Checklist de entrega — Proyecto 6: Conteo de vehículos

Mapeo de cada requisito de la ficha del curso a su implementación y evidencia.

> ⚠️ = el flujo existe pero falta correrlo con **datos propios**. Plan en
> [`estado_y_roadmap.md`](estado_y_roadmap.md).

## Entregables obligatorios

| # | Entregable | Dónde está | Estado |
|---|---|---|---|
| 1 | Notebook de Colab que corre completo | `notebooks/conteo_vehiculos_colab.ipynb` | ✅ clona el repo; demo, video propio desde Drive, evaluación, ajuste fino, velocidad n/s |
| 2 | Tabla comparativa (un renglón por modelo, mAP/precisión val y test, tiempo de entrenamiento) | `docs/entregables/experimentos.md` §4–6 · `docs/entregables/presentacion.md` diap. 7 · `outputs/reports/comparison.md` | ✅ |
| 3 | Análisis de errores con ≥5 fallas explicadas | `docs/entregables/analisis_errores.md` (8 fallas + tablas de sensibilidad) | ✅ |
| 4 | Presentación breve (problema, datos, resultados, demo) | `docs/entregables/presentacion.md` (11 diapositivas) | ✅ |

## Experimentos obligatorios

| # | Experimento | Evidencia | Estado |
|---|---|---|---|
| 1 | Ajuste fino con ~150 cuadros (auto, moto, microbús) | `runs/detect/synthetic_n`, `runs/detect/synthetic_s`, `docs/entregables/experimentos.md` §4 | ⚠️ solo sintético — falta con datos propios |
| 2 | Modelo original vs. ajustado | `docs/entregables/experimentos.md` §5 · `scripts/experimentos/run_finetune_comparison.py` | ⚠️ solo sintético |
| 3 | Nano vs. small: precisión y velocidad | `docs/entregables/experimentos.md` §6 · `outputs/reports/` | ⚠️ COCO128 + clip público |
| 4 | Conteo automático vs. manual de 5 min (% error) | `docs/entregables/experimentos.md` §3 y §3.1 · `outputs/demo/evaluation/` | ⚠️ demo 21.5 s (0 %); falta 5 min con video propio |

## Requisitos transversales

| Requisito | Cómo se cumple |
|---|---|
| Demo con cajas, línea virtual y contador por tipo | `outputs/demo/vehicles_yolo26n.mp4` |
| Video propio / datos propios | El demo usa un clip público; el flujo para el video propio está en `README.md` §4 y `docs/guias/03_etiquetado.md` |
| Sin fuga de datos (split por sesión/video) | `src/vehicle_counter/dataset.py`, `leakage_report.json` (`ok: true`) |
| Curvas de entrenamiento | `runs/detect/*/results.png` · `docs/figures/training_*.png` |
| Citar datasets y modelos | `docs/proyecto/fuentes.md` |
| Privacidad (sin placas/caras legibles) | `output.privacy_blur` pixela placas (y personas, opcional) en video y recortes; recortes no versionados; `docs/proyecto/fuentes.md` §6 |
| Pesos genéricos permitidos (COCO), no un modelo ya entrenado para la tarea | `docs/proyecto/fuentes.md` §1 |

## Rúbrica (pesos)

| Criterio | Peso | Cómo se cubre |
|---|---:|---|
| Experimentos comparativos | 30 % | 4 experimentos con tablas y condiciones comparables |
| Datos propios suficientes, sin fuga | 20 % | Guía de etiquetado + split por sesión + auditoría de hashes |
| Análisis de errores (5 fallas con causa) | 20 % | 8 fallas, cada una con evidencia, efecto y mitigación |
| Demo funcional en vivo | 15 % | CLI `count` + video anotado; funciona con videos nuevos |
| Presentación clara | 15 % | 11 diapositivas con problema, pipeline, resultados y limitaciones |

## Verificación rápida

```bash
python -m pytest -q                       # 49 pruebas
python -m vehicle_counter info            # configuración y datos
python scripts/experimentos/run_error_analysis.py      # tablas de sensibilidad
python scripts/experimentos/run_finetune_comparison.py # original vs. ajustado
```
