# Checklist de información que debes generar tú

El código ya hace todo lo automatizable. Esta lista es **lo que solo ustedes pueden
producir**: grabar, etiquetar, contar a mano, correr en GPU y tomar decisiones.
Marca cada casilla cuando el archivo exista **y** pase su verificación.

Leyenda de entregables: **D** = Datos (20 %) · **E1–E4** = experimentos ·
**T** = tabla comparativa · **AE** = análisis de errores · **P** = presentación/demo.

---

## Fase 1 — Videos ([guía 02](../guias/02_grabar_video.md))

| ✓ | Qué generar | Nombre / formato | Dónde | Cómo verificar | Alimenta |
|---|---|---|---|---|---|
| [ ] | Sesión de entrenamiento 1 | `sesion01_<desc>.mp4`, 3–5 min | `data/raw_videos/` | `python -m vehicle_counter info --video <archivo>` muestra duración y fps | D, E1 |
| [ ] | Sesión 2 (otra hora/día) | `sesion02_<desc>.mp4` | `data/raw_videos/` | Ídem; condiciones distintas a la 1 | D, E1 |
| [ ] | Sesión de prueba **≥ 5 min continuos** | `sesion03_<desc>.mp4` | `data/raw_videos/` | `info` muestra ≥ 300 s | E4, T |
| [ ] | Sesión de noche *(recomendado)* | `sesion04_noche.mp4` | `data/raw_videos/` | Se ven faros y vehículos | AE |
| [ ] | Video solo para demo (nunca usado) | `demo_nuevo.mp4`, 1–2 min | `data/raw_videos/` | No aparece en ningún `frames.csv` | P |
| [ ] | Registro de sesiones | tabla de abajo | este archivo | Todas las filas llenas | D, P |
| [x] | Línea virtual ajustada | `configs/mi_calle.yaml` | `configs/` | `preview` muestra la línea cruzando el carril | E4, P |

**Registro de sesiones**

| Sesión | Archivo | Fecha | Hora | Luz / clima | Duración | Clases vistas | Uso (train/val/test/demo) |
|---|---|---|---|---|---|---|---|
| sesion01 | | | | | | | |
| sesion02 | | | | | | | |
| sesion03 | | | | | | | |
| sesion04 | | | | | | | |
| demo | | | | | | | demo |

## Fase 2 — Dataset etiquetado ([guía 03](../guias/03_etiquetado.md))

| ✓ | Qué generar | Nombre / formato | Dónde | Cómo verificar | Alimenta |
|---|---|---|---|---|---|
| [ ] | Cuadros extraídos (~50 por sesión, ~150 total) | `sesionNN_00000.jpg` + `frames.csv` | `data/frames/sesionNN/` | Conteo de archivos | D |
| [ ] | Etiquetas YOLO (auto=0, moto=1, microbús=2) | `.txt` por imagen, mismo nombre | `data/frames/sesionNN/labels/` | `python -m vehicle_counter audit --labels <dir> --nc 3` → `ok: true` | D, E1 |
| [ ] | Proyecto de etiquetado exportado | enlace Roboflow/CVAT o ZIP | Drive | Se abre desde otra cuenta | D, entregable 1 |
| [x] | Dataset dividido por sesión | `data.yaml`, `images/`, `labels/` | `data/dataset/` | `split` termina con "Fuga de datos: NINGUNA" | D, E1–E3 |
| [x] | Reporte de fuga | `leakage_report.json` con `"ok": true` | `data/dataset/` | Abrir y revisar `session_overlaps: []` | D |
| [x] | Conteo de instancias por clase y split | tabla de abajo | este archivo | Ninguna clase con 0 en train | D, AE |

> ⚠️ Si una imagen no tiene `.txt`, `split` crea uno **vacío** (la imagen queda como
> "sin vehículos"). Revisa que no falten etiquetas antes de dividir.

Dataset actual (el que usa `Proyecto6.ipynb`): export de Roboflow "Vehículos de tráfico v1"
(aumento 2× solo en train). Los cuadros de **Demo se excluyen** (`EXCLUIR_PREFIJOS = ["Demo"]`),
así `Demo.mp4` queda como video nunca visto para la demo en vivo.

| Split | Sesión(es) | Imágenes | auto | moto | microbús |
|---|---|---|---|---|---|
| train | Sesion_02, Sesion_03, Sesion_04, Sesion_noche | 300 (150 × 2) | 1206 | 26 | 222 |
| val | Sesion_01 | 30 | 455 | 5 | 2 |
| test | Sesion_05 | 30 | 265 | 2 | **0** |

> Limitaciones a reportar: test no tiene microbuses (su mAP en test no se puede calcular) y
> hay pocas motos (~13 cajas originales en train). Demo y Sesion_05 son la misma esquina:
> la demo corre en una escena que el modelo solo vio en test, nunca en train.
> Alternativa (no usada): `python -m vehicle_counter reassign --data <export>/data.yaml --out <carpeta> --move Demo=test`.

## Fase 3 — Conteo manual de 5 min ([guía 04](../guias/04_conteo_y_evaluacion.md))

| ✓ | Qué generar | Nombre / formato | Dónde | Cómo verificar | Alimenta |
|---|---|---|---|---|---|
| [x] | Conteo manual integrante A | `manual_count_A.csv` (`class,count`) | `outputs/mi_calle_n/` | Hecho sin ver el conteo automático | E4 |
| [x] | Conteo manual integrante B | `manual_count_B.csv` | `outputs/mi_calle_n/` | Ídem | E4 |
| [ ] | Conteo conciliado + casos dudosos | `manual_count.csv` + notas | `outputs/mi_calle_n/` | Diferencias A vs. B explicadas | E4, AE |

## Fase 4 — Corridas en Colab ([guía 05](../guias/05_entrenamiento_colab.md))

Hecho con `notebooks/proyecto6_conteo_vehiculos.ipynb` (GPU T4); resultados en `docs/entregables/experimentos.md` §0. Los artefactos (`runs/`, `outputs/`, video de respaldo) están en `Drive/conteo_vehiculos/resultados/`.


| ✓ | Qué generar | Dónde | Cómo verificar | Alimenta |
|---|---|---|---|---|
| [x] | `best.pt` nano ajustado | `runs/detect/ajustado_n/weights/` | `count` corre con esos pesos | E1, E2 |
| [x] | `best.pt` small ajustado | `runs/detect/ajustado_s/weights/` | Ídem | E1, E3 |
| [x] | Curvas y matriz de confusión | `results.png`, `confusion_matrix.png` → `docs/figures/` | Pérdidas bajan; sin sobreajuste fuerte | E1, AE |
| [x] | Tiempos de entrenamiento | `training_meta.json` | Tiene `wall_time_s` | T |
| [x] | mAP val y test (n y s) | `outputs/reports/val/`, `outputs/reports/test/` | `comparison.md` con números | T, E3 |
| [x] | FPS en GPU y en CPU | anotado en la tabla | Mismo video y resolución | E3, T |
| [x] | Conteo 5 min con original y ajustado | `outputs/mi_calle_*/evaluation/` | `evaluation.md` por modelo | E2, E4, T |
| [x] | Notebook ejecutado con salidas | `notebooks/...ipynb` guardado desde Colab | Corre completo de arriba a abajo | entregable 1 |

## Fase 5 — Evidencia de fallas ([guía 06](../guias/06_analisis_de_errores.md))

| ✓ | Falla (reto de la ficha) | Captura | Tiempo (mm:ss) | Causa en una frase |
|---|---|---|---|---|
| [ ] | Vehículo tapado | `docs/figures/falla_1.jpg` | | |
| [ ] | Sombras | `docs/figures/falla_2.jpg` | | |
| [ ] | Noche | `docs/figures/falla_3.jpg` | | |
| [ ] | Mismo vehículo contado dos veces | `docs/figures/falla_4.jpg` | | |
| [ ] | Confusión de clase (moto/auto o microbús/auto) | `docs/figures/falla_5.jpg` | | |

## Fase 6 — Presentación y entrega

| ✓ | Qué generar | Cómo verificar |
|---|---|---|
| [ ] | Nombres de la pareja en `presentacion.md` y notebook | Aparecen en la portada |
| [ ] | Enlaces a datos (Drive / Roboflow) en notebook y README | Abren desde una sesión sin cuenta |
| [x] | Video de respaldo de la demo | `outputs/demo_nuevo/vehicles_*.mp4` existe |
| [ ] | Diapositivas | Problema, datos, resultados, demo ([guía 07](../guias/07_demo_en_vivo.md)) |
| [ ] | Ensayo cronometrado con roles intercambiados | Ambos explican todo |

## Fase 7 — Privacidad (antes de publicar cualquier cosa)

| ✓ | Revisión |
|---|---|
| [ ] | Ningún video, recorte o figura publicada muestra **placas legibles** |
| [ ] | Ninguna **cara** reconocible de otras personas |
| [ ] | `data/`, `outputs/`, `runs/`, `models/` y `privado/` no están en git (`git status` limpio de ellos) |
