# Documentación — índice

## Si es tu primera vez aquí

1. [`../README.md`](../README.md): qué es el proyecto y cómo correrlo.
2. [`proyecto/arquitectura.md`](proyecto/arquitectura.md): cómo está organizado el código.
3. [`proyecto/checklist_datos_propios.md`](proyecto/checklist_datos_propios.md):
   **lo que falta generar a mano** (videos, etiquetas, conteo manual…).

## Guías paso a paso (en orden)

| # | Guía | Resultado |
|---|---|---|
| 01 | [Instalación y verificación](guias/01_instalacion.md) | Entorno listo, pruebas en verde |
| 02 | [Grabar el video propio](guias/02_grabar_video.md) | Sesiones en `data/raw_videos/` + línea configurada |
| 03 | [Extraer, etiquetar y dividir](guias/03_etiquetado.md) | `data/dataset/` sin fuga |
| 04 | [Contar y medir el error](guias/04_conteo_y_evaluacion.md) | Experimento 4 (% de error vs. manual) |
| 05 | [Ajuste fino y comparación](guias/05_entrenamiento_colab.md) | Experimentos 1–3 + tabla comparativa |
| 06 | [Análisis de errores](guias/06_analisis_de_errores.md) | ≥5 fallas explicadas |
| 07 | [Demo en vivo y presentación](guias/07_demo_en_vivo.md) | Demo con video nuevo + guion |

## Entregables (lo que se califica)

| Entregable de la ficha | Documento |
|---|---|
| 1. Notebook de Colab | [`../notebooks/conteo_vehiculos_colab.ipynb`](../notebooks/conteo_vehiculos_colab.ipynb) |
| 2. Tabla comparativa | [`entregables/experimentos.md`](entregables/experimentos.md) |
| 3. Análisis de errores | [`entregables/analisis_errores.md`](entregables/analisis_errores.md) |
| 4. Presentación | [`entregables/presentacion.md`](entregables/presentacion.md) |

## Control del proyecto

- [`proyecto/estado_y_roadmap.md`](proyecto/estado_y_roadmap.md): qué está hecho y el plan por fases.
- [`proyecto/checklist_entrega.md`](proyecto/checklist_entrega.md): requisito de la ficha → evidencia.
- [`proyecto/checklist_datos_propios.md`](proyecto/checklist_datos_propios.md): información que debes producir tú.
- [`proyecto/fuentes.md`](proyecto/fuentes.md): datasets y modelos citados.
- `enunciado/proyectos_vision.pdf`: ficha original del curso (solo en copia local; no se publica).
- `figures/`: imágenes usadas por los documentos.
