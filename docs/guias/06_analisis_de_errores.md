# Guía 06 — Encontrar y explicar fallas (entregable 3)

La rúbrica premia **explicar por qué** falla y por qué gana un modelo, no solo
reportar números. Se piden al menos **5 fallas explicadas**.

## Dónde buscar fallas

Después de la [guía 04](04_conteo_y_evaluacion.md), en la carpeta de salida:

1. **Diferencia por clase** en `evaluation/evaluation.md`: ¿qué clase tiene más error?
   ¿Sobra o falta?
2. **`events.csv` + `crossings/*.jpg`:** revisa cada recorte. ¿Está bien la clase? ¿Es
   el mismo vehículo que otro evento cercano en el tiempo (doble conteo)?
3. **`suppressed.csv`:** cruces que el anti‑doble‑conteo descartó. ¿Alguno era real?
4. **Video anotado:** busca IDs que cambian de número sobre el mismo vehículo, cajas
   que desaparecen detrás de otro vehículo, sombras detectadas como vehículo.
5. **Matriz de confusión** del modelo ajustado (`runs/detect/<nombre>/confusion_matrix.png`):
   ¿se confunde moto con auto? ¿microbús con auto?
6. **Sensibilidad:** `python scripts/experimentos/run_error_analysis.py` repite el conteo
   cambiando una variable a la vez (línea, stride, confianza, resolución). Ajusta el
   video y la configuración al inicio del script para usar el tuyo.

## Retos que pide la ficha (cúbrelos)

| Reto | Qué buscar |
|---|---|
| Vehículos tapados | Un vehículo detrás de otro no se detecta o cambia de ID |
| Sombras | Sombra larga detectada como vehículo o caja demasiado grande |
| Noche | Faros deslumbran, baja la confianza, se pierden motos |
| Mismo vehículo contado dos veces | Dos eventos con < 1.5 s de diferencia y misma zona |
| Confusión de clase | Microbús contado como auto, moto como auto |

## Plantilla por falla

```markdown
## Falla N — <nombre corto>

**Qué pasa:** descripción en una o dos frases.
**Evidencia:** `docs/figures/falla_N.jpg`, t = mm:ss, evento/ID.
**Causa:** por qué ocurre (modelo, tracker, geometría, datos).
**Efecto en el conteo:** +1 auto, −1 moto, etc.
**Mitigación:** qué se hizo o qué se haría (parámetro, más datos, otra línea).
```

Las 8 fallas ya documentadas con el clip público en
[`analisis_errores.md`](../entregables/analisis_errores.md) sirven de ejemplo y pueden
quedar como anexo.

## Explicar por qué gana un modelo

Relaciona los números con causas: "el ajustado gana en motos porque vio N motos de
nuestra calle con este ángulo; el original las confunde con bicicletas/autos a esta
distancia", "small mejora mAP pero en CPU baja de X a Y FPS, y en el conteo no cambia
el resultado, así que nano es suficiente".
