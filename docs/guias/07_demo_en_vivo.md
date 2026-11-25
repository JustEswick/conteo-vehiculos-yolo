# Guía 07 — Demo en vivo y presentación (entregable 4)

La rúbrica: **Excelente** = "funciona en vivo con ejemplos nuevos". Un video ya visto
en clase o usado en entrenamiento solo llega a "Suficiente".

## Antes del día

- [ ] Video `data/raw_videos/demo_nuevo.mp4` que **no** se usó para entrenar ni evaluar.
- [ ] Configuración con la línea ya ajustada para ese video (`configs/mi_calle.yaml`
      o una copia `configs/demo_nuevo.yaml`).
- [ ] Probar el comando completo en la **misma computadora** que usarán.
- [ ] Plan B: video anotado ya generado (`outputs/demo_nuevo/vehicles_*.mp4`) por si
      falla la red, la GPU o el tiempo.
- [ ] Recortar el demo a 30–60 s para que corra en el tiempo de la exposición en CPU.

## Comando de la demo

```powershell
python -m vehicle_counter count --config configs/mi_calle.yaml --video data/raw_videos/demo_nuevo.mp4 --weights runs/detect/ajustado_n/weights/best.pt --out outputs/demo_nuevo --duration-s 45
```

Mientras corre, explica qué hace cada etapa: detección → seguimiento → cruce de línea
→ contador. Al terminar, abre el video anotado y `summary.json`.

## Guion de la presentación (problema, datos, resultados, demo)

| Bloque | Tiempo | Quién | Contenido |
|---|---|---|---|
| Problema | 1 min | A | Qué se cuenta y por qué es difícil (retos) |
| Datos | 2 min | B | Sesiones grabadas, ~150 cuadros, split por sesión, sin fuga |
| Método | 2 min | A | YOLO26 + ByteTrack + línea + anti‑doble‑conteo |
| Resultados | 3 min | B | Tabla comparativa, conteo 5 min, curvas |
| Errores | 2 min | A | 5 fallas con causa |
| Demo | 2 min | B | En vivo con video nuevo |
| Cierre | 1 min | ambos | Limitaciones y qué harían con más tiempo |

Ambos deben poder explicar **todo** (la rúbrica penaliza "explica uno solo"):
ensayen intercambiando bloques. El guion de diapositivas está en
[`presentacion.md`](../entregables/presentacion.md).
