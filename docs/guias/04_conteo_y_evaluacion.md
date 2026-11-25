# Guía 04 — Contar vehículos y medir el error (experimento 4)

## 1. Contar

```powershell
python -m vehicle_counter count --config configs/mi_calle.yaml --video data/raw_videos/sesion03_test_5min.mp4 --weights models/yolo26n.pt --out outputs/mi_calle_n
```

Opciones útiles: `--weights runs/detect/<nombre>/weights/best.pt` (modelo ajustado),
`--line-y 0.6`, `--width 960`, `--stride 2` (más rápido, puede perder cruces),
`--no-video`, `--no-crops`, `--duration-s 30` (prueba corta).

Salidas en la carpeta `--out`:

| Archivo | Para qué |
|---|---|
| `vehicles_<modelo>.mp4` | Video anotado (cajas, IDs, línea, contadores) para la demo |
| `summary.json` | Totales por clase y sentido, FPS |
| `events.csv` | Un renglón por cruce: cuadro, tiempo, ID, clase, sentido |
| `suppressed.csv` | Cruces descartados por el anti‑doble‑conteo |
| `crossings/*.jpg` | Recorte de cada vehículo contado (para auditar) |
| `config_used.yaml` | Configuración exacta usada (reproducibilidad) |

## 2. Conteo manual (verdad de referencia)

```powershell
python scripts/datos/make_manual_count.py --out outputs/mi_calle_n/manual_count.csv
```

Abre el CSV y escribe cuántos vehículos de cada clase cruzan **la misma línea** en los
5 minutos. Recomendaciones:

- Cuenta **sin mirar** el resultado automático (si no, te sesgas).
- Usa un reproductor con pausa y cuadro a cuadro (VLC: tecla `E`).
- Si son dos, cuenten por separado y concilien diferencias; anota los casos dudosos.
- Usa el mismo criterio que el sistema: se cuenta cuando el **punto inferior** del
  vehículo cruza la línea; un vehículo que ya estaba cruzado al inicio no cuenta.

## 3. Comparar

```powershell
python -m vehicle_counter evaluate --pred outputs/mi_calle_n/summary.json --manual outputs/mi_calle_n/manual_count.csv --out outputs/mi_calle_n/evaluation
```

Genera `evaluation.json`, `evaluation.md` y una gráfica con error absoluto y
porcentual por clase.

**Cómo se calcula:** `error % = |automático − manual| / manual × 100`, por clase y
total. Un error total bajo puede esconder errores que se cancelan (p. ej. +2 autos y
−2 motos), por eso se reporta también por clase.

## 4. Repetir con otros modelos

Corre el paso 1 con `models/yolo26s.pt` y con el modelo ajustado (`best.pt`) sobre
**el mismo video y la misma línea**, y evalúa contra el **mismo** CSV manual. Así las
filas son comparables.
