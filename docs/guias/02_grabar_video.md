# Guía 02 — Grabar el video propio

La ficha pide **video propio grabado desde su casa**. Es la base de 20 % de la
calificación (Datos) y de todos los experimentos, así que vale la pena hacerlo bien.

## Qué grabar

| Video | Duración | Para qué sirve |
|---|---|---|
| `sesion01_*` | 3–5 min | Cuadros para entrenar |
| `sesion02_*` | 3–5 min, otra hora/día (p. ej. sombras de tarde) | Cuadros para entrenar/validar |
| `sesion03_*` | **≥ 5 min continuos** | Prueba (test) + experimento 4 (conteo vs. manual) |
| `sesion04_noche_*` *(recomendado)* | 2–3 min de noche | Reto "noche" del análisis de errores |
| `demo_*` | 1–2 min | **Solo** para la demo en vivo; nunca se usa en entrenamiento |

Por qué varias sesiones: el split se hace **por sesión**, no por cuadro. Si todos los
cuadros salen de un solo video, el modelo "memoriza" el fondo y la evaluación queda
inflada (fuga de datos). Sesiones distintas = condiciones distintas = evaluación honesta.

## Cómo grabar

- **Cámara fija:** tripié, repisa o celular apoyado. Si la cámara se mueve, la línea
  virtual deja de estar en el mismo lugar.
- **Encuadre:** que los vehículos crucen el cuadro de forma clara, idealmente
  acercándose/alejándose o de lado, sin quedar tapados por árboles o postes.
- **Resolución:** 1080p a 25–30 fps es suficiente; 4K solo hace más lento el proceso.
- **Horizontal** (paisaje), sin zoom digital y sin estabilización agresiva.
- **Clases:** que aparezcan autos, **motos** y **microbuses**. Si casi no pasan motos
  o microbuses, graba a horas de más tráfico o más tiempo.
- **Privacidad:** graba desde tu casa, desde lejos o en ángulo para que las placas y
  caras no sean legibles. No publiques el video sin revisarlo.

## Dónde guardarlo

```
data/raw_videos/sesion01_manana.mp4
data/raw_videos/sesion02_tarde_sombras.mp4
data/raw_videos/sesion03_test_5min.mp4
data/raw_videos/sesion04_noche.mp4
data/raw_videos/demo_nuevo.mp4
```

Anota cada sesión en el registro de
[`checklist_datos_propios.md`](../proyecto/checklist_datos_propios.md) (fecha, hora,
luz, clima, duración, qué clases aparecen).

## Colocar la línea virtual

1. Copia la configuración base:

   ```powershell
   Copy-Item configs/demo_vehicles.yaml configs/mi_calle.yaml
   ```

2. Mira dónde queda la línea sin procesar todo el video:

   ```powershell
   python -m vehicle_counter preview --config configs/mi_calle.yaml --video data/raw_videos/sesion03_test_5min.mp4 --time 10 --out outputs/mi_calle
   ```

3. Edita `lines` en `configs/mi_calle.yaml` (coordenadas normalizadas 0–1) hasta que la
   línea cruce el carril donde los vehículos se ven completos y separados.
4. Cambia `output.dir` a `outputs/mi_calle`.

Consejo: la línea funciona mejor a media distancia; demasiado cerca de la cámara los
vehículos son enormes y se tapan, demasiado lejos son pequeños y se pierden.
