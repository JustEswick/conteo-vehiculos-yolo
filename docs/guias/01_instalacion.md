# Guía 01 — Instalación y verificación

## Local (Windows / Linux / macOS)

Requisitos: Python 3.9+ (probado con 3.10), ~2 GB libres.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # en Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .          # opcional: habilita el comando `vehicle-counter`
```

Verifica que todo funciona **sin GPU y sin descargar nada**:

```powershell
python -m pytest -q                                   # deben pasar todas las pruebas
python -m vehicle_counter --help                      # lista los subcomandos
python -m vehicle_counter synthetic --out outputs/synthetic   # demo sintético con verdad conocida
```

El último comando genera un video sintético, lo cuenta y lo compara contra la verdad
conocida (`outputs/synthetic/run/summary.json`, `outputs/synthetic/evaluation/`).

## Pesos del modelo

Los pesos preentrenados en COCO viven en `models/` (no se versionan). Si faltan,
Ultralytics los descarga solos la primera vez que se usan `models/yolo26n.pt` o
`models/yolo26s.pt`.

## Google Colab (GPU)

1. Abre `notebooks/conteo_vehiculos_colab.ipynb` en Colab.
2. *Entorno de ejecución → Cambiar tipo → GPU (T4)*.
3. Ejecuta las celdas en orden. El notebook instala dependencias, **clona este
   repositorio** y usa el paquete real: video de demo o propio (Drive), conteo,
   evaluación contra conteo manual, ajuste fino y velocidad nano vs. small.

Para usar **tus** datos en Colab, sube el video y el dataset a Google Drive y cambia
las rutas de la celda de datos (ver [guía 05](05_entrenamiento_colab.md)).

## Problemas comunes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError: vehicle_counter` | No se ejecuta desde la raíz del repo | `cd` a la raíz o `pip install -e .` |
| `No existe la configuración` | Ruta de `--config` incorrecta | Usa rutas relativas a la raíz (`configs/...`) |
| Muy lento (~6 FPS) | CPU | Usa `--width 960`, `--stride 2` para pruebas, o Colab con GPU |
| Error al instalar `lapx` | Falta compilador | `pip install lapx --only-binary :all:` |
