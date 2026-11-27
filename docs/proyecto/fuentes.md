# Fuentes, datasets y modelos preentrenados

Este proyecto usa **pesos genéricos preentrenados en COCO** y un **video de ejemplo
público**. No se parte de ningún modelo ya entrenado para conteo de vehículos: el
conteo se construye con detección + seguimiento + geometría de línea.

## 1. Modelos

| Modelo | Uso en el proyecto | Pesos | Licencia | Fuente |
|---|---|---|---|---|
| **YOLO26n** | Detección base (nano), demo y ajuste fino | `yolo26n.pt` (COCO) | AGPL-3.0 | [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) |
| **YOLO26s** | Comparación nano vs. small | `yolo26s.pt` (COCO) | AGPL-3.0 | [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) |
| **ByteTrack** | Seguimiento multi-objeto (IDs estables) | `bytetrack.yaml` | MIT | [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack) |

Los pesos `yolo26n.pt` / `yolo26s.pt` se descargan automáticamente desde los
repositorios de Ultralytics la primera vez que se ejecuta el código. Están
entrenados sobre **COCO** (80 clases genéricas); nosotros solo usamos las clases
`car` (2), `motorcycle` (3), `bus` (5) y `truck` (7).

> **Regla del curso:** se permiten pesos genéricos (COCO/ImageNet), pero **no** un
> modelo ya entrenado específicamente para conteo de vehículos. Este proyecto
> cumple la regla: el ajuste fino, si se hace, parte de `yolo26n.pt` (COCO).

## 2. Datasets y material de ejemplo

| Recurso | Uso | Licencia / condiciones | Enlace |
|---|---|---|---|
| **COCO** (Common Objects in Context) | Clases y pesos preentrenados | Creative Commons Attribution 4.0 | [cocodataset.org](https://cocodataset.org/) |
| **Video `vehicles.mp4`** (Roboflow / Supervision) | Demo de autopista con cámara fija | Ejemplo público de Supervision | [media.roboflow.com](https://media.roboflow.com/supervision/video-examples/vehicles.mp4) |
| **Dataset propio** (~150 cuadros etiquetados) | Ajuste fino real del proyecto | Generado por el autor del proyecto | Ver `docs/guias/03_etiquetado.md` |

El video `vehicles.mp4` se usa **solo como demostración** porque es una autopista
fija, sin personas identificables y con vehículos de varios tipos. Para la entrega
final se debe grabar un video propio (ver README, sección 4).

## 3. Referencias técnicas

1. **Ultralytics** (2026). *YOLO26: modelo de detección en tiempo real*.
   Documentación oficial: <https://docs.ultralytics.com/models/yolo26/>
2. **Lin, T.-Y., Maire, M., Belongie, S., et al.** (2014). *Microsoft COCO:
   Common Objects in Context*. ECCV 2014. <https://arxiv.org/abs/1405.0312>
3. **Zhang, Y., Sun, P., Jiang, Y., et al.** (2022). *ByteTrack: Multi-Object
   Tracking by Associating Every Detection Box*. ECCV 2022.
   <https://arxiv.org/abs/2110.06864>
4. **Jocher, G., Chaurasia, A., Qiu, J.** (2023). *Ultralytics YOLOv8*.
   <https://github.com/ultralytics/ultralytics>
5. **Roboflow Supervision** — ejemplos y utilidades de visión.
   <https://github.com/roboflow/supervision>

## 4. Herramientas de software

| Herramienta | Uso | Licencia |
|---|---|---|
| Python 3.9+ | Lenguaje | PSF |
| Ultralytics 8.4+ | Detección/entrenamiento | AGPL-3.0 |
| OpenCV 4.10+ | Video, dibujo, E/S | Apache-2.0 |
| NumPy | Cálculo numérico | BSD-3 |
| Matplotlib | Gráficas y reportes | PSF-based |
| pandas | Tablas de resultados | BSD-3 |
| PyYAML | Configuración | MIT |
| lapx | Asignación para ByteTrack | BSD-3 |
| pytest | Pruebas | MIT |

## 5. Cómo citar este proyecto

```bibtex
@misc{proyecto6_conteo_vehiculos_2026,
  title  = {Proyecto 6: Conteo de vehículos que cruzan una línea virtual con YOLO26},
  author = {Isaac},
  year   = {2026},
  note   = {Proyecto final del curso de Machine Learning}
}
```

## 6. Nota sobre privacidad

- No se publican placas ni caras legibles. El video de ejemplo es una autopista
  sin personas identificables.
- Con video propio, el pipeline pixela por defecto la franja inferior de cada
  vehículo, donde van las placas (`output.privacy_blur: plates`); con
  `plates_persons` también pixela a las personas. Es una heurística: revisa el video
  anotado antes de mostrarlo o publicarlo.
- Los recortes de auditoría (`outputs/*/crossings/*.jpg`) pueden contener placas;
  no se versionan en git (ver `.gitignore`).
