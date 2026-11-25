"""Conteo de vehículos que cruzan una línea virtual en video.

Proyecto 6 — Proyectos finales de Machine Learning.
"""

__version__ = "1.0.0"

from .core.config import AppConfig, CounterConfig, LineConfig, ModelConfig, OutputConfig, VideoConfig, load_config
from .core.counter import Counts, CrossingEvent, LineCounter, Track
from .core.geometry import Line

__all__ = [
    "AppConfig",
    "CounterConfig",
    "LineConfig",
    "ModelConfig",
    "OutputConfig",
    "VideoConfig",
    "load_config",
    "Counts",
    "CrossingEvent",
    "LineCounter",
    "Track",
    "Line",
]
