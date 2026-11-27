import numpy as np
import pytest

from vehicle_counter.core.config import AppConfig, ConfigError
from vehicle_counter.video.privacy import anonymize_frame, pixelate_regions, plate_region


def _noise(h=120, w=200, seed=0):
    return np.random.default_rng(seed).integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_plate_region_is_bottom_band():
    x1, y1, x2, y2 = plate_region((0, 0, 100, 200), band=0.45, width=0.9)
    assert (x1, x2) == pytest.approx((5, 95))
    assert (y1, y2) == pytest.approx((110, 200))


def test_pixelate_changes_only_region():
    frame = _noise()
    original = frame.copy()
    n = pixelate_regions(frame, [(20, 20, 80, 80)], block=10)
    assert n == 1
    assert not np.array_equal(frame[20:80, 20:80], original[20:80, 20:80])
    assert np.array_equal(frame[:20], original[:20])
    assert np.array_equal(frame[:, 90:], original[:, 90:])
    # pixelado: dentro de cada bloque todos los píxeles son iguales
    block = frame[20:30, 20:30].reshape(-1, 3)
    assert (block == block[0]).all()


def test_pixelate_clips_out_of_bounds_and_skips_tiny():
    frame = _noise()
    assert pixelate_regions(frame, [(-50, -50, 30, 30), (10, 10, 11, 11), (500, 500, 600, 600)]) == 1


def test_anonymize_modes():
    vehicles = [(10, 10, 110, 110)]
    persons = [(150, 10, 190, 100)]
    for mode, expected in [("none", 0), ("plates", 1), ("persons", 1), ("plates_persons", 2)]:
        assert anonymize_frame(_noise(), vehicles, persons, mode) == expected


def test_privacy_config_default_and_validation():
    config = AppConfig.from_dict({"lines": [{"name": "l", "p1": [0, 0.5], "p2": [1, 0.5]}]})
    assert config.output.privacy_blur == "plates"
    assert config.to_dict()["output"]["privacy_blur"] == "plates"
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"output": {"privacy_blur": "caras"},
                             "lines": [{"name": "l", "p1": [0, 0.5], "p2": [1, 0.5]}]})
