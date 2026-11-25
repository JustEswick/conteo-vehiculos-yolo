import math

import pytest

from vehicle_counter.core.geometry import Line, projection_param, signed_distance


def test_signed_distance_sign_convention():
    p1, p2 = (0.0, 0.0), (100.0, 0.0)
    assert signed_distance(p1, p2, (50.0, 10.0)) == pytest.approx(10.0)
    assert signed_distance(p1, p2, (50.0, -10.0)) == pytest.approx(-10.0)
    assert signed_distance(p1, p2, (50.0, 0.0)) == pytest.approx(0.0)


def test_projection_param():
    p1, p2 = (0.0, 0.0), (100.0, 0.0)
    assert projection_param(p1, p2, (0.0, 5.0)) == pytest.approx(0.0)
    assert projection_param(p1, p2, (50.0, 5.0)) == pytest.approx(0.5)
    assert projection_param(p1, p2, (100.0, -5.0)) == pytest.approx(1.0)


def test_line_contains_and_length():
    line = Line("l", (0.0, 100.0), (200.0, 100.0), {"down": "a", "up": "b"})
    assert line.length == pytest.approx(200.0)
    assert line.contains((100.0, 120.0))
    assert not line.contains((250.0, 120.0))
    assert line.contains((250.0, 120.0), margin=0.3)


def test_line_unit_normal_points_down():
    line = Line("l", (0.0, 100.0), (200.0, 100.0), {})
    nx, ny = line.unit_normal()
    assert nx == pytest.approx(0.0, abs=1e-9)
    assert ny == pytest.approx(1.0)


def test_line_from_normalized():
    line = Line.from_normalized("l", (0.0, 0.5), (1.0, 0.5), width=640, height=480)
    assert line.p1 == (0.0, 240.0)
    assert line.p2 == (640.0, 240.0)
    assert line.midpoint() == (320.0, 240.0)


def test_zero_length_line_rejected():
    line = Line("l", (10.0, 10.0), (10.0, 10.0), {})
    with pytest.raises(ValueError):
        line.distance((0.0, 0.0))
