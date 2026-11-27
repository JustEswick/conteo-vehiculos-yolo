import pytest

from vehicle_counter.core.config import CounterConfig
from vehicle_counter.core.counter import DOWN, UP, LineCounter, Track
from vehicle_counter.core.geometry import Line

LINE = Line("linea", (0.0, 100.0), (200.0, 100.0), {"down": "entrada", "up": "salida"})


def make_counter(**kwargs) -> LineCounter:
    defaults = dict(min_hits=3, hysteresis_px=4.0, dedup_radius_px=90.0, dedup_window_s=1.5)
    defaults.update(kwargs)
    return LineCounter([LINE], CounterConfig(**defaults))


def feed(counter: LineCounter, track_id: int, points, cls_name="auto", start=0, fps=10.0):
    events = []
    for i, (x, y) in enumerate(points):
        track = Track(
            track_id=track_id,
            cls_name=cls_name,
            bbox=(x - 5, y - 12, x + 5, y),
            conf=0.9,
            point=(x, y),
        )
        events.extend(counter.update(start + i, (start + i) / fps, [track]))
    return events


def test_crossing_down_counts_once():
    counter = make_counter()
    events = feed(counter, 1, [(100, 80), (100, 85), (100, 90), (100, 95), (100, 105), (100, 115)])
    assert len(events) == 1
    event = events[0]
    assert event.direction == DOWN
    assert event.direction_label == "entrada"
    assert event.cls_name == "auto"
    assert counter.counts.get("linea", DOWN, "auto") == 1
    assert counter.counts.total() == 1
    assert 1 in counter.counted_track_ids


def test_crossing_up_counts_once():
    counter = make_counter()
    events = feed(counter, 2, [(100, 120), (100, 115), (100, 110), (100, 105), (100, 95), (100, 85)])
    assert len(events) == 1
    assert events[0].direction == UP
    assert events[0].direction_label == "salida"
    assert counter.counts.get("linea", UP, "auto") == 1


def test_no_count_with_jitter():
    counter = make_counter(hysteresis_px=6.0)
    events = feed(counter, 3, [(100, 99), (100, 101), (100, 99), (100, 101), (100, 99)])
    assert events == []
    assert counter.counts.total() == 0


def test_no_count_before_min_hits():
    counter = make_counter(min_hits=5)
    events = feed(counter, 4, [(100, 99), (100, 105), (100, 115)])
    assert events == []


def test_same_track_not_counted_twice_same_direction():
    counter = make_counter()
    points = [(100, 80), (100, 90), (100, 105), (100, 120), (100, 135), (100, 150)]
    events = feed(counter, 5, points)
    assert len(events) == 1
    assert counter.counts.total() == 1


def test_dedup_across_track_ids_after_occlusion():
    counter = make_counter(dedup_radius_px=60, dedup_window_s=2.0)
    feed(counter, 10, [(100, 80), (100, 90), (100, 105)], start=0)
    # El tracker asigna un ID nuevo al mismo vehículo tras una oclusión.
    events = feed(counter, 11, [(104, 88), (104, 100), (104, 110), (104, 120)], start=3)
    assert events == []
    assert counter.counts.total() == 1
    assert len(counter.suppressed) == 1
    assert counter.suppressed[0].track_id == 11


def test_two_vehicles_far_apart_both_counted():
    counter = make_counter(dedup_radius_px=40)
    feed(counter, 20, [(30, 80), (30, 90), (30, 105)], start=0)
    events = feed(counter, 21, [(180, 80), (180, 90), (180, 105)], start=1)
    assert len(events) == 1
    assert counter.counts.total() == 2


def test_crossing_outside_segment_ignored():
    counter = make_counter()
    events = feed(counter, 30, [(300, 80), (300, 90), (300, 105), (300, 115)])
    assert events == []
    assert counter.counts.total() == 0


def test_multiple_lines_count_independently():
    line_a = Line("a", (0.0, 100.0), (200.0, 100.0), {"down": "a1", "up": "a2"})
    line_b = Line("b", (0.0, 160.0), (200.0, 160.0), {"down": "b1", "up": "b2"})
    counter = LineCounter([line_a, line_b], CounterConfig(min_hits=2, hysteresis_px=2))
    events = feed(counter, 40, [(100, 80), (100, 95), (100, 110), (100, 150), (100, 170), (100, 180)])
    assert len(events) == 2
    assert {e.line for e in events} == {"a", "b"}
    assert counter.counts.total() == 2


def test_counts_by_class_and_direction():
    counter = make_counter(dedup_radius_px=20)
    feed(counter, 50, [(50, 80), (50, 90), (50, 105)], cls_name="auto")
    feed(counter, 51, [(120, 120), (120, 110), (120, 90)], cls_name="moto", start=5)
    feed(counter, 52, [(180, 80), (180, 90), (180, 105)], cls_name="microbús", start=10)
    assert counter.counts.get("linea", DOWN, "auto") == 1
    assert counter.counts.get("linea", UP, "moto") == 1
    assert counter.counts.get("linea", DOWN, "microbús") == 1
    assert counter.counts.totals_by_class() == {"auto": 1, "microbús": 1, "moto": 1}
    assert counter.counts.total() == 3


def test_state_is_pruned_after_max_age():
    counter = make_counter(max_age_s=1.0)
    feed(counter, 60, [(100, 80), (100, 90)], start=0)
    assert len(counter._states) == 1
    counter.update(100, 10.0, [])
    assert counter._states == {}


def test_reset_clears_everything():
    counter = make_counter()
    feed(counter, 70, [(100, 80), (100, 90), (100, 105)])
    counter.reset()
    assert counter.counts.total() == 0
    assert counter.events == []
    assert counter._states == {}


def test_reverse_crossing_by_jitter_counted_once():
    """Regresión (video propio, ID 3882): bajó y "subió" 0.3 s después por temblor.

    Con ``count_once_per_line`` el regreso no se cuenta, pero queda en
    ``suppressed`` con motivo ``reverse_crossing`` para auditarlo.
    """
    counter = make_counter()
    points = [(100, 80), (100, 90), (100, 95), (100, 106), (100, 110), (100, 93), (100, 90)]
    events = feed(counter, 3882, points)
    assert len(events) == 1
    assert events[0].direction == DOWN
    assert counter.counts.total() == 1
    assert [e.reason for e in counter.suppressed] == ["reverse_crossing"]
    assert counter.suppressed_rows()[0]["reason"] == "reverse_crossing"


def test_reverse_crossing_counted_when_disabled():
    counter = make_counter(count_once_per_line=False)
    points = [(100, 80), (100, 90), (100, 95), (100, 106), (100, 110), (100, 93), (100, 90)]
    events = feed(counter, 7, points)
    assert [e.direction for e in events] == [DOWN, UP]
    assert counter.counts.total() == 2


def test_id_switch_duplicate_has_reason():
    counter = make_counter()
    feed(counter, 10, [(100, 80), (100, 88), (100, 95), (100, 106)], start=0)
    feed(counter, 11, [(102, 92), (102, 96), (102, 98), (102, 108), (102, 115)], start=4)
    assert counter.counts.total() == 1
    assert [e.reason for e in counter.suppressed] == ["id_switch"]
