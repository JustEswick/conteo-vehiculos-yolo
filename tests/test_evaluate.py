import json
from pathlib import Path

import pytest

from vehicle_counter.experiments.evaluate import (
    aggregate_totals,
    compare_counts,
    confusion_matrix,
    evaluate_summary,
    load_manual_csv,
    pct_error,
    write_evaluation,
    write_manual_template,
)


def test_pct_error():
    assert pct_error(10, 10) == 0.0
    assert pct_error(5, 10) == 50.0
    assert pct_error(12, 10) == 20.0
    assert pct_error(0, 0) == 0.0
    assert pct_error(3, 0) == 100.0


def test_compare_counts():
    rows = compare_counts({"auto": 8, "moto": 3}, {"auto": 10, "moto": 2, "microbús": 1})
    by_class = {row["class"]: row for row in rows}
    assert by_class["auto"]["abs_error"] == 2
    assert by_class["auto"]["signed_error"] == -2
    assert by_class["auto"]["pct_error"] == 20.0
    assert by_class["moto"]["extra"] == 1
    assert by_class["microbús"]["missed"] == 1
    assert by_class["microbús"]["pct_error"] == 100.0


def test_aggregate_totals_from_counts():
    summary = {
        "counts": {
            "linea": {
                "down": {"auto": 3, "moto": 1},
                "up": {"auto": 2},
            }
        }
    }
    assert aggregate_totals(summary) == {"auto": 5, "moto": 1}


def test_evaluate_summary():
    summary = {
        "totals_by_class": {"auto": 9, "moto": 4, "microbús": 1},
        "video": {"path": "demo.mp4", "duration_s": 21.5},
        "model": {"weights": "yolo26n.pt"},
        "processed": {"frames": 538},
        "events": 14,
        "suppressed_duplicates": 1,
    }
    manual = {"auto": 10, "moto": 4, "microbús": 2}
    result = evaluate_summary(summary, manual)
    assert result["overall"]["pred"] == 14
    assert result["overall"]["manual"] == 16
    assert result["overall"]["abs_error"] == 2
    assert result["overall"]["pct_error"] == 12.5
    assert result["overall"]["count_accuracy"] == 87.5
    assert result["suppressed_duplicates"] == 1


def test_manual_csv_roundtrip(tmp_path: Path):
    path = tmp_path / "manual.csv"
    write_manual_template(path, ("auto", "moto"))
    text = path.read_text(encoding="utf-8")
    assert "class,count" in text
    path.write_text("class,count,notes\nauto,7,\nmoto,3,\n", encoding="utf-8")
    assert load_manual_csv(path) == {"auto": 7, "moto": 3}


def test_manual_csv_accepts_spanish_headers(tmp_path: Path):
    path = tmp_path / "manual.csv"
    path.write_text("clase,conteo\nauto,5\nmoto,2\n", encoding="utf-8")
    assert load_manual_csv(path) == {"auto": 5, "moto": 2}


def test_write_evaluation(tmp_path: Path):
    result = {
        "model": "yolo26n.pt",
        "video": "demo.mp4",
        "processed_frames": 100,
        "per_class": [
            {"class": "auto", "pred": 5, "manual": 5, "abs_error": 0, "signed_error": 0, "pct_error": 0.0}
        ],
        "overall": {
            "pred": 5,
            "manual": 5,
            "abs_error": 0,
            "signed_error": 0,
            "pct_error": 0.0,
            "count_accuracy": 100.0,
            "mape_per_class": 0.0,
        },
        "suppressed_duplicates": 0,
        "events": 5,
    }
    json_path, md_path = write_evaluation(result, tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["overall"]["pct_error"] == 0.0
    assert "100.00 %" in md_path.read_text(encoding="utf-8")


def test_confusion_matrix():
    matrix = confusion_matrix(
        ["auto", "auto", "moto", "microbús"],
        ["auto", "moto", "moto", "auto"],
        ["auto", "moto", "microbús"],
    )
    assert matrix == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]


def test_missing_manual_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_manual_csv(tmp_path / "no_existe.csv")
