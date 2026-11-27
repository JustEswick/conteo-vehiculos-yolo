import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vehicle_counter.dataset.dataset import (
    assign_splits,
    average_hash,
    find_cross_split_duplicates,
    leakage_report,
    split_by_session,
    validate_labels,
)


def test_split_by_session_is_disjoint_and_complete():
    sessions = [f"s{i}" for i in range(6)]
    split = split_by_session(sessions, 0.6, 0.2, 0.2, seed=3)
    flat = split["train"] + split["val"] + split["test"]
    assert sorted(flat) == sorted(sessions)
    assert len(set(flat)) == len(flat)
    assert split["train"] and split["val"] and split["test"]


def test_split_is_deterministic():
    sessions = [f"s{i}" for i in range(5)]
    assert split_by_session(sessions, seed=1) == split_by_session(sessions, seed=1)
    assert split_by_session(sessions, seed=1) != split_by_session(sessions, seed=2)


def test_split_with_two_sessions():
    split = split_by_session(["a", "b"])
    assert split["train"] == ["a"]
    assert split["val"] == ["b"]
    assert split["test"] == []


def test_assign_splits_rejects_overlap():
    rows = [{"session": "s1", "image": "a.jpg"}]
    with pytest.raises(ValueError):
        assign_splits(rows, {"train": ["s1"], "val": ["s1"], "test": []})


def test_assign_splits_requires_assignment():
    rows = [{"session": "s2", "image": "a.jpg"}]
    with pytest.raises(ValueError):
        assign_splits(rows, {"train": ["s1"], "val": [], "test": []})


def _write_label(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_validate_labels_detects_errors(tmp_path: Path):
    _write_label(tmp_path / "ok.txt", "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    _write_label(tmp_path / "empty.txt", "")
    _write_label(tmp_path / "bad_cols.txt", "0 0.5 0.5\n")
    _write_label(tmp_path / "bad_class.txt", "9 0.5 0.5 0.2 0.2\n")
    _write_label(tmp_path / "out_of_range.txt", "0 1.5 0.5 0.2 0.2\n")
    _write_label(tmp_path / "zero_area.txt", "0 0.5 0.5 0.0 0.2\n")

    report = validate_labels(tmp_path, nc=3)
    assert report["files"] == 6
    assert report["empty_files"] == 1
    assert report["invalid_lines"] == 1
    assert report["unknown_class"] == 1
    assert report["out_of_range"] == 1
    assert report["zero_area"] == 1
    assert report["ok"] is False
    assert len(report["examples"]) == 4


def test_validate_labels_ok(tmp_path: Path):
    _write_label(tmp_path / "ok.txt", "0 0.5 0.5 0.2 0.2\n2 0.1 0.9 0.05 0.1\n")
    report = validate_labels(tmp_path, nc=3)
    assert report["ok"] is True
    assert report["files"] == 1


def _save_image(path: Path, pattern: str) -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    if pattern == "corner":
        image[:] = 40
        image[:32, :32] = 255
    elif pattern == "stripes":
        image[:] = 30
        image[:, ::8] = 220
    elif pattern == "gradient":
        ramp = np.linspace(0, 255, 64, dtype=np.uint8)
        image[:] = ramp[None, :, None]
    else:
        raise ValueError(pattern)
    cv2.imwrite(str(path), image)


def test_average_hash_and_duplicates(tmp_path: Path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    c = tmp_path / "c.jpg"
    _save_image(a, "corner")
    _save_image(b, "corner")
    _save_image(c, "stripes")
    assert average_hash(a) == average_hash(b)
    assert average_hash(a) != average_hash(c)

    rows = [
        {"session": "s1", "split": "train", "image": str(a)},
        {"session": "s2", "split": "val", "image": str(b)},
        {"session": "s2", "split": "val", "image": str(c)},
    ]
    duplicates = find_cross_split_duplicates(rows, threshold=4)
    assert len(duplicates) == 1
    assert {duplicates[0]["split_a"], duplicates[0]["split_b"]} == {"train", "val"}


def test_leakage_report_detects_session_overlap(tmp_path: Path):
    a = tmp_path / "a.jpg"
    _save_image(a, "corner")
    rows = [{"session": "s1", "split": "train", "image": str(a)}]
    report = leakage_report(rows, {"train": ["s1"], "val": ["s1"], "test": []}, check_hashes=False)
    assert report["ok"] is False
    assert report["session_overlaps"]


def test_leakage_report_ok(tmp_path: Path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    _save_image(a, "corner")
    _save_image(b, "stripes")
    rows = [
        {"session": "s1", "split": "train", "image": str(a)},
        {"session": "s2", "split": "val", "image": str(b)},
    ]
    report = leakage_report(rows, {"train": ["s1"], "val": ["s2"], "test": []}, check_hashes=True)
    assert report["ok"] is True
    assert json.dumps(report)  # serializable


def test_remap_to_coco_rewrites_class_ids(tmp_path):
    import yaml

    from vehicle_counter.dataset.dataset import COCO_NAMES, remap_to_coco

    root = tmp_path / "ds"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        (root / "images" / split / f"{split}_0.jpg").write_bytes(b"x")
    (root / "labels" / "val" / "val_0.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n2 0.7 0.7 0.2 0.2\n", encoding="utf-8"
    )
    data_yaml = root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(root), "train": "images/train", "val": "images/val",
        "nc": 3, "names": {0: "auto", 1: "moto", 2: "microbús"},
    }, allow_unicode=True), encoding="utf-8")

    info = remap_to_coco(data_yaml, tmp_path / "coco")

    assert info["coco_classes"] == [2, 3, 5]
    assert info["class_mapping"] == {"auto": "car", "moto": "motorcycle", "microbús": "bus"}
    labels = (tmp_path / "coco" / "labels" / "val" / "val_0.txt").read_text(encoding="utf-8").split()
    assert labels[0::5] == ["2", "3", "5"]
    # imagen sin etiqueta -> archivo vacío (imagen sin vehículos)
    assert (tmp_path / "coco" / "labels" / "train" / "train_0.txt").read_text(encoding="utf-8") == ""
    out = yaml.safe_load((tmp_path / "coco" / "data.yaml").read_text(encoding="utf-8"))
    assert out["nc"] == 80 and out["names"][2] == "car" and len(COCO_NAMES) == 80
    assert "test" not in out


def test_remap_to_coco_rejects_unknown_class(tmp_path):
    import pytest
    import yaml

    from vehicle_counter.dataset.dataset import remap_to_coco

    (tmp_path / "images" / "val").mkdir(parents=True)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": str(tmp_path), "val": "images/val", "names": ["bicicleta"]}),
                         encoding="utf-8")
    with pytest.raises(ValueError, match="bicicleta"):
        remap_to_coco(data_yaml, tmp_path / "out")
