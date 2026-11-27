from pathlib import Path

import pytest
import yaml

from vehicle_counter.core.config import AppConfig, ConfigError, load_config, save_config


def test_load_demo_config():
    config = load_config("configs/demo_vehicles.yaml")
    assert config.model.weights == "models/yolo26n.pt"
    assert config.model.imgsz == 960
    assert len(config.lines) == 1
    line = config.lines[0]
    assert line.p1 == (0.02, 0.60)
    assert line.p2 == (0.98, 0.60)
    assert line.direction_labels["down"] == "hacia_la_camara"


def test_deep_merge_keeps_defaults(tmp_path: Path):
    path = tmp_path / "partial.yaml"
    path.write_text(yaml.safe_dump({"model": {"weights": "yolo26s.pt"}}), encoding="utf-8")
    config = load_config(path)
    assert config.model.weights == "yolo26s.pt"
    assert config.model.imgsz == 960  # valor del default
    assert config.video.process_width == 1280
    assert config.counter.min_hits == 3


def test_invalid_line_coordinates(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        yaml.safe_dump({"lines": [{"name": "l", "p1": [0.0, 1.5], "p2": [1.0, 0.5]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_duplicate_line_names(tmp_path: Path):
    path = tmp_path / "dup.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "lines": [
                    {"name": "l", "p1": [0.0, 0.5], "p2": [1.0, 0.5]},
                    {"name": "l", "p1": [0.0, 0.7], "p2": [1.0, 0.7]},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_invalid_reference_point(tmp_path: Path):
    path = tmp_path / "bad_ref.yaml"
    path.write_text(
        yaml.safe_dump({"counter": {"reference_point": "esquina"}}), encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_roundtrip(tmp_path: Path):
    config = load_config("configs/default.yaml")
    out = tmp_path / "saved.yaml"
    save_config(config, out)
    loaded = load_config(out, defaults_path=out)
    assert loaded.to_dict()["model"]["weights"] == config.model.weights
    assert loaded.to_dict()["lines"] == config.to_dict()["lines"]


def test_from_dict_minimal():
    config = AppConfig.from_dict({"lines": [{"name": "l", "p1": [0, 0.5], "p2": [1, 0.5]}]})
    assert config.model.weights == "models/yolo26n.pt"
    assert config.counter.dedup_radius_px == 90.0


def test_default_yaml_aliases_map_to_target_classes():
    """Regresión: cada alias del YAML por defecto debe apuntar a una clase objetivo.

    Antes `moto: motocicleta` hacía que un modelo ajustado (clase `moto`)
    descartara todas las motos.
    """
    from vehicle_counter.core.config import DEFAULT_CONFIG_PATH

    config = load_config(DEFAULT_CONFIG_PATH)
    targets = set(config.model.target_classes)
    bad = {k: v for k, v in config.model.class_aliases.items() if v not in targets}
    assert not bad, f"alias que no apuntan a clases objetivo: {bad}"


def test_cli_parser_builds():
    """La CLI importa y arma todos los subcomandos (atrapa errores de sintaxis en cli.py)."""
    from vehicle_counter.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["remap-coco", "--data", "a.yaml", "--out", "b"])
    assert args.func.__name__ == "cmd_remap_coco"


def test_model_label_and_training_time(tmp_path):
    import json as _json

    from vehicle_counter.cli import model_label, training_time_s

    run = tmp_path / "runs" / "detect" / "ajustado_n"
    (run / "weights").mkdir(parents=True)
    (run / "training_meta.json").write_text(_json.dumps({"wall_time_s": 194.12}), encoding="utf-8")
    best = run / "weights" / "best.pt"
    assert model_label(best) == "ajustado_n"
    assert model_label("models/yolo26s.pt") == "yolo26s"
    assert training_time_s(best) == 194.12
    assert training_time_s("models/yolo26n.pt") is None
