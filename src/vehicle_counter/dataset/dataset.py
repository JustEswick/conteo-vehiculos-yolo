"""Extracción de cuadros, split por sesión y auditoría de fuga de datos."""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

SPLITS = ("train", "val", "test")


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    session: str,
    every_s: float = 1.0,
    max_frames: int | None = None,
    width: int = 1280,
    start_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Extrae cuadros cada ``every_s`` segundos y escribe un manifiesto."""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(every_s * fps)))
    start_frame = max(0, int(round(start_s * fps)))

    rows: list[dict[str, Any]] = []
    index = 0
    frame_idx = start_frame
    while frame_idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if width and frame.shape[1] > width:
            scale = width / frame.shape[1]
            frame = cv2.resize(frame, (width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        name = f"{session}_{index:05d}.jpg"
        image_path = images_dir / name
        cv2.imwrite(str(image_path), frame)
        rows.append(
            {
                "session": session,
                "video": str(video_path),
                "frame_idx": frame_idx,
                "time_s": round(frame_idx / fps, 3),
                "image": str(image_path),
            }
        )
        index += 1
        if max_frames is not None and len(rows) >= max_frames:
            break
        frame_idx += step

    cap.release()
    manifest = out_dir / "frames.csv"
    _write_manifest(rows, manifest)
    return rows


def _write_manifest(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def split_by_session(
    sessions: Iterable[str],
    train: float = 0.70,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Divide **sesiones completas** en train/val/test (sin fuga por cuadro)."""
    sessions = sorted(set(str(s) for s in sessions))
    if not sessions:
        raise ValueError("No hay sesiones para dividir")
    total = train + val + test
    if total <= 0:
        raise ValueError("Las proporciones deben sumar más de cero")
    train, val, test = train / total, val / total, test / total

    rng = random.Random(seed)
    shuffled = sessions[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 1:
        return {"train": shuffled, "val": [], "test": []}
    if n == 2:
        return {"train": [shuffled[0]], "val": [shuffled[1]], "test": []}

    n_train = max(1, int(round(n * train)))
    n_val = max(1, int(round(n * val)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    n_test = n - n_train - n_val
    if n_test < 1:
        n_train = max(1, n_train - 1)
        n_test = 1

    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def assign_splits(
    rows: Sequence[Mapping[str, Any]], session_split: Mapping[str, Sequence[str]]
) -> list[dict[str, Any]]:
    session_to_split: dict[str, str] = {}
    for split, sessions in session_split.items():
        if split not in SPLITS:
            raise ValueError(f"Split desconocido: {split}")
        for session in sessions:
            if session in session_to_split:
                raise ValueError(f"La sesión '{session}' aparece en dos splits (fuga de datos)")
            session_to_split[session] = split
    result = []
    for row in rows:
        session = str(row["session"])
        if session not in session_to_split:
            raise ValueError(f"La sesión '{session}' no está asignada a ningún split")
        result.append({**row, "split": session_to_split[session]})
    return result


def write_data_yaml(
    path: str | Path, root: str | Path, class_names: Sequence[str]
) -> Path:
    """Escribe ``data.yaml`` con rutas relativas al archivo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(class_names))
    content = (
        f"path: {Path(root).as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(class_names)}\n"
        "names:\n"
        f"{names}\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def materialize_dataset(
    rows: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    class_names: Sequence[str],
    labels_src: str | Path | None = None,
) -> Path:
    """Copia imágenes y etiquetas a la estructura YOLO y escribe ``data.yaml``."""
    out_dir = Path(out_dir)
    labels_root = Path(labels_src) if labels_src else out_dir / "labels_src"
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    copied = 0
    for row in rows:
        split = str(row["split"])
        if split not in SPLITS:
            continue
        image_src = Path(str(row["image"]))
        if not image_src.exists():
            continue
        image_dst = out_dir / "images" / split / image_src.name
        shutil.copy2(image_src, image_dst)
        label_src = labels_root / f"{image_src.stem}.txt"
        label_dst = out_dir / "labels" / split / f"{image_src.stem}.txt"
        if label_src.exists():
            shutil.copy2(label_src, label_dst)
        else:
            label_dst.write_text("", encoding="utf-8")
        copied += 1

    data_yaml = write_data_yaml(out_dir / "data.yaml", out_dir, class_names)
    (out_dir / "split_summary.json").write_text(
        json.dumps(
            {
                "images": copied,
                "per_split": {
                    split: sum(1 for r in rows if str(r.get("split")) == split)
                    for split in SPLITS
                },
                "sessions": {
                    split: sorted({str(r["session"]) for r in rows if str(r.get("split")) == split})
                    for split in SPLITS
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def validate_labels(labels_dir: str | Path, nc: int) -> dict[str, Any]:
    """Valida archivos YOLO: 5 columnas, clase válida, coordenadas 0-1."""
    labels_dir = Path(labels_dir)
    files = sorted(labels_dir.rglob("*.txt"))
    report: dict[str, Any] = {
        "files": len(files),
        "empty_files": 0,
        "invalid_lines": 0,
        "unknown_class": 0,
        "out_of_range": 0,
        "zero_area": 0,
        "examples": [],
    }
    for path in files:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            report["empty_files"] += 1
            continue
        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            problem = None
            if len(parts) != 5:
                problem = "invalid_line"
            else:
                try:
                    cls_id = int(float(parts[0]))
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    problem = "invalid_line"
                else:
                    if cls_id < 0 or cls_id >= nc:
                        problem = "unknown_class"
                    elif any(v < 0.0 or v > 1.0 for v in coords):
                        problem = "out_of_range"
                    elif coords[2] <= 0 or coords[3] <= 0:
                        problem = "zero_area"
            if problem:
                key = {"invalid_line": "invalid_lines"}.get(problem, problem)
                report[key] += 1
                if len(report["examples"]) < 10:
                    report["examples"].append(f"{path.name}:{line_no} -> {problem}")
    report["ok"] = (
        report["invalid_lines"] == 0
        and report["unknown_class"] == 0
        and report["out_of_range"] == 0
        and report["zero_area"] == 0
    )
    return report


def average_hash(image: str | Path | np.ndarray, size: int = 8) -> np.uint64:
    """Hash perceptual simple (aHash) para detectar casi-duplicados."""
    if isinstance(image, (str, Path)):
        buffer = np.fromfile(str(image), dtype=np.uint8)
        img = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE) if buffer.size else None
        if img is None:
            raise FileNotFoundError(f"No se pudo leer {image}")
    else:
        img = image
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mean = float(small.mean())
    bits = (small > mean).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return np.uint64(value)


def hamming_distance(a: np.uint64, b: np.uint64) -> int:
    return int(np.unpackbits(np.array([a ^ b], dtype=np.uint64).view(np.uint8)).sum())


def find_cross_split_duplicates(
    rows: Sequence[Mapping[str, Any]], threshold: int = 6
) -> list[dict[str, Any]]:
    """Busca imágenes casi idénticas en splits distintos (fuga por fotos repetidas)."""
    entries: list[tuple[str, str, np.uint64, str]] = []
    for row in rows:
        image = Path(str(row["image"]))
        if not image.exists():
            continue
        try:
            digest = average_hash(image)
        except Exception:
            continue
        entries.append((str(row["split"]), str(row["session"]), digest, image.name))
    duplicates: list[dict[str, Any]] = []
    for i in range(len(entries)):
        split_a, session_a, hash_a, name_a = entries[i]
        for j in range(i + 1, len(entries)):
            split_b, session_b, hash_b, name_b = entries[j]
            if split_a == split_b:
                continue
            distance = hamming_distance(hash_a, hash_b)
            if distance <= threshold:
                duplicates.append(
                    {
                        "a": name_a,
                        "b": name_b,
                        "split_a": split_a,
                        "split_b": split_b,
                        "sessions": [session_a, session_b],
                        "hamming": distance,
                    }
                )
    return duplicates


def leakage_report(
    rows: Sequence[Mapping[str, Any]],
    session_split: Mapping[str, Sequence[str]],
    check_hashes: bool = True,
    max_examples: int = 50,
) -> dict[str, Any]:
    """Verifica que ninguna sesión ni imagen casi-duplicada cruce splits.

    ``check_hashes=False`` se usa solo con datos sintéticos cuyo fondo es
    idéntico entre sesiones: ahí el hash perceptual da falsos positivos y la
    garantía real es el split por sesión.
    """
    seen: dict[str, str] = {}
    overlaps = []
    for split, sessions in session_split.items():
        for session in sessions:
            if session in seen:
                overlaps.append({"session": session, "splits": [seen[session], split]})
            seen[session] = split
    duplicates = find_cross_split_duplicates(rows) if check_hashes else []
    return {
        "sessions": {split: sorted(list(sessions)) for split, sessions in session_split.items()},
        "session_overlaps": overlaps,
        "hash_check": bool(check_hashes),
        "cross_split_duplicate_count": len(duplicates),
        "cross_split_duplicates": duplicates[:max_examples],
        "duplicates_truncated": len(duplicates) > max_examples,
        "ok": not overlaps and not duplicates,
    }


# ---------------------------------------------------------------- remapeo COCO
# Nombres de las 80 clases de COCO en el orden de los pesos preentrenados de YOLO.
COCO_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# Clase canónica del proyecto -> índice COCO equivalente.
CANONICAL_TO_COCO: dict[str, int] = {"auto": 2, "moto": 3, "microbús": 5, "camión": 7}


def _dataset_names(data: Mapping[str, Any]) -> list[str]:
    names = data.get("names")
    if isinstance(names, Mapping):
        return [str(names[k]) for k in sorted(names, key=int)]
    if isinstance(names, Sequence) and not isinstance(names, str):
        return [str(n) for n in names]
    raise ValueError("data.yaml no tiene 'names'")


def _dataset_root(data_yaml: Path, data: Mapping[str, Any]) -> Path:
    raw = Path(str(data.get("path") or data_yaml.parent))
    if raw.is_absolute():
        return raw
    for candidate in (data_yaml.parent / raw, Path.cwd() / raw):
        if candidate.exists():
            return candidate.resolve()
    return (Path.cwd() / raw).resolve()


def _split_dir(root: Path, rel: str) -> Path | None:
    """Carpeta de imágenes de un split; acepta el ``../train/images`` de Roboflow.

    Igual que Ultralytics: si ``root/rel`` no existe y ``rel`` empieza con ``../``,
    se prueba ``root/rel[3:]``.
    """
    candidate = (root / rel).resolve()
    if candidate.is_dir():
        return candidate
    if rel.startswith("../"):
        candidate = (root / rel[3:]).resolve()
        if candidate.is_dir():
            return candidate
    return None


def _labels_dir_for(images_dir: Path) -> Path:
    """Convención YOLO: .../images/<split> -> .../labels/<split> (último "images")."""
    parts = list(images_dir.parts)
    if "images" not in parts:
        raise ValueError(f"{images_dir}: se esperaba una carpeta 'images'")
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts)


_ROBOFLOW_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$", re.IGNORECASE)
_EXT_SUFFIX = re.compile(r"_(jpe?g|png|bmp|webp)$", re.IGNORECASE)
_FRAME_SUFFIX = re.compile(r"([_-]?frame)?[_-]?\d+$", re.IGNORECASE)


def session_from_filename(name: str) -> str:
    """Sesión de origen a partir del nombre de una imagen.

    Acepta los nombres de ``extract`` (``sesion01_00012.jpg`` → ``sesion01``) y los de
    un export de Roboflow, que agrega ``_jpg.rf.<hash>`` y duplica imágenes al aumentar
    datos (``Sesion_02_frame_07_jpg.rf.ab12.jpg`` → ``Sesion_02``).
    """
    stem = Path(name).stem
    stem = _ROBOFLOW_SUFFIX.sub("", stem)
    stem = _EXT_SUFFIX.sub("", stem)
    session = _FRAME_SUFFIX.sub("", stem)
    return session or stem


def dataset_split_dirs(data_yaml: str | Path) -> dict[str, tuple[Path, Path]]:
    """``{split: (carpeta de imágenes, carpeta de etiquetas)}`` de un ``data.yaml``.

    Funciona con la salida de ``split`` (``images/train``) y con un export de
    Roboflow (``train/images``, rutas ``../train/images``).
    """
    import yaml

    data_yaml = Path(data_yaml)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = _dataset_root(data_yaml, data)
    result: dict[str, tuple[Path, Path]] = {}
    for split in SPLITS:
        rel = data.get(split)
        if not rel:
            continue
        images = _split_dir(root, str(rel))
        if images is not None:
            result[split] = (images, _labels_dir_for(images))
    return result


def audit_dataset(data_yaml: str | Path, check_hashes: bool = True) -> dict[str, Any]:
    """Revisa un dataset ya dividido (p. ej. exportado de Roboflow) sin ``frames.csv``.

    Infiere la sesión de cada imagen por su nombre, cuenta cajas por clase y split y
    corre :func:`leakage_report`. Las copias aumentadas de una misma imagen quedan en
    el mismo split, así que solo cuentan como fuga si cruzan de split.
    """
    import yaml

    data_yaml = Path(data_yaml)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = _dataset_names(data)
    rows: list[dict[str, Any]] = []
    session_split: dict[str, set[str]] = {}
    counts: dict[str, dict[str, Any]] = {}
    for split, (images_dir, labels_dir) in dataset_split_dirs(data_yaml).items():
        split_counts: dict[str, Any] = {"imágenes": 0, **{n: 0 for n in names}}
        sessions: set[str] = set()
        for image in sorted(p for p in images_dir.iterdir() if p.is_file()):
            session = session_from_filename(image.name)
            sessions.add(session)
            rows.append({"image": str(image), "split": split, "session": session})
            split_counts["imágenes"] += 1
            label = labels_dir / f"{image.stem}.txt"
            if label.exists():
                for line in label.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        cls = int(float(line.split()[0]))
                        if 0 <= cls < len(names):
                            split_counts[names[cls]] += 1
        session_split[split] = sessions
        counts[split] = split_counts
    report = leakage_report(rows, {s: sorted(v) for s, v in session_split.items()}, check_hashes)
    report["class_names"] = names
    report["counts"] = counts
    return report


def reassign_sessions(
    data_yaml: str | Path,
    out_dir: str | Path,
    moves: Mapping[str, str],
    dedupe_eval: bool = True,
) -> dict[str, Any]:
    """Copia un dataset dividido moviendo sesiones completas de split.

    Sirve para corregir un export (p. ej. de Roboflow) sin volver a etiquetar:
    ``moves={"Demo": "test"}`` pasa todas las imágenes de la sesión ``Demo`` a test.
    La salida usa la estructura de ``split`` (``images/<split>``, ``labels/<split>``),
    con ``data.yaml`` y ``leakage_report.json``.

    Con ``dedupe_eval=True``, en val y test se conserva **una sola copia** de cada
    imagen de origen: Roboflow duplica las de train al aumentar datos, y evaluar
    copias casi idénticas inflaría el peso de esos cuadros en el mAP.
    """
    import yaml

    data_yaml = Path(data_yaml)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = _dataset_names(data)
    bad = {s: t for s, t in moves.items() if t not in SPLITS}
    if bad:
        raise ValueError(f"Split destino inválido: {bad} (usa {SPLITS})")
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} no está vacía")

    seen_sources: set[tuple[str, str]] = set()
    moved: dict[str, int] = defaultdict(int)
    dropped = 0
    found_sessions: set[str] = set()
    for split, (images_dir, labels_dir) in dataset_split_dirs(data_yaml).items():
        for image in sorted(p for p in images_dir.iterdir() if p.is_file()):
            session = session_from_filename(image.name)
            found_sessions.add(session)
            target = moves.get(session, split)
            if dedupe_eval and target != "train":
                source = _EXT_SUFFIX.sub("", _ROBOFLOW_SUFFIX.sub("", image.stem))
                if (target, source) in seen_sources:
                    dropped += 1
                    continue
                seen_sources.add((target, source))
            dst_images = out_dir / "images" / target
            dst_labels = out_dir / "labels" / target
            dst_images.mkdir(parents=True, exist_ok=True)
            dst_labels.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dst_images / image.name)
            label = labels_dir / f"{image.stem}.txt"
            text = label.read_text(encoding="utf-8") if label.exists() else ""
            (dst_labels / f"{image.stem}.txt").write_text(text, encoding="utf-8")
            if target != split:
                moved[f"{session}: {split}->{target}"] += 1

    missing = sorted(set(moves) - found_sessions)
    if missing:
        raise ValueError(f"Sesiones no encontradas: {missing}")
    out_yaml = out_dir / "data.yaml"
    out_yaml.write_text(
        yaml.safe_dump(
            {
                "path": out_dir.as_posix(),
                **{s: f"images/{s}" for s in SPLITS if (out_dir / "images" / s).is_dir()},
                "nc": len(names),
                "names": {i: n for i, n in enumerate(names)},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    report = audit_dataset(out_yaml)
    report["moved"] = dict(moved)
    report["dropped_duplicates"] = dropped
    (out_dir / "leakage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def remap_to_coco(
    data_yaml: str | Path,
    out_dir: str | Path,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Copia un dataset del proyecto con los índices de clase de COCO.

    Los pesos originales (COCO, 80 clases) no se pueden validar directo contra un
    ``data.yaml`` del proyecto porque sus índices no coinciden (0 = ``person`` en COCO,
    0 = ``auto`` aquí). Esta función reescribe las etiquetas a índices COCO
    (auto→2 ``car``, moto→3 ``motorcycle``, microbús→5 ``bus``, camión→7 ``truck``)
    y escribe un ``data.yaml`` de 80 clases. Así el modelo original y el ajustado se
    miden sobre **las mismas imágenes y cajas**; validar con
    ``classes=<coco_classes>`` limita las métricas a esas clases.
    """
    import yaml

    from ..core.config import DEFAULT_ALIASES

    data_yaml = Path(data_yaml)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = _dataset_names(data)
    alias_map = {k.lower(): v for k, v in (aliases or DEFAULT_ALIASES).items()}
    mapping: dict[int, int] = {}
    for index, name in enumerate(names):
        canonical = alias_map.get(name.strip().lower(), name.strip().lower())
        if canonical not in CANONICAL_TO_COCO:
            raise ValueError(f"La clase '{name}' no tiene equivalente en COCO")
        mapping[index] = CANONICAL_TO_COCO[canonical]

    root = _dataset_root(data_yaml, data)
    out_dir = Path(out_dir).resolve()
    images_copied = 0
    labels_written = 0
    for split in SPLITS:
        rel = data.get(split)
        if not rel:
            continue
        src_images = _split_dir(root, str(rel))
        if src_images is None:
            continue
        # Convención YOLO: .../images/<split> -> .../labels/<split> (último "images").
        parts = list(src_images.parts)
        if "images" not in parts:
            raise ValueError(f"{src_images}: se esperaba una carpeta 'images'")
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        src_labels = Path(*parts)
        dst_images = out_dir / "images" / split
        dst_labels = out_dir / "labels" / split
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)
        for image in sorted(p for p in src_images.iterdir() if p.is_file()):
            shutil.copy2(image, dst_images / image.name)
            images_copied += 1
            label = src_labels / f"{image.stem}.txt"
            lines: list[str] = []
            if label.exists():
                for raw_line in label.read_text(encoding="utf-8").splitlines():
                    parts = raw_line.split()
                    if not parts:
                        continue
                    cls = int(float(parts[0]))
                    if cls not in mapping:
                        raise ValueError(f"{label}: clase {cls} fuera de 'names'")
                    lines.append(" ".join([str(mapping[cls]), *parts[1:]]))
            (dst_labels / f"{image.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            labels_written += 1

    if images_copied == 0:
        raise ValueError(f"{data_yaml}: no se encontró ninguna carpeta de imágenes de train/val/test")
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(COCO_NAMES))
    out_yaml = out_dir / "data.yaml"
    out_yaml.write_text(
        f"path: {out_dir.as_posix()}\n"
        + "".join(f"{s}: images/{s}\n" for s in SPLITS if (out_dir / "images" / s).is_dir())
        + f"nc: {len(COCO_NAMES)}\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    coco_classes = sorted(set(mapping.values()))
    return {
        "data_yaml": str(out_yaml),
        "class_mapping": {names[i]: COCO_NAMES[c] for i, c in mapping.items()},
        "coco_classes": coco_classes,
        "images": images_copied,
        "labels": labels_written,
    }
