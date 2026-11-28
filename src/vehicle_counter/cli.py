"""Interfaz de línea de comandos del proyecto de conteo de vehículos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .core.config import AppConfig, load_config, save_config
from .core.counter import DOWN, UP
from .dataset.dataset import (
    SPLITS,
    assign_splits,
    extract_frames,
    leakage_report,
    materialize_dataset,
    read_manifest,
    reassign_sessions,
    remap_to_coco,
    split_by_session,
    validate_labels,
)
from .experiments.evaluate import (
    evaluate_summary,
    load_manual_csv,
    write_evaluation,
    write_manual_template,
)
from .experiments.finetune import benchmark_latency, frames_from_video, train_yolo, validate_yolo
from .video.pipeline import probe_video, render_preview, run_pipeline
from .experiments.report import (
    make_contact_sheet,
    plot_counts,
    plot_evaluation,
    write_comparison_table,
)
from .dataset.synthetic import SyntheticDetector, write_synthetic_demo

DEFAULT_CONFIG = "configs/demo_vehicles.yaml"
DEFAULT_VIDEO = "data/external_videos/vehicles.mp4"


def _config_from_args(args: argparse.Namespace) -> AppConfig:
    config = load_config(args.config)
    if getattr(args, "weights", None):
        config.model.weights = args.weights
    if getattr(args, "imgsz", None):
        config.model.imgsz = int(args.imgsz)
    if getattr(args, "conf", None) is not None:
        config.model.conf = float(args.conf)
    if getattr(args, "iou", None) is not None:
        config.model.iou = float(args.iou)
    if getattr(args, "device", None):
        config.model.device = args.device
    if getattr(args, "tracker", None):
        config.model.tracker = args.tracker
    if getattr(args, "width", None):
        config.video.process_width = int(args.width)
    if getattr(args, "start_s", None) is not None:
        config.video.start_s = float(args.start_s)
    if getattr(args, "duration_s", None) is not None:
        config.video.duration_s = float(args.duration_s)
    if getattr(args, "max_frames", None) is not None:
        config.video.max_frames = int(args.max_frames)
    if getattr(args, "stride", None):
        config.video.stride = max(1, int(args.stride))
    if getattr(args, "out", None):
        config.output.dir = str(args.out)
    if getattr(args, "line_y", None) is not None:
        y = float(args.line_y)
        if not 0.0 <= y <= 1.0:
            raise SystemExit("--line-y debe estar entre 0 y 1")
        for line in config.lines:
            line.p1 = (line.p1[0], y)
            line.p2 = (line.p2[0], y)
    if getattr(args, "no_video", False):
        config.output.save_video = False
    if getattr(args, "no_crops", False):
        config.output.save_crops = False
    return config


def cmd_count(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    video = Path(args.video)
    result = run_pipeline(video, config, out_dir=config.output.dir)
    print(json.dumps(result.summary["totals_by_class"], ensure_ascii=False))
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    out = render_preview(args.video, config, args.out, time_s=args.time)
    print(f"Vista previa guardada en {out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    summary = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    manual = load_manual_csv(args.manual)
    result = evaluate_summary(summary, manual)
    out_dir = Path(args.out)
    json_path, md_path = write_evaluation(result, out_dir)
    plot_evaluation(result, out_dir / "evaluation.png")
    print(f"Evaluación: {json_path}")
    print(f"Reporte:    {md_path}")
    print(
        "Error total: %.2f %%  (automático=%d, manual=%d)"
        % (result["overall"]["pct_error"], result["overall"]["pred"], result["overall"]["manual"])
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    meta = train_yolo(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        augment=not args.no_augment,
        verbose=True,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    rows = []
    results: dict[str, Any] = {"models": [], "video": args.video, "data": args.data}
    frames = None
    if args.video and Path(args.video).exists():
        frames = frames_from_video(
            args.video, count=args.frames, width=args.width, start_s=args.start_s
        )
        results["benchmark_frames"] = len(frames)
    elif args.video:
        print(f"Aviso: no existe el video {args.video}; se omite la latencia")

    train_times: dict[str, float] = {}
    if args.train_meta and Path(args.train_meta).exists():
        meta = json.loads(Path(args.train_meta).read_text(encoding="utf-8"))
        if isinstance(meta, dict):
            train_times = {
                str(k): float(v) for k, v in meta.items() if isinstance(v, (int, float))
            }

    for weights in args.weights:
        entry: dict[str, Any] = {"weights": weights}
        metrics = None
        if args.data:
            try:
                metrics = validate_yolo(
                    weights,
                    args.data,
                    split=args.split,
                    imgsz=args.imgsz,
                    device=args.device,
                    classes=args.classes,
                )
                entry.update(metrics)
            except Exception as exc:  # dataset no local / descarga / formato
                print(f"Aviso: no se pudo validar con {args.data}: {exc}")
        if frames is not None:
            entry.update(
                benchmark_latency(
                    weights,
                    frames,
                    imgsz=args.latency_imgsz,
                    device=args.device,
                    warmup=args.warmup,
                )
            )
        results["models"].append(entry)

        row = {
            "Modelo": model_label(weights),
            f"mAP@50 {args.split}": entry.get("map50"),
            f"mAP@50-95 {args.split}": entry.get("map50_95"),
            "Precisión": entry.get("precision"),
            "Recall": entry.get("recall"),
            "Tiempo entreno (s)": train_times.get(model_label(weights), training_time_s(weights)),
            "Latencia (ms/cuadro)": entry.get("latency_ms_mean"),
            "FPS": entry.get("fps"),
            "Notas": args.notes or "",
        }
        rows.append(row)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv_path = write_comparison_table(rows, out_dir / "comparison.md", out_dir / "comparison.csv")
    (out_dir / "benchmark.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Tabla: {md}")
    print(f"CSV:   {csv_path}")
    for row in rows:
        print(row)
    return 0


def model_label(weights: str | Path) -> str:
    """Nombre legible: ``runs/detect/ajustado_n/weights/best.pt`` -> ``ajustado_n``."""
    path = Path(weights)
    if path.stem in ("best", "last") and path.parent.name == "weights":
        return path.parent.parent.name
    return path.stem


def training_time_s(weights: str | Path) -> float | None:
    """Lee ``wall_time_s`` de ``training_meta.json`` junto a los pesos, si existe."""
    path = Path(weights)
    meta = path.parent.parent / "training_meta.json" if path.parent.name == "weights" else None
    if meta is None or not meta.exists():
        return None
    try:
        value = json.loads(meta.read_text(encoding="utf-8")).get("wall_time_s")
        return float(value) if value is not None else None
    except (ValueError, OSError):
        return None


def cmd_extract(args: argparse.Namespace) -> int:
    rows = extract_frames(
        args.video,
        args.out,
        session=args.session,
        every_s=args.every_s,
        max_frames=args.max_frames,
        width=args.width,
        start_s=args.start_s,
    )
    print(f"Extraídos {len(rows)} cuadros en {Path(args.out) / 'images'}")
    print(f"Manifiesto: {Path(args.out) / 'frames.csv'}")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    rows = read_manifest(args.manifest)
    sessions = sorted({str(row["session"]) for row in rows})
    session_split = split_by_session(
        sessions, train=args.train, val=args.val, test=args.test, seed=args.seed
    )
    assigned = assign_splits(rows, session_split)
    classes = tuple(c.strip() for c in args.classes.split(",") if c.strip())
    data_yaml = materialize_dataset(
        assigned, args.out, class_names=classes, labels_src=args.labels_src
    )
    report = leakage_report(assigned, session_split, check_hashes=not args.no_hash_check)
    (Path(args.out) / "leakage_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"data.yaml: {data_yaml}")
    print("Fuga de datos:", "NINGUNA" if report["ok"] else "REVISAR")
    return 0 if report["ok"] else 2


def cmd_remap_coco(args: argparse.Namespace) -> int:
    info = remap_to_coco(args.data, args.out)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    classes = " ".join(str(c) for c in info["coco_classes"])
    print("\nValida el modelo ORIGINAL (COCO) sobre las mismas imágenes con:")
    print(f"  python -m vehicle_counter benchmark --weights models/yolo26n.pt models/yolo26s.pt "
          f"--data {info['data_yaml']} --classes {classes} --split test")
    return 0


def cmd_reassign(args: argparse.Namespace) -> int:
    moves = {}
    for item in args.move:
        session, sep, split = item.partition("=")
        if not sep:
            raise SystemExit(f"--move espera SESION=SPLIT, recibí '{item}'")
        moves[session] = split
    report = reassign_sessions(args.data, args.out, moves, dedupe_eval=not args.keep_duplicates)
    summary = {k: report[k] for k in ("sessions", "moved", "dropped_duplicates", "counts", "session_overlaps", "cross_split_duplicate_count", "ok")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nDataset listo en {Path(args.out).resolve() / 'data.yaml'}")
    if report["cross_split_duplicate_count"]:
        print("Revisa a ojo los pares parecidos de leakage_report.json (el hash puede dar falsos positivos).")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    report = validate_labels(args.labels, args.nc)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 2


def cmd_synthetic(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    demo = write_synthetic_demo(
        out_dir,
        duration_s=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
        seed=args.seed,
        line_y=args.line_y,
    )
    config = load_config(args.config)
    config.video.process_width = args.width
    config.video.start_s = 0.0
    config.video.duration_s = None
    config.video.max_frames = None
    config.output.dir = str(out_dir / "run")
    config.output.save_crops = True
    for line in config.lines:
        line.p1 = (line.p1[0], args.line_y)
        line.p2 = (line.p2[0], args.line_y)

    detector = SyntheticDetector(demo["scene"])
    result = run_pipeline(demo["video"], config, detector=detector, out_dir=config.output.dir)
    manual = load_manual_csv(demo["manual_count"])
    evaluation = evaluate_summary(result.summary, manual)
    json_path, md_path = write_evaluation(evaluation, out_dir / "evaluation")
    plot_evaluation(evaluation, out_dir / "evaluation" / "evaluation.png")
    plot_counts(result.summary["totals_by_class"], out_dir / "evaluation" / "counts.png")

    expected = demo["totals"]
    actual = result.summary["totals_by_class"]
    verification = {
        "expected": expected,
        "actual": actual,
        "match": expected == actual,
        "evaluation": evaluation,
        "summary": str(result.summary_path),
        "video": str(result.output_video),
    }
    (out_dir / "verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(verification, indent=2, ensure_ascii=False))
    print(f"Evaluación: {json_path}")
    print(f"Video: {result.output_video}")
    return 0 if verification["match"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_counts(summary["totals_by_class"], out_dir / "counts.png")
    if (out_dir / "evaluation.json").exists():
        plot_evaluation(
            json.loads((out_dir / "evaluation.json").read_text(encoding="utf-8")),
            out_dir / "evaluation.png",
        )
    crops = sorted((Path(args.summary).parent / "crossings").glob("*.jpg"))[:12]
    if crops:
        make_contact_sheet(
            crops,
            out_dir / "crossings_sheet.jpg",
            cols=3,
            thumb_width=360,
            captions=[c.name for c in crops],
            title="Cruces detectados",
        )
    print(f"Reportes en {out_dir}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(json.dumps(config.to_dict(), indent=2, ensure_ascii=False))
    if args.video and Path(args.video).exists():
        info = probe_video(args.video)
        print(
            f"\nVideo: {info.width}x{info.height} @ {info.fps:.2f} fps, "
            f"{info.frame_count} cuadros, {info.duration_s:.2f} s"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vehicle-counter",
        description="Conteo de autos, motos y microbuses que cruzan una línea en video.",
    )
    parser.add_argument("--version", action="version", version="vehicle-counter 1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default=DEFAULT_CONFIG, help="YAML de configuración")
        p.add_argument("--out", default=None, help="directorio de salida")

    # count
    p = sub.add_parser("count", help="procesa un video y cuenta vehículos")
    add_common(p)
    p.add_argument("--video", default=DEFAULT_VIDEO)
    p.add_argument("--weights")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--conf", type=float)
    p.add_argument("--iou", type=float)
    p.add_argument("--device")
    p.add_argument("--tracker")
    p.add_argument("--width", type=int, help="ancho de procesamiento")
    p.add_argument("--line-y", type=float, help="posición vertical de la línea (0-1)")
    p.add_argument("--start-s", type=float)
    p.add_argument("--duration-s", type=float)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--stride", type=int)
    p.add_argument("--no-video", action="store_true", help="no escribir el video anotado")
    p.add_argument("--no-crops", action="store_true", help="no guardar recortes de cruces")
    p.set_defaults(func=cmd_count)

    # preview
    p = sub.add_parser("preview", help="guarda un cuadro con la línea dibujada")
    add_common(p)
    p.add_argument("--video", default=DEFAULT_VIDEO)
    p.add_argument("--time", type=float, default=None, help="segundo del cuadro")
    p.add_argument("--line-y", type=float)
    p.add_argument("--width", type=int)
    p.set_defaults(func=cmd_preview, out="outputs/preview.jpg")

    # evaluate
    p = sub.add_parser("evaluate", help="compara conteo automático vs. manual")
    p.add_argument("--pred", required=True, help="summary.json del conteo")
    p.add_argument("--manual", required=True, help="CSV con class,count")
    p.add_argument("--out", default="outputs/evaluation")
    p.set_defaults(func=cmd_evaluate)

    # train
    p = sub.add_parser("train", help="entrena/ajusta un modelo YOLO")
    p.add_argument("--data", required=True, help="data.yaml del dataset")
    p.add_argument("--weights", default="models/yolo26n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--name", default="conteo_vehiculos")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-augment", action="store_true", help="desactiva aumento de datos")
    p.set_defaults(func=cmd_train)

    # benchmark
    p = sub.add_parser("benchmark", help="compara modelos: mAP y velocidad")
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--data", default=None, help="data.yaml para calcular mAP")
    p.add_argument("--video", default=DEFAULT_VIDEO, help="video para medir latencia")
    p.add_argument("--split", default="val", choices=list(SPLITS))
    p.add_argument("--classes", nargs="+", type=int, default=None,
                   help="IDs de clase COCO para limitar mAP (p. ej. 2 3 5 7)")
    p.add_argument("--imgsz", type=int, default=640, help="tamaño para validar mAP")
    p.add_argument("--latency-imgsz", type=int, default=960, help="tamaño para medir latencia")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="outputs/reports")
    p.add_argument("--train-meta", default=None, help="JSON modelo→segundos de entrenamiento")
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_benchmark)

    # extract
    p = sub.add_parser("extract", help="extrae cuadros de un video para etiquetar")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--session", default="sesion1")
    p.add_argument("--every-s", type=float, default=1.0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--start-s", type=float, default=0.0)
    p.set_defaults(func=cmd_extract)

    # split
    p = sub.add_parser("split", help="divide por sesión y arma el dataset YOLO")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--labels-src", default=None)
    p.add_argument("--classes", default="auto,moto,microbús")
    p.add_argument("--train", type=float, default=0.70)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-hash-check", action="store_true")
    p.set_defaults(func=cmd_split)

    # audit
    p = sub.add_parser("audit", help="valida etiquetas YOLO")
    p.add_argument("--labels", required=True)
    p.add_argument("--nc", type=int, default=3)
    p.set_defaults(func=cmd_audit)

    # remap-coco
    p = sub.add_parser("remap-coco", help="copia el dataset con índices COCO para validar el modelo original")
    p.add_argument("--data", required=True, help="data.yaml del dataset propio")
    p.add_argument("--out", required=True, help="carpeta del dataset remapeado")
    p.set_defaults(func=cmd_remap_coco)

    # reassign
    p = sub.add_parser("reassign", help="copia un dataset dividido moviendo sesiones completas de split")
    p.add_argument("--data", required=True, help="data.yaml (salida de split o export de Roboflow)")
    p.add_argument("--out", required=True, help="carpeta nueva (vacía) del dataset corregido")
    p.add_argument("--move", nargs="+", required=True, metavar="SESION=SPLIT", help="p. ej. Demo=test")
    p.add_argument("--keep-duplicates", action="store_true", help="conserva copias aumentadas en val/test")
    p.set_defaults(func=cmd_reassign)

    # synthetic
    p = sub.add_parser("synthetic", help="demo sin GPU con verdad conocida")
    add_common(p)
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--line-y", type=float, default=0.62)
    p.set_defaults(func=cmd_synthetic, out="outputs/synthetic")

    # report
    p = sub.add_parser("report", help="genera gráficas y hoja de contactos")
    p.add_argument("--summary", required=True)
    p.add_argument("--out", default="outputs/reports")
    p.set_defaults(func=cmd_report)

    # info
    p = sub.add_parser("info", help="muestra la configuración y datos del video")
    add_common(p)
    p.add_argument("--video", default=DEFAULT_VIDEO)
    p.set_defaults(func=cmd_info)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
