"""Crea la plantilla CSV para el conteo manual (experimento 4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vehicle_counter.experiments.evaluate import write_manual_template  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="outputs/demo/manual_count.csv")
    parser.add_argument("--classes", default="auto,moto,microbús,camión")
    parser.add_argument("--force", action="store_true", help="sobrescribe si ya existe")
    args = parser.parse_args(argv)

    out = Path(args.out)
    if args.force and out.exists():
        out.unlink()
    classes = tuple(c.strip() for c in args.classes.split(",") if c.strip())
    path = write_manual_template(out, classes)
    print(f"Plantilla de conteo manual: {path}")
    print("Abre el CSV, cuenta los vehículos en el video y escribe el número en 'count'.")
    print("Luego ejecuta:")
    print(f"  python -m vehicle_counter evaluate --pred outputs/demo/summary.json --manual {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
