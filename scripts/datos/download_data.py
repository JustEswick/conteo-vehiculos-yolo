"""Descarga el video de ejemplo (autopista, cámara fija) para el demo.

Fuente: Roboflow / Supervision, video de ejemplo "vehicles.mp4".
Se usa solo como material de demostración; para el proyecto final graba tu
propio video desde casa.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

URL = "https://media.roboflow.com/supervision/video-examples/vehicles.mp4"
DEST = Path("data/external_videos/vehicles.mp4")
UA = {"User-Agent": "vehicle-counter-edu/1.0 (educational project)"}


def download(dest: Path = DEST, force: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        print(f"Ya existe {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {URL} -> {dest}")
    request = urllib.request.Request(URL, headers=UA)
    with urllib.request.urlopen(request, timeout=180) as response, dest.open("wb") as fh:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    size = dest.stat().st_size
    if size < 100_000:
        raise RuntimeError("La descarga parece incompleta")
    print(f"Listo: {dest} ({size / 1e6:.1f} MB)")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=str(DEST))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        download(Path(args.dest), force=args.force)
    except Exception as exc:  # pragma: no cover - depende de red
        print(f"Error al descargar: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
