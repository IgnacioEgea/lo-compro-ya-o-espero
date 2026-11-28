"""Genera data/catalog.csv con los juegos de pago más populares (SteamSpy).

Uso: python scripts/build_catalog.py --size 500
Tarda ~1 minuto por página por el límite de SteamSpy.
"""
import argparse
from pathlib import Path

from compro_o_espero.catalog import build_catalog, save_catalog

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=500)
ap.add_argument("--pages", type=int, default=2)
ap.add_argument("--out", type=Path, default=Path("data/catalog.csv"))
args = ap.parse_args()

entries = build_catalog(args.size, args.pages)
save_catalog(entries, args.out)
print(f"{len(entries)} juegos guardados en {args.out}")
