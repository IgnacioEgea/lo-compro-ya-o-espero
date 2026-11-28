"""Guarda una foto del precio actual en Steam (EUR) de todo el catálogo.

Uso: python scripts/collect_steam_prices.py
Escribe data/steam_prices/AAAA-MM-DD.csv (un fichero por día; si se repite el día, se sobrescribe).
"""
import argparse
import csv
from dataclasses import asdict, fields
from datetime import date
from pathlib import Path

from compro_o_espero.catalog import load_appids
from compro_o_espero.steam import SteamPrice, SteamStore

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
ap.add_argument("--out-dir", type=Path, default=Path("data/steam_prices"))
args = ap.parse_args()

prices = SteamStore().current_prices(load_appids(args.catalog))
args.out_dir.mkdir(parents=True, exist_ok=True)
out = args.out_dir / f"{date.today().isoformat()}.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(SteamPrice)])
    w.writeheader()
    w.writerows(asdict(p) for p in prices)
ok = sum(not p.is_free_or_unavailable for p in prices)
print(f"{ok}/{len(prices)} precios guardados en {out}")
