"""Descarga el histórico real de ITAD para el catálogo, en el formato que usa el modelo.

Uso: python scripts/fetch_itad_history.py [--limit 50]
Necesita ITAD_API_KEY en .env y data/catalog.csv (scripts/build_catalog.py).
Escribe data/itad/{history,games}.csv. Después:
    python scripts/train_model.py --data-dir data/itad --label real
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

from compro_o_espero.history import GAMES_COLUMNS, points_to_frame, save_games, save_history
from compro_o_espero.itad import ITADClient

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
ap.add_argument("--out-dir", type=Path, default=Path("data/itad"))
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

with args.catalog.open(encoding="utf-8") as f:
    catalog = list(csv.DictReader(f))[: args.limit]

client = ITADClient()
frames, games = [], []
for i, row in enumerate(catalog, 1):
    appid = int(row["appid"])
    game = client.lookup_steam_appid(appid)
    if not game:
        print(f"[{i}/{len(catalog)}] {appid}: no está en ITAD")
        continue
    df = points_to_frame(appid, client.price_history(game["id"]))
    if df.empty:
        continue
    frames.append(df)
    # La fecha de lanzamiento no viene en el catálogo; si falta, el modelo usa el
    # primer registro del historial como aproximación.
    games.append({"appid": appid, "name": row["name"], "publisher": row["publisher"],
                  "release_date": None})
    print(f"[{i}/{len(catalog)}] {row['name']}: {len(df)} cambios de precio")

save_history(pd.concat(frames, ignore_index=True), args.out_dir / "history.csv")
save_games(pd.DataFrame(games, columns=GAMES_COLUMNS), args.out_dir / "games.csv")
print(f"{len(games)} juegos guardados en {args.out_dir}/")
