"""Genera un histórico de precios SINTÉTICO con el mismo esquema que el de ITAD.

Uso: python scripts/make_synthetic_history.py [--games 300] [--seed 7]
Escribe data/synthetic/{history,games,truth}.csv
"""
import argparse
from datetime import date
from pathlib import Path

from compro_o_espero import synthetic
from compro_o_espero.history import save_games, save_history

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=300)
ap.add_argument("--publishers", type=int, default=60)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 27))
ap.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
args = ap.parse_args()

hist, games, truth = synthetic.generate(args.games, args.publishers, args.seed, args.end)
save_history(hist, args.out_dir / "history.csv")
save_games(games, args.out_dir / "games.csv")
truth.to_csv(args.out_dir / "truth.csv", index=False)
print(f"{len(games)} juegos, {len(hist)} cambios de precio -> {args.out_dir}/")
