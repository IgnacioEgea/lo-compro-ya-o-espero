"""Entrena y evalúa el modelo a partir de un histórico en formato común.

Uso:
    python scripts/train_model.py                                   # sintético
    python scripts/train_model.py --data-dir data/itad --label real # ITAD

Escribe reports/metricas_<label>.json, reports/informe_<label>.md y
models/predictor_<label>.joblib.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import joblib

from compro_o_espero.features import build_dataset
from compro_o_espero.history import load_games, load_history
from compro_o_espero.model import train_and_evaluate
from compro_o_espero.report import to_markdown

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
ap.add_argument("--label", choices=["sintetico", "real"], default="sintetico")
ap.add_argument("--end", type=date.fromisoformat, default=None,
                help="último día con datos (por defecto, el último del historial)")
ap.add_argument("--train-end", type=date.fromisoformat, default=date(2022, 12, 31))
ap.add_argument("--valid-end", type=date.fromisoformat, default=date(2023, 12, 31))
ap.add_argument("--wait-cost", type=float, default=0.05)
args = ap.parse_args()

history = load_history(args.data_dir / "history.csv")
games = load_games(args.data_dir / "games.csv")
end = args.end or date.fromisoformat(str(history["timestamp"].max())[:10])
print(f"Construyendo features hasta {end}...")
df = build_dataset(history, games, end)
print(f"{len(df):,} filas, {df['appid'].nunique()} juegos. Entrenando...")

label = "sintético" if args.label == "sintetico" else "real"
predictor, report = train_and_evaluate(df, args.train_end, args.valid_end,
                                       data_label=label, wait_cost=args.wait_cost)
Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path(f"reports/metricas_{args.label}.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
Path(f"reports/informe_{args.label}.md").write_text(to_markdown(report), encoding="utf-8")
joblib.dump(predictor, f"models/predictor_{args.label}.joblib")

m = report["clasificacion_test"]
print(f"ROC AUC test: modelo {m['gbm_calibrado']['roc_auc']:.3f} | "
      f"calendario {m['calendario']['roc_auc']:.3f} | Brier {m['gbm_calibrado']['brier']:.3f}")
print(f"Informe: reports/informe_{args.label}.md")
