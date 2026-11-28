"""Histórico de precios en formato común, venga de ITAD o del generador sintético.

Dos tablas:
- historial (`HISTORY_COLUMNS`): un registro por *cambio* de precio, igual que el
  "log of historical prices" de ITAD (los campos de `itad.PricePoint` + appid).
- juegos (`GAMES_COLUMNS`): appid, nombre, editora y fecha de lanzamiento. La fecha
  de lanzamiento puede faltar; entonces se usa el primer registro del historial.

Convención para pasar a días: el estado de un día es el que está en vigor al final
de ese día (23:59 UTC). Si hay varios cambios en el mismo día, gana el último.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .itad import PricePoint

HISTORY_COLUMNS = ["appid", "timestamp", "shop", "price", "regular", "cut", "currency"]
GAMES_COLUMNS = ["appid", "name", "publisher", "release_date"]


def points_to_frame(appid: int, points: Iterable[PricePoint]) -> pd.DataFrame:
    """Convierte la respuesta de `ITADClient.price_history` al formato común."""
    rows = [{"appid": appid, "timestamp": p.timestamp, "shop": p.shop, "price": p.price,
             "regular": p.regular, "cut": p.cut, "currency": p.currency} for p in points]
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def save_history(df: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[HISTORY_COLUMNS].to_csv(path, index=False)


def load_history(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(HISTORY_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en el historial: {sorted(missing)}")
    return df


def save_games(df: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[GAMES_COLUMNS].to_csv(path, index=False)


def load_games(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(GAMES_COLUMNS) - set(df.columns) - {"release_date"}
    if missing:
        raise ValueError(f"Faltan columnas en juegos: {sorted(missing)}")
    if "release_date" not in df:
        df["release_date"] = pd.NA
    df["publisher"] = df["publisher"].fillna("desconocida").astype(str)
    return df


def daily_states(history: pd.DataFrame, end: date) -> pd.DataFrame:
    """Expande el registro de cambios a una fila por juego y día (desde el primer
    registro de cada juego hasta `end`, ambos incluidos).

    Columnas: appid, date, price, regular, cut.
    """
    h = history.copy()
    h["date"] = pd.to_datetime(h["timestamp"], utc=True).dt.tz_convert(None).dt.normalize()
    h = h.sort_values(["appid", "date", "timestamp"]).drop_duplicates(["appid", "date"], keep="last")
    end_ts = pd.Timestamp(end)
    out = []
    for appid, g in h.groupby("appid", sort=True):
        g = g[g["date"] <= end_ts]
        if g.empty:
            continue
        idx = pd.date_range(g["date"].iloc[0], end_ts, freq="D")
        s = g.set_index("date")[["price", "regular", "cut"]].reindex(idx).ffill()
        s.index.name = "date"
        s = s.reset_index()
        s.insert(0, "appid", appid)
        out.append(s)
    if not out:
        return pd.DataFrame(columns=["appid", "date", "price", "regular", "cut"])
    df = pd.concat(out, ignore_index=True)
    df["cut"] = df["cut"].astype(np.int16)
    return df
