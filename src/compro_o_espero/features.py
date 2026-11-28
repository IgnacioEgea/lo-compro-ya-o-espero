"""Features y objetivos del modelo, una fila por (juego, día de decisión).

Regla de oro contra la fuga de datos: una feature del día t solo usa precios de
días <= t. La única excepción es el calendario de Valve (días hasta la próxima
rebaja), que se publica con meses de antelación y por tanto se conoce en t.
`tests/test_features.py` lo comprueba alterando el futuro y viendo que las
features no cambian.

Objetivos (ventana de `HORIZON` días: t+1 ... t+21):
- `y_drop`: ¿habrá un precio más bajo que el de hoy? Es la pregunta de la web:
  si es 1, compensa esperar.
- `y_best_cut`: mayor descuento (%) sobre el precio base dentro de la ventana; el
  "descuento esperado" se entrena solo con las filas en que y_drop = 1.
- `y_best_price` y `price_at_horizon`: para medir cuánto se ahorra siguiendo el
  consejo.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .history import daily_states
from .sales_calendar import SaleEvent, calendar_features, load_calendar

HORIZON = 21
SEASONAL = {"summer", "winter", "autumn", "spring"}
EVENT_TYPES = ["none", "summer", "winter", "autumn", "spring", "lunar_new_year",
               "halloween", "black_friday", "themed_fest", "next_fest", "unknown"]

GAME_FEATURES = [
    "on_sale", "cut", "regular", "price_vs_min", "regular_vs_first", "days_in_state",
    "age_days", "days_tracked", "days_since_sale", "sales_365", "frac_on_sale_365",
    "max_cut_365", "max_cut_ever", "last_sale_cut", "seasonal_rate", "in_last_big_sale",
]
PUBLISHER_FEATURES = ["pub_games", "pub_frac_on_sale_365", "pub_max_cut_365"]
CALENDAR_FEATURES = [
    "in_discount_event", "in_seasonal_sale", "seasonal_sale_day", "days_to_next_seasonal",
    "days_to_next_big", "days_to_next_discount_event", "days_since_last_seasonal",
    "seasonal_within_horizon", "event_within_horizon", "month",
    "active_event_type", "next_seasonal_type",
]
CATEGORICAL = ["active_event_type", "next_seasonal_type"]
FEATURES = GAME_FEATURES + PUBLISHER_FEATURES + CALENDAR_FEATURES
TARGETS = ["y_drop", "y_best_cut", "y_best_price", "price_at_horizon"]


def _rolling_count(x: np.ndarray, w: int) -> np.ndarray:
    """Suma de x en los últimos w días, hoy incluido."""
    cs = np.concatenate([[0], np.cumsum(x, dtype=float)])
    i = np.arange(1, len(x) + 1)
    return cs[i] - cs[np.maximum(i - w, 0)]


def _game_features(g: pd.DataFrame, release: pd.Timestamp | None,
                   seasonal_events: list[SaleEvent]) -> pd.DataFrame:
    cut = g["cut"].to_numpy(dtype=float)
    price = g["price"].to_numpy(dtype=float)
    regular = g["regular"].to_numpy(dtype=float)
    dates = g["date"].to_numpy()
    n = len(g)
    idx = np.arange(n)
    on = cut > 0
    start = on & ~np.concatenate([[False], on[:-1]])
    state_change = np.ones(n, dtype=bool)
    state_change[1:] = (price[1:] != price[:-1]) | (regular[1:] != regular[:-1])

    last_on = np.maximum.accumulate(np.where(on, idx, -1))
    last_change = np.maximum.accumulate(np.where(state_change, idx, 0))
    last_start = np.maximum.accumulate(np.where(start, idx, -1))
    first = pd.Timestamp(dates[0])
    release = release if release is not None and not pd.isna(release) else first
    window = np.minimum(idx + 1, 365)

    f = pd.DataFrame({
        "on_sale": on.astype(np.int8),
        "cut": cut,
        "regular": regular,
        "price_vs_min": price / np.minimum.accumulate(price),
        "regular_vs_first": regular / regular[0],
        "days_in_state": idx - last_change,
        "age_days": (pd.to_datetime(dates) - release).days.to_numpy(),
        "days_tracked": idx,
        "days_since_sale": np.where(last_on >= 0, idx - last_on, np.nan),
        "sales_365": _rolling_count(start, 365),
        "frac_on_sale_365": _rolling_count(on, 365) / window,
        "max_cut_365": pd.Series(cut).rolling(365, min_periods=1).max().to_numpy(),
        "max_cut_ever": np.maximum.accumulate(cut),
        "last_sale_cut": np.where(last_start >= 0, cut[np.maximum(last_start, 0)], np.nan),
    })

    # Participación en rebajas de temporada ya terminadas (desde que hay datos).
    seasonal_rate = np.full(n, np.nan)
    in_last_big = np.full(n, np.nan)
    ends, joined, big = [], [], []
    for e in seasonal_events:
        a, b = (pd.Timestamp(e.start) - first).days, (pd.Timestamp(e.end) - first).days
        if a < 0 or b >= n:
            continue
        ends.append(b)
        joined.append(float(on[a:b + 1].any()))
        big.append(e.event_type in {"summer", "winter"})
    if ends:
        ends, joined, big = np.array(ends), np.array(joined), np.array(big)
        # Evento k cuenta desde el día siguiente a su fin.
        k = np.searchsorted(ends, idx, side="left")  # nº de eventos con fin < idx
        cum = np.concatenate([[0], np.cumsum(joined)])
        seasonal_rate = np.where(k > 0, cum[k] / np.maximum(k, 1), np.nan)
        big_pos = np.flatnonzero(big)
        if len(big_pos):
            kb = np.searchsorted(ends[big_pos], idx, side="left")
            in_last_big = np.where(kb > 0, joined[big_pos][np.maximum(kb - 1, 0)], np.nan)
    f["seasonal_rate"] = seasonal_rate
    f["in_last_big_sale"] = in_last_big

    # Objetivos: ventana t+1 ... t+HORIZON.
    y = {k: np.full(n, np.nan) for k in TARGETS}
    if n > HORIZON:
        wp = sliding_window_view(price[1:], HORIZON)   # fila i -> días i+1..i+H
        wc = sliding_window_view(cut[1:], HORIZON)
        m = len(wp)
        best = wp.min(axis=1)
        y["y_best_price"][:m] = best
        y["y_drop"][:m] = (best < price[:m] - 0.005).astype(float)
        y["y_best_cut"][:m] = wc.max(axis=1)
        y["price_at_horizon"][:m] = price[HORIZON:HORIZON + m]
    for k, v in y.items():
        f[k] = v
    return f


def _calendar_table(dates: pd.DatetimeIndex, events: list[SaleEvent]) -> pd.DataFrame:
    rows = []
    for d in dates:
        c = calendar_features(d.date(), events)
        nxt_disc = c["days_to_next_discount_event"]
        nxt_seas = c["days_to_next_seasonal"]
        rows.append({
            "date": d,
            "in_discount_event": int(c["in_discount_event"]),
            "in_seasonal_sale": int(c["in_seasonal_sale"]),
            "seasonal_sale_day": c["seasonal_sale_day"],
            "days_to_next_seasonal": nxt_seas,
            "days_to_next_big": c["days_to_next_big"],
            "days_to_next_discount_event": nxt_disc,
            "days_since_last_seasonal": c["days_since_last_seasonal"],
            "seasonal_within_horizon": int(nxt_seas is not None and nxt_seas <= HORIZON),
            "event_within_horizon": int(nxt_disc is not None and nxt_disc <= HORIZON),
            "month": d.month,
            "active_event_type": EVENT_TYPES.index(c["active_event_type"]),
            "next_seasonal_type": EVENT_TYPES.index(c["next_seasonal_type"]),
        })
    df = pd.DataFrame(rows)
    return df.astype({k: float for k in df.columns if k != "date"})


def _publisher_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Comportamiento de los *otros* juegos de la misma editora hasta el día t
    (se excluye el propio juego para que no se cuele su propia historia dos veces)."""
    key = [panel["publisher"], panel["date"]]
    n = panel.groupby(key)["appid"].transform("size")
    s_frac = panel.groupby(key)["frac_on_sale_365"].transform("sum")
    s_cut = panel.groupby(key)["max_cut_365"].transform("sum")
    others = (n - 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({
            "pub_games": others,
            "pub_frac_on_sale_365": np.where(others > 0, (s_frac - panel["frac_on_sale_365"]) / others, np.nan),
            "pub_max_cut_365": np.where(others > 0, (s_cut - panel["max_cut_365"]) / others, np.nan),
        }, index=panel.index)


def build_dataset(history: pd.DataFrame, games: pd.DataFrame, end: date,
                  events: list[SaleEvent] | None = None, stride: int = 3) -> pd.DataFrame:
    """Tabla de modelado. `stride` toma un día de cada N por juego (días
    consecutivos son casi idénticos y solo inflarían el tamaño)."""
    events = events if events is not None else load_calendar()
    seasonal = sorted((e for e in events if e.event_type in SEASONAL), key=lambda e: e.end)
    daily = daily_states(history, end)
    meta = games.set_index("appid")
    release = pd.to_datetime(meta["release_date"], errors="coerce")

    parts = []
    for appid, g in daily.groupby("appid", sort=True):
        g = g.reset_index(drop=True)
        f = _game_features(g, release.get(appid), seasonal)
        f.insert(0, "date", g["date"].to_numpy())
        f.insert(0, "appid", appid)
        f["price"] = g["price"].to_numpy()
        parts.append(f)
    panel = pd.concat(parts, ignore_index=True)
    panel["publisher"] = panel["appid"].map(meta["publisher"]).fillna("desconocida")
    panel = panel.join(_publisher_features(panel))

    cal = _calendar_table(pd.DatetimeIndex(sorted(panel["date"].unique())), events)
    panel = panel.merge(cal, on="date", how="left")

    if stride > 1:
        day = (panel["date"] - pd.Timestamp("2000-01-01")).dt.days
        panel = panel[(day + panel["appid"]) % stride == 0]
    return panel.sort_values(["date", "appid"]).reset_index(drop=True)
