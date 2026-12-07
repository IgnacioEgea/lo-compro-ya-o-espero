"""Datos SINTÉTICOS de uso de la web y de veredictos, para construir y probar el panel
antes de que la web tenga visitas reales. Nada de esto describe tráfico real.

- `events(...)`: visitas con su comportamiento (buscar, ver veredicto, ir a Steam,
  usar funciones), con crecimiento, fines de semana y un pico de lanzamiento.
- `verdicts_and_prices(...)`: un catálogo de juegos cuyos precios bajan cuando entran
  en eventos reales del calendario de Steam, y un "modelo" que conoce esas tasas de
  participación. A partir de `drift_from` los juegos participan menos de lo que el
  modelo cree: así el panel tiene una deriva real que detectar.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .analytics import visitor_id
from .sales_calendar import load_calendar

FEATURES = ["grafico_precio", "explicacion_modelo", "calendario_rebajas", "compartir",
            "cambiar_coste_espera", "como_funciona"]
FEATURE_P = [0.38, 0.22, 0.12, 0.05, 0.08, 0.10]
REFERRERS = ["directo", "google.com", "reddit.com", "linkedin.com", "x.com", "forocoches.com"]
REFERRER_P = [0.40, 0.25, 0.15, 0.10, 0.05, 0.05]


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(i) for i in range((end - start).days + 1)]


def events(start: date = date(2026, 9, 28), end: date = date(2026, 12, 6), seed: int = 3,
           launch: date = date(2026, 10, 14), n_games: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    popularity = rng.zipf(1.6, n_games).astype(float)
    popularity /= popularity.sum()
    appids = 100_000 + np.arange(n_games) * 10
    rows = []
    for i, d in enumerate(_days(start, end)):
        salt = f"sal-{d}-{rng.integers(1 << 30)}"      # se rota cada día
        base = 25 + 1.2 * i                               # crecimiento suave
        base *= 1.25 if d.weekday() >= 5 else 1.0
        if 0 <= (d - launch).days < 4:                    # post de lanzamiento
            base *= [6, 3, 1.8, 1.3][(d - launch).days]
        for v in range(rng.poisson(base)):
            ip, ua = f"10.{v % 250}.{i}.{rng.integers(255)}", f"ua{rng.integers(6)}"
            vis = visitor_id(ip, ua, salt)
            device = rng.choice(["mobile", "desktop", "tablet"], p=[0.55, 0.40, 0.05])
            ref = rng.choice(REFERRERS, p=REFERRER_P)
            country = rng.choice(["ES", "MX", "AR", "CO", "CL", "US"], p=[.62, .12, .08, .07, .05, .06])
            n_sess = 1 + rng.binomial(2, 0.12)
            t = pd.Timestamp(d, tz="Europe/Madrid") + pd.Timedelta(hours=float(rng.uniform(8, 23.5)))
            for _ in range(n_sess):
                rows += _session(rng, t, vis, device, ref, country, appids, popularity)
                t += pd.Timedelta(minutes=float(rng.uniform(45, 240)))
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df[df["ts"] < pd.Timestamp(end + timedelta(1), tz="Europe/Madrid")]
    df["ts"] = df["ts"].dt.tz_convert("UTC")
    return df.sort_values("ts").reset_index(drop=True)


def _session(rng, t, vis, device, ref, country, appids, popularity) -> list[dict]:
    common = {"visitor": vis, "device": device, "referrer": None if ref == "directo" else ref,
              "country": country}
    out = [{**common, "ts": t, "name": "page_view", "path": "/", "appid": None, "props": {}}]
    engaged = rng.random() < (0.62 if device == "desktop" else 0.52)
    if not engaged:
        return out
    for _ in range(rng.geometric(0.55)):
        t += pd.Timedelta(seconds=float(rng.gamma(2, 12)))
        found = rng.random() > 0.08
        out.append({**common, "ts": t, "name": "search", "path": "/", "appid": None,
                    "props": {"q_len": int(rng.integers(3, 25)), "results": int(rng.integers(1, 8)) if found else 0}})
        if not found or rng.random() < 0.12:
            continue
        app = int(rng.choice(appids, p=popularity))
        verdict = "espera" if rng.random() < 0.41 else "compra ya"
        t += pd.Timedelta(seconds=float(rng.gamma(2, 3)))
        out.append({**common, "ts": t, "name": "page_view", "path": f"/juego/{app}", "appid": app, "props": {}})
        out.append({**common, "ts": t, "name": "verdict_view", "path": f"/juego/{app}", "appid": app,
                    "props": {"verdict": verdict, "source": "search"}})
        for f, p in zip(FEATURES, FEATURE_P):
            if rng.random() < p:
                t += pd.Timedelta(seconds=float(rng.gamma(2, 15)))
                out.append({**common, "ts": t, "name": "feature_use", "path": f"/juego/{app}", "appid": app,
                            "props": {"feature": f}})
        if rng.random() < (0.34 if verdict == "compra ya" else 0.09):
            t += pd.Timedelta(seconds=float(rng.gamma(2, 10)))
            out.append({**common, "ts": t, "name": "steam_click", "path": f"/juego/{app}", "appid": app,
                        "props": {"verdict": verdict}})
    return out


# --- Veredictos y precios ---------------------------------------------------

HORIZON = 21


def _participation(rng, n):
    """Probabilidad de que cada juego entre en cada tipo de evento con descuento."""
    return {
        "seasonal": rng.beta(4, 2, n),          # verano/invierno/otoño/primavera
        "other": rng.beta(1.2, 5, n),           # halloween, black friday, festivales
        "deal": rng.uniform(0.002, 0.012, n),   # oferta suelta, por día
    }


def _model_prob(d: date, g: int, rates, events) -> float:
    """Lo que "cree" el modelo: prob. de que alguna rebaja empiece en t+1..t+21."""
    stay = (1 - rates["deal"][g]) ** HORIZON
    for e in events:
        if d < e.start <= d + timedelta(HORIZON) and e.has_discounts:
            q = rates["seasonal"][g] if e.is_seasonal else rates["other"][g]
            stay *= 1 - q
    return 1 - stay


def verdicts_and_prices(start: date = date(2026, 9, 1), end: date = date(2026, 12, 6),
                        n_games: int = 150, seed: int = 11, drift_from: date | None = date(2026, 10, 13),
                        drift_factor: float = 0.45, reference_from: date = date(2025, 9, 1),
                        wait_cost: float = 0.05):
    """Devuelve (verdicts, prices, reference). `reference` son los veredictos del año
    anterior a `start` (lo que sería el test offline); los precios cubren ambos."""
    rng = np.random.default_rng(seed)
    cal = [e for e in load_calendar() if e.has_discounts]
    rates = _participation(rng, n_games)
    regular = rng.choice([9.99, 14.99, 19.99, 24.99, 29.99, 39.99, 59.99, 69.99], n_games)
    appids = 200_000 + np.arange(n_games) * 10
    days = _days(reference_from, end)
    price = np.tile(regular, (len(days), 1))

    for g in range(n_games):
        sale_until = -1
        for i, d in enumerate(days):
            if i <= sale_until:
                continue
            drift = drift_from is not None and d >= drift_from
            starting = [e for e in cal if e.start == d]
            q = 0.0
            for e in starting:
                q = max(q, rates["seasonal"][g] if e.is_seasonal else rates["other"][g])
            if drift:
                q *= drift_factor
            deal = rates["deal"][g] * (drift_factor if drift else 1.0)
            if starting and rng.random() < q:
                length = max(e.length_days for e in starting)
            elif rng.random() < deal:
                length = int(rng.integers(3, 8))
            else:
                continue
            cut = rng.choice([0.2, 0.25, 0.33, 0.4, 0.5, 0.6, 0.75])
            price[i:i + length, g] = np.round(regular[g] * (1 - cut), 2)
            sale_until = i + length - 1

    prices = pd.DataFrame({
        "date": np.repeat(pd.to_datetime(days), n_games),
        "appid": np.tile(appids, len(days)),
        "price": price.ravel(),
    })
    # Algún día sin foto (fallos del colector), como pasará de verdad.
    prices = prices[rng.random(len(prices)) > 0.03].reset_index(drop=True)

    rows = []
    for i, d in enumerate(days):
        for g in range(n_games):
            p = _model_prob(d, g, rates, cal)
            if price[i, g] < regular[g]:
                p *= 0.25       # ya rebajado: bajar aún más es raro
            now = price[i, g]
            on_sale = now < regular[g]
            cut = 0.4
            gain = max(0.0, 1 - regular[g] * (1 - cut) / now)
            loss = regular[g] / now - 1 if on_sale else 0.0
            ev = p * gain - (1 - p) * loss
            rows.append({"date": pd.Timestamp(d), "appid": int(appids[g]), "price": float(now),
                         "regular": float(regular[g]), "prob_drop": float(p), "expected_cut": cut * 100,
                         "verdict": "espera" if ev > wait_cost else "compra ya",
                         "model_version": "sintetico-0.1"})
    allv = pd.DataFrame(rows)
    cut_date = pd.Timestamp(start)
    return (allv[allv["date"] >= cut_date].reset_index(drop=True), prices,
            allv[allv["date"] < cut_date].reset_index(drop=True))
