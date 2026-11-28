from datetime import date

import numpy as np
import pandas as pd
import pytest

from compro_o_espero import features as F
from compro_o_espero import synthetic

END = date(2026, 11, 27)


@pytest.fixture(scope="module")
def data():
    hist, games, _ = synthetic.generate(n_games=30, n_publishers=6, seed=2, end=END)
    return hist, games


def test_feature_list_has_no_targets():
    assert not set(F.FEATURES) & set(F.TARGETS)
    assert "price" not in F.FEATURES  # el precio absoluto no es feature, el relativo sí


def test_no_future_leakage(data):
    """Cambiar todos los precios a partir de un día no puede alterar las features de
    los días anteriores, ni las del propio juego ni las de la editora."""
    hist, games = data
    cutoff = pd.Timestamp("2021-06-01")
    ts = pd.to_datetime(hist["timestamp"]).dt.tz_convert(None)
    tampered = hist.copy()
    future = ts >= cutoff
    tampered.loc[future, "cut"] = 90
    tampered.loc[future, "price"] = (tampered.loc[future, "regular"] * 0.1).round(2)
    # Además, todos los juegos pasan a -90 % justo el día del corte.
    last = hist[ts < cutoff].sort_values("timestamp").groupby("appid").tail(1).copy()
    last["timestamp"] = f"{cutoff.date()}T18:00:00+00:00"
    last["cut"] = 90
    last["price"] = (last["regular"] * 0.1).round(2)
    tampered = pd.concat([tampered, last], ignore_index=True)

    a = F.build_dataset(hist, games, END, stride=7)
    b = F.build_dataset(tampered, games, END, stride=7)
    before_a = a[a["date"] < cutoff].reset_index(drop=True)
    before_b = b[b["date"] < cutoff].reset_index(drop=True)
    assert len(before_a) > 1000
    pd.testing.assert_frame_equal(before_a[F.FEATURES], before_b[F.FEATURES])
    # Los objetivos sí deben cambiar cerca del corte (miran al futuro).
    near = before_a["date"] >= cutoff - pd.Timedelta(days=F.HORIZON)
    assert not before_a.loc[near, "y_drop"].equals(before_b.loc[near, "y_drop"])


def _toy_history():
    rows = [(1, "2024-01-01T18:00:00+00:00", 20.0, 20.0, 0),
            (1, "2024-02-10T18:00:00+00:00", 10.0, 20.0, 50),
            (1, "2024-02-17T18:00:00+00:00", 20.0, 20.0, 0)]
    hist = pd.DataFrame([(a, t, "Steam", p, r, c, "EUR") for a, t, p, r, c in rows],
                        columns=["appid", "timestamp", "shop", "price", "regular", "cut", "currency"])
    games = pd.DataFrame({"appid": [1], "name": ["x"], "publisher": ["p"], "release_date": ["2023-06-01"]})
    return hist, games


def test_targets_on_toy_example():
    hist, games = _toy_history()
    df = F.build_dataset(hist, games, date(2024, 4, 1), stride=1).set_index("date")
    # 20 de enero: la rebaja del 10-feb cae dentro de 21 días (21-ene ... 10-feb).
    assert df.loc["2024-01-20", "y_drop"] == 1
    assert df.loc["2024-01-20", "y_best_cut"] == 50
    assert df.loc["2024-01-20", "y_best_price"] == 10.0
    # 19 de enero: la ventana acaba el 9-feb, sin rebaja.
    assert df.loc["2024-01-19", "y_drop"] == 0
    # Durante la rebaja no hay un precio más bajo por delante.
    assert df.loc["2024-02-12", "y_drop"] == 0
    assert df.loc["2024-02-12", "on_sale"] == 1
    # Después: recuerda la rebaja pasada.
    after = df.loc["2024-03-01"]
    assert after["last_sale_cut"] == 50 and after["sales_365"] == 1
    assert after["days_since_sale"] == (pd.Timestamp("2024-03-01") - pd.Timestamp("2024-02-16")).days
    # Antigüedad desde el lanzamiento, no desde el primer dato.
    assert df.loc["2024-01-01", "age_days"] == (pd.Timestamp("2024-01-01") - pd.Timestamp("2023-06-01")).days
    # Las últimas 21 filas no tienen objetivo (no se conoce el futuro).
    assert df["y_drop"].tail(F.HORIZON).isna().all()


def test_publisher_features_exclude_own_game(data):
    hist, games = data
    df = F.build_dataset(hist, games, END, stride=5)
    solo = games.groupby("publisher")["appid"].transform("size") == 1
    if solo.any():
        appid = games.loc[solo, "appid"].iloc[0]
        assert df.loc[df["appid"] == appid, "pub_frac_on_sale_365"].isna().all()
    assert df["pub_frac_on_sale_365"].dropna().between(0, 1).all()
