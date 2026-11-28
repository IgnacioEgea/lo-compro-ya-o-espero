from datetime import date

import numpy as np
import pandas as pd
import pytest

from compro_o_espero import synthetic
from compro_o_espero.history import GAMES_COLUMNS, HISTORY_COLUMNS, daily_states
from compro_o_espero.sales_calendar import load_calendar

END = date(2026, 11, 27)


@pytest.fixture(scope="module")
def data():
    return synthetic.generate(n_games=80, n_publishers=20, seed=1, end=END)


def test_schema_matches_itad_format(data):
    hist, games, truth = data
    assert list(hist.columns) == HISTORY_COLUMNS
    assert list(games.columns) == GAMES_COLUMNS
    assert set(hist["appid"]) == set(games["appid"]) == set(truth["appid"])
    assert (hist["currency"] == "EUR").all() and (hist["shop"] == "Steam").all()
    assert (hist["price"] <= hist["regular"] + 1e-9).all()
    assert np.allclose(hist["price"], (hist["regular"] * (1 - hist["cut"] / 100)).round(2))


def test_is_reproducible():
    a = synthetic.generate(n_games=10, n_publishers=5, seed=3, end=END)[0]
    b = synthetic.generate(n_games=10, n_publishers=5, seed=3, end=END)[0]
    pd.testing.assert_frame_equal(a, b)


def test_cuts_are_steam_like(data):
    cuts = set(data[0]["cut"].unique()) - {0}
    assert cuts <= set(synthetic.STEAM_CUTS.tolist())


def test_no_discount_during_launch_grace(data):
    hist, games, truth = data
    daily = daily_states(hist, END).merge(truth[["appid", "grace_end"]])
    early = daily[daily["date"] < pd.to_datetime(daily["grace_end"])]
    assert (early["cut"] == 0).all()


def test_discounts_cluster_in_steam_sales(data):
    """Los días dentro de rebajas de temporada deben tener muchos más juegos rebajados."""
    daily = daily_states(data[0], END)
    seasonal = [e for e in load_calendar() if e.is_seasonal and e.end <= END]
    in_sale = np.zeros(len(daily), dtype=bool)
    for e in seasonal:
        in_sale |= daily["date"].between(pd.Timestamp(e.start), pd.Timestamp(e.end)).to_numpy()
    on = daily["cut"] > 0
    assert on[in_sale].mean() > 3 * on[~in_sale].mean()


def test_publisher_styles_differ(data):
    hist, _, truth = data
    daily = daily_states(hist, END).merge(truth[["appid", "style"]])
    frac = daily.groupby("style")["cut"].apply(lambda c: (c > 0).mean())
    if {"agresiva", "conservadora"} <= set(frac.index):
        assert frac["agresiva"] > frac["conservadora"]
