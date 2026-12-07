import numpy as np
import pandas as pd
import pytest

from compro_o_espero import monitoring as M
from compro_o_espero import synthetic_usage


def test_outcomes_window_and_gaps():
    days = pd.date_range("2026-01-01", periods=40)
    price = np.full(40, 20.0)
    price[10:14] = 10.0                                   # rebaja del día 10 al 13
    prices = pd.DataFrame({"date": days, "appid": 1, "price": price})
    prices = prices.drop(index=[30])                      # un día sin foto
    verdicts = pd.DataFrame({"date": days[[0, 12, 15, 25]], "appid": 1, "price": price[[0, 12, 15, 25]],
                             "prob_drop": 0.5, "verdict": "espera"})
    o = M.outcomes(verdicts, prices)
    assert list(o["date"].dt.day) == [1, 13, 16]          # el del día 25 aún no ha vencido
    assert list(o["y_drop"]) == [1, 0, 0]                 # en rebaja el día 12: no baja más
    assert o.loc[0, "best_price"] == 10.0
    assert o.loc[2, "observed_days"] == 20                # le falta un día y sigue valiendo


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.random(20_000)
    assert M.psi(a, rng.random(20_000)) < 0.01
    assert M.psi(a, rng.random(20_000) ** 3) > 0.25


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_usage.verdicts_and_prices(n_games=60)


def test_monitor_detects_planted_drift(synthetic):
    v, p, ref = synthetic
    m = M.monitor(v, p, ref)
    assert m["total"]["vencidos"] > 0 and "roc_auc" in m["referencia_offline"]
    alerted = {a["semana"] for a in m["avisos"] if a["tipo"] == "concepto"}
    before = [w["semana"] for w in m["semanal"] if w["semana"] < "2026-10-12" and "roc_auc" in w]
    assert before and not alerted & set(before)           # sin falsas alarmas antes de la deriva
    assert any(s >= "2026-10-19" for s in alerted)        # y la detecta después


def test_no_drift_no_concept_alerts():
    v, p, ref = synthetic_usage.verdicts_and_prices(n_games=60, drift_from=None)
    m = M.monitor(v, p, ref)
    assert not [a for a in m["avisos"] if a["tipo"] in ("concepto", "calibracion")]


def test_user_value_follows_advice():
    o = pd.DataFrame({"price": [20.0, 20.0], "best_price": [10.0, 20.0], "price_at_horizon": [20.0, 20.0],
                      "y_drop": [1, 0], "verdict": ["espera", "compra ya"]})
    u = M.user_value(o, wait_cost=0.05)
    assert u["ahorro_neto_pct"] == pytest.approx((0.5 - 0.05) / 2)
    assert u["precision_espera"] == 1.0
