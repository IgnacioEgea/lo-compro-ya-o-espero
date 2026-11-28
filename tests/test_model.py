from datetime import date

import numpy as np
import pandas as pd
import pytest

from compro_o_espero import features as F
from compro_o_espero import model as M
from compro_o_espero import synthetic
from compro_o_espero.report import to_markdown

END = date(2026, 11, 27)
FAST = [{"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 60, "l2_regularization": 1.0}]


@pytest.fixture(scope="module")
def dataset():
    hist, games, _ = synthetic.generate(n_games=60, n_publishers=12, seed=5, end=END)
    return F.build_dataset(hist, games, END, stride=4)


@pytest.fixture(scope="module")
def trained(dataset):
    return M.train_and_evaluate(dataset, importance_rows=2000, param_grid=FAST)


def test_temporal_split_is_purged(dataset):
    s = M.temporal_split(dataset, date(2022, 12, 31), date(2023, 12, 31))
    gap = pd.Timedelta(days=F.HORIZON)
    assert s.train["date"].max() + gap <= pd.Timestamp("2022-12-31")
    assert s.valid["date"].min() > pd.Timestamp("2022-12-31")
    assert s.valid["date"].max() + gap <= pd.Timestamp("2023-12-31")
    assert s.test["date"].min() > pd.Timestamp("2023-12-31")
    assert not s.test["y_drop"].isna().any()


def test_ece_and_reliability():
    rng = np.random.default_rng(0)
    p = rng.random(50_000)
    y = (rng.random(50_000) < p).astype(int)
    assert M.expected_calibration_error(y, p) < 0.02
    assert M.expected_calibration_error(y, np.clip(p + 0.3, 0, 1)) > 0.15
    table = M.reliability_table(y, p)
    assert sum(b["n"] for b in table) == 50_000


def test_decision_value_oracle_is_upper_bound(dataset):
    te = dataset.dropna(subset=["y_drop"])
    oracle = M.decision_value(te, M.oracle_wait(te))["ahorro_neto_pct"]
    for wait in (np.zeros(len(te), bool), np.ones(len(te), bool), te["on_sale"].to_numpy() == 0):
        assert M.decision_value(te, wait)["ahorro_neto_pct"] <= oracle + 1e-12


def test_model_beats_baselines(trained):
    _, r = trained
    m = r["clasificacion_test"]
    assert m["gbm_calibrado"]["roc_auc"] > m["calendario"]["roc_auc"] > 0.5
    assert m["gbm_calibrado"]["brier"] < m["tasa_base"]["brier"]
    d = r["descuento_esperado_test"]
    assert d["mae_modelo"] < d["mae_mediana_global"]


def test_predictor_output(trained, dataset):
    predictor, _ = trained
    out = predictor.predict(dataset.tail(200))
    assert out["prob_bajada_21d"].between(0, 1).all()
    assert set(out["veredicto"]) <= {"espera", "compra ya"}
    assert (out["descuento_p10"] <= out["descuento_esperado"]).all()
    assert (out["descuento_esperado"] <= out["descuento_p90"]).all()


def test_report_flags_synthetic_data(trained):
    _, r = trained
    assert "SINTÉTICO" in r["aviso"]
    md = to_markdown(r)
    assert "DATOS SINTÉTICOS" in md and "inventado" in md
