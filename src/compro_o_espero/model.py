"""Entrenamiento y evaluación: ¿bajará el precio en 21 días? y ¿cuánto?

Validación temporal sin fuga:
- train: días de decisión hasta `train_end`; valid: hasta `valid_end`; test: el resto.
- Purga: se quitan las filas cuya ventana objetivo (t+1 ... t+21) cruza el corte
  siguiente, para que el train no "vea" precios del periodo de validación.
- Hiperparámetros y calibración se eligen en valid; test se mira una sola vez.

Modelos comparados:
- `tasa_base`: la misma probabilidad para todos (la frecuencia en train).
- `calendario`: regla razonable sin ML. Frecuencia en train por grupo según
  (¿está rebajado hoy?, ¿empieza una rebaja de temporada en 21 días?, ¿el juego se
  ha rebajado en el último año?).
- `gbm`: HistGradientBoosting con todas las features + calibración isotónica.

Descuento esperado: tres HistGradientBoostingRegressor (mediana, p10 y p90) sobre
las filas en que el precio baja, frente al baseline "repite su último descuento".
El intervalo p10-p90 se ajusta con conformal (CQR) en valid para que cubra de
verdad el 80% de los casos.

Veredicto: no es un umbral fijo sobre la probabilidad, sino valor esperado.
  ahorro esperado = p * ahorro si baja - (1 - p) * lo que subiría si no baja
  espera  <=>  ahorro esperado > coste de esperar (por defecto 5% del precio)
El coste de esperar representa cuánto te molesta no tener el juego 3 semanas; es
una preferencia del usuario, no algo que se aprenda de los datos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             mean_absolute_error, roc_auc_score)

from .features import CATEGORICAL, FEATURES, HORIZON

PARAM_GRID = [
    {"learning_rate": 0.05, "max_leaf_nodes": 15, "max_iter": 300, "l2_regularization": 1.0},
    {"learning_rate": 0.05, "max_leaf_nodes": 31, "max_iter": 300, "l2_regularization": 1.0},
    {"learning_rate": 0.03, "max_leaf_nodes": 31, "max_iter": 600, "l2_regularization": 1.0},
    {"learning_rate": 0.1, "max_leaf_nodes": 63, "max_iter": 200, "l2_regularization": 5.0},
]


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    cuts: dict = field(default_factory=dict)


def temporal_split(df: pd.DataFrame, train_end: date, valid_end: date,
                   horizon: int = HORIZON) -> Split:
    df = df.dropna(subset=["y_drop"])
    d = df["date"]
    tr_end, va_end = pd.Timestamp(train_end), pd.Timestamp(valid_end)
    gap = pd.Timedelta(days=horizon)
    train = df[d <= tr_end - gap]
    valid = df[(d > tr_end) & (d <= va_end - gap)]
    test = df[d > va_end]
    return Split(train, valid, test, {
        "train": [str(train["date"].min().date()), str(train["date"].max().date())],
        "valid": [str(valid["date"].min().date()), str(valid["date"].max().date())],
        "test": [str(test["date"].min().date()), str(test["date"].max().date())],
        "purga_dias": horizon,
    })


# --- Baselines --------------------------------------------------------------

def _calendar_groups(df: pd.DataFrame) -> pd.Series:
    return (df["on_sale"].astype(int).astype(str) + "|"
            + df["seasonal_within_horizon"].astype(int).astype(str) + "|"
            + (df["sales_365"] > 0).astype(int).astype(str))


class CalendarBaseline:
    def fit(self, df: pd.DataFrame, prior_weight: float = 20.0):
        g = _calendar_groups(df)
        self.prior = float(df["y_drop"].mean())
        stats = df.groupby(g)["y_drop"].agg(["sum", "count"])
        self.rates = ((stats["sum"] + prior_weight * self.prior)
                      / (stats["count"] + prior_weight)).to_dict()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return _calendar_groups(df).map(self.rates).fillna(self.prior).to_numpy()


# --- Métricas ---------------------------------------------------------------

def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y, p, bins: int = 10) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"desde": round(edges[k], 2), "hasta": round(edges[k + 1], 2), "n": int((b == k).sum()),
             "prob_media": float(p[b == k].mean()), "frecuencia_real": float(y[b == k].mean())}
            for k in range(bins) if (b == k).any()]


def classification_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    out = {"n": int(len(y)), "prevalencia": float(y.mean()),
           "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
           "ece": expected_calibration_error(y, p)}
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    # Brier skill score frente a predecir siempre la prevalencia.
    ref = brier_score_loss(y, np.full(len(y), y.mean()))
    out["brier_skill"] = float(1 - out["brier"] / ref) if ref > 0 else 0.0
    return out


WAIT_COST = 0.05


def expected_saving(df: pd.DataFrame, p: np.ndarray, cut_if_drop: np.ndarray) -> np.ndarray:
    """Ahorro esperado (fracción del precio de hoy) si se espera 21 días."""
    price, regular = df["price"].to_numpy(), df["regular"].to_numpy()
    p = np.asarray(p, dtype=float)
    future = regular * (1 - np.asarray(cut_if_drop, dtype=float) / 100)
    gain = np.clip(1 - future / price, 0, None)
    # Si ya está rebajado y no baja más, lo prudente es suponer que vuelve al precio base.
    loss = np.where(df["on_sale"].to_numpy() == 1, regular / price - 1, 0.0)
    return p * gain - (1 - p) * loss


def decision_value(df: pd.DataFrame, wait: np.ndarray, wait_cost: float = WAIT_COST) -> dict:
    """¿Cuánto ahorra quien sigue el consejo? Si espera, compra al mejor precio de
    los próximos 21 días si baja, o al precio del día 21 si no baja; y paga
    además el coste de esperar. Si compra ya, paga el precio de hoy."""
    now = df["price"].to_numpy()
    y = df["y_drop"].to_numpy() == 1
    wait_price = np.where(y, df["y_best_price"], df["price_at_horizon"])
    wait = np.asarray(wait, dtype=bool)
    gross = np.where(wait, 1 - wait_price / now, 0.0)
    return {
        "coste_espera": wait_cost,
        "dice_espera_pct": float(wait.mean()),
        "precision_espera": float(y[wait].mean()) if wait.any() else None,
        "recall_espera": float(wait[y].mean()) if y.any() else None,
        "ahorro_bruto_pct": float(gross.mean()),
        "ahorro_neto_pct": float((gross - wait_cost * wait).mean()),
        "ahorro_cuando_dice_espera_pct": float(gross[wait].mean()) if wait.any() else None,
    }


def oracle_wait(df: pd.DataFrame, wait_cost: float = WAIT_COST) -> np.ndarray:
    now = df["price"].to_numpy()
    wait_price = np.where(df["y_drop"] == 1, df["y_best_price"], df["price_at_horizon"])
    return (1 - wait_price / now) > wait_cost


# --- Modelos ----------------------------------------------------------------

def _clf(params: dict, seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
        random_state=seed, early_stopping=False, **params)


def _reg(loss: str, quantile: float | None = None, seed: int = 0) -> HistGradientBoostingRegressor:
    kw = {"quantile": quantile} if quantile is not None else {}
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
        random_state=seed, **kw)


@dataclass
class Predictor:
    """Lo que usará la web: probabilidad calibrada + descuento esperado."""
    clf: HistGradientBoostingClassifier
    calibrator: IsotonicRegression
    reg_median: HistGradientBoostingRegressor
    reg_low: HistGradientBoostingRegressor
    reg_high: HistGradientBoostingRegressor
    interval_margin: float = 0.0     # ajuste conformal del intervalo p10-p90
    wait_cost: float = WAIT_COST
    data_label: str = "sintético"

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """`df` necesita las columnas de FEATURES más `price` (precio de hoy)."""
        X = df[FEATURES]
        p = self.calibrator.predict(self.clf.predict_proba(X)[:, 1])
        med = np.clip(self.reg_median.predict(X), 0, 95)
        lo = np.clip(self.reg_low.predict(X) - self.interval_margin, 0, 95)
        hi = np.clip(self.reg_high.predict(X) + self.interval_margin, 0, 95)
        ev = expected_saving(df, p, med)
        return pd.DataFrame({
            "prob_bajada_21d": p,
            "descuento_esperado": med,
            "descuento_p10": np.minimum(lo, med),
            "descuento_p90": np.maximum(hi, med),
            "ahorro_esperado": ev,
            "veredicto": np.where(ev > self.wait_cost, "espera", "compra ya"),
        }, index=df.index)


def train_and_evaluate(df: pd.DataFrame, train_end: date = date(2022, 12, 31),
                       valid_end: date = date(2023, 12, 31), seed: int = 0,
                       importance_rows: int = 20_000, data_label: str = "sintético",
                       wait_cost: float = WAIT_COST, param_grid: list[dict] | None = None
                       ) -> tuple[Predictor, dict]:
    split = temporal_split(df, train_end, valid_end)
    tr, va, te = split.train, split.valid, split.test
    Xtr, Xva, Xte = tr[FEATURES], va[FEATURES], te[FEATURES]
    ytr, yva, yte = tr["y_drop"].astype(int), va["y_drop"].astype(int), te["y_drop"].astype(int)

    # 1) Elegir hiperparámetros en valid (log loss).
    search = []
    for params in param_grid or PARAM_GRID:
        m = _clf(params, seed).fit(Xtr, ytr)
        search.append((log_loss(yva, m.predict_proba(Xva)[:, 1]), params))
    best_ll, best_params = min(search, key=lambda t: t[0])
    clf = _clf(best_params, seed).fit(Xtr, ytr)

    # 2) Calibración isotónica con las predicciones de valid.
    p_va_raw = clf.predict_proba(Xva)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_va_raw, yva)

    # 3) Descuento esperado (solo filas en las que baja el precio).
    pos_tr, pos_va, pos_te = (d[d["y_drop"] == 1] for d in (tr, va, te))
    reg_med = _reg("absolute_error", seed=seed).fit(pos_tr[FEATURES], pos_tr["y_best_cut"])
    reg_lo = _reg("quantile", 0.1, seed).fit(pos_tr[FEATURES], pos_tr["y_best_cut"])
    reg_hi = _reg("quantile", 0.9, seed).fit(pos_tr[FEATURES], pos_tr["y_best_cut"])

    # 4) Conformal (CQR): ensanchar el intervalo lo justo para cubrir el 80% en valid.
    yv = pos_va["y_best_cut"].to_numpy()
    scores = np.maximum(reg_lo.predict(pos_va[FEATURES]) - yv, yv - reg_hi.predict(pos_va[FEATURES]))
    level = min(1.0, np.ceil((len(yv) + 1) * 0.8) / len(yv))
    margin = float(np.quantile(scores, level))

    predictor = Predictor(clf, calibrator, reg_med, reg_lo, reg_hi, margin, wait_cost, data_label)

    # 5) Evaluación en test (una vez).
    base_p = np.full(len(te), ytr.mean())
    cal_p = CalendarBaseline().fit(tr).predict_proba(te)
    gbm_raw = clf.predict_proba(Xte)[:, 1]
    gbm_p = calibrator.predict(gbm_raw)

    clf_metrics = {
        "tasa_base": classification_metrics(yte, base_p),
        "calendario": classification_metrics(yte, cal_p),
        "gbm_sin_calibrar": classification_metrics(yte, gbm_raw),
        "gbm_calibrado": classification_metrics(yte, gbm_p),
    }
    median_cut = float(pos_tr["y_best_cut"].median())
    cal_cut = te["last_sale_cut"].fillna(median_cut).to_numpy()
    gbm_pred = predictor.predict(te)
    decision = {
        "siempre_compra": decision_value(te, np.zeros(len(te), bool), wait_cost),
        "siempre_espera": decision_value(te, np.ones(len(te), bool), wait_cost),
        "calendario": decision_value(te, expected_saving(te, cal_p, cal_cut) > wait_cost, wait_cost),
        "gbm_calibrado": decision_value(te, gbm_pred["veredicto"].to_numpy() == "espera", wait_cost),
        "oraculo": decision_value(te, oracle_wait(te, wait_cost), wait_cost),
    }
    ev_gbm = expected_saving(te, gbm_p, gbm_pred["descuento_esperado"])
    ev_cal = expected_saving(te, cal_p, cal_cut)
    sensitivity = [{"coste_espera": c,
                    "gbm_ahorro_neto_pct": decision_value(te, ev_gbm > c, c)["ahorro_neto_pct"],
                    "calendario_ahorro_neto_pct": decision_value(te, ev_cal > c, c)["ahorro_neto_pct"],
                    "oraculo_ahorro_neto_pct": decision_value(te, oracle_wait(te, c), c)["ahorro_neto_pct"]}
                   for c in (0.02, 0.05, 0.10, 0.15, 0.25)]

    # Cortes: ¿funciona igual en situaciones distintas?
    def auc_on(mask):
        y, p = yte[mask], gbm_p[mask.to_numpy()]
        return {"n": int(mask.sum()), "prevalencia": float(y.mean()),
                "roc_auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else None,
                "brier": float(brier_score_loss(y, p))}
    slices = {
        "a_precio_completo": auc_on(te["on_sale"] == 0),
        "ya_rebajado": auc_on(te["on_sale"] == 1),
        "rebaja_steam_en_21d": auc_on(te["event_within_horizon"] == 1),
        "sin_rebaja_steam_en_21d": auc_on(te["event_within_horizon"] == 0),
        "juego_con_menos_de_1_anio": auc_on(te["age_days"] < 365),
    }

    last_cut = pos_te["last_sale_cut"].fillna(median_cut)
    med = np.clip(reg_med.predict(pos_te[FEATURES]), 0, 95)
    lo, hi = reg_lo.predict(pos_te[FEATURES]), reg_hi.predict(pos_te[FEATURES])
    y_cut = pos_te["y_best_cut"].to_numpy()
    reg_metrics = {
        "n": int(len(pos_te)),
        "mae_modelo": float(mean_absolute_error(y_cut, med)),
        "mae_repite_ultimo_descuento": float(mean_absolute_error(y_cut, last_cut)),
        "mae_mediana_global": float(mean_absolute_error(y_cut, np.full(len(y_cut), pos_tr["y_best_cut"].median()))),
        "acierto_10_puntos": float(np.mean(np.abs(y_cut - med) <= 10)),
        "cobertura_p10_p90_sin_ajuste": float(np.mean((y_cut >= lo) & (y_cut <= hi))),
        "cobertura_p10_p90_conformal": float(np.mean((y_cut >= lo - margin) & (y_cut <= hi + margin))),
        "margen_conformal_puntos": margin,
        "anchura_media_intervalo": float(np.mean(hi - lo + 2 * margin)),
    }

    sample = te.sample(min(importance_rows, len(te)), random_state=seed)
    pi = permutation_importance(clf, sample[FEATURES], sample["y_drop"].astype(int),
                                scoring="roc_auc", n_repeats=3, random_state=seed, n_jobs=1)
    importance = sorted(({"feature": f, "caida_auc": float(m), "std": float(s)}
                         for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)),
                        key=lambda r: -r["caida_auc"])

    report = {
        "datos": data_label,
        "aviso": ("Métricas sobre histórico SINTÉTICO: validan el pipeline, no la capacidad "
                  "predictiva real.") if data_label == "sintético" else "",
        "horizonte_dias": HORIZON,
        "particiones": split.cuts | {"filas": {"train": len(tr), "valid": len(va), "test": len(te)},
                                     "juegos_test": int(te["appid"].nunique())},
        "hiperparametros": best_params,
        "busqueda": [{"params": p, "log_loss_valid": float(l)} for l, p in search],
        "coste_espera": wait_cost,
        "clasificacion_test": clf_metrics,
        "decision_test": decision,
        "decision_sensibilidad_coste": sensitivity,
        "cortes_test": slices,
        "fiabilidad_test": reliability_table(yte, gbm_p),
        "fiabilidad_test_sin_calibrar": reliability_table(yte, gbm_raw),
        "descuento_esperado_test": reg_metrics,
        "importancia_permutacion": importance,
    }
    return predictor, report
