"""Seguimiento del modelo en producción: ¿aciertan los veredictos que da la web?

Cada día la web guarda un veredicto por juego (tabla `verdicts`, ver
docs/plan_medicion.md). Pasados 21 días se cruza con las fotos diarias de precio de
Steam y se sabe si de verdad bajó. Con eso se calcula, por semana:

- discriminación y calibración (ROC AUC, Brier, ECE), con las mismas funciones que la
  evaluación offline, para comparar producción con el informe del entrenamiento;
- valor para el usuario: cuánto ahorra quien sigue el consejo, descontado el coste de
  esperar, frente a "comprar siempre ya";
- deriva de datos: PSI de la distribución de probabilidades frente a la referencia
  (test offline). Ojo: aquí las probabilidades cambian muchísimo con el calendario
  (antes de la rebaja de verano casi todo es "espera"), así que se compara cada
  semana con las mismas fechas del año anterior, no con todo el año. Aun así las
  fechas de las rebajas se mueven de un año a otro y con datos sintéticos el PSI
  semanal salta sin que el modelo falle, así que se muestra pero no genera avisos;
- deriva de concepto: diferencia entre la probabilidad media y la tasa real de
  bajadas (calibración global). Si los juegos dejan de rebajarse como antes, el PSI
  no se entera (el modelo predice lo mismo) pero esta diferencia sí.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import HORIZON
from .model import WAIT_COST, classification_metrics, expected_calibration_error, reliability_table

MIN_OBSERVED_DAYS = 18      # días con precio dentro de la ventana para dar el resultado por bueno
DROP_TOL = 0.005            # mismo umbral que features.build_dataset

# Umbrales de aviso (rojo si se cruzan).
# Con ~1.000 veredictos por semana el ECE y la tasa real tienen ruido: solo se avisa
# si el desvío es improbable con un modelo bien calibrado Y además relevante.
ECE_NULL_Q = 0.99           # cuantil del ECE simulado si el modelo fuese perfecto
GAP_Z = 3.0                 # desvío de la tasa real en errores estándar
GAP_MIN = 0.05              # y de al menos 5 puntos
AUC_DROP_ALERT = 0.10       # el AUC semanal es ruidoso: solo caídas grandes
SEASONAL_WINDOW = 10        # días a cada lado de la misma fecha del año anterior
MIN_REF = 200


def outcomes(verdicts: pd.DataFrame, prices: pd.DataFrame, horizon: int = HORIZON,
             min_days: int = MIN_OBSERVED_DAYS) -> pd.DataFrame:
    """Añade el resultado real a cada veredicto ya vencido.

    `verdicts`: date, appid, price, regular, prob_drop, verdict, ...
    `prices`: date, appid, price (una foto diaria; puede tener huecos).
    Devuelve solo los veredictos con ventana completa y suficientes días observados,
    con `y_drop`, `best_price` y `price_at_horizon`.
    """
    v = verdicts.copy()
    v["date"] = pd.to_datetime(v["date"])
    p = prices[["date", "appid", "price"]].copy()
    p["date"] = pd.to_datetime(p["date"])
    last = p["date"].max()
    v = v[v["date"] + pd.Timedelta(days=horizon) <= last].reset_index(drop=True)
    if v.empty:
        return v.assign(y_drop=[], best_price=[], price_at_horizon=[], observed_days=[])

    # Une cada veredicto con los precios de su ventana t+1 ... t+horizon.
    m = v[["date", "appid"]].reset_index().merge(p, on="appid", suffixes=("", "_obs"))
    lag = (m["date_obs"] - m["date"]).dt.days
    m = m[(lag >= 1) & (lag <= horizon)].assign(lag=lag)
    g = m.groupby("index")
    v["observed_days"] = g.size().reindex(v.index, fill_value=0)
    v["best_price"] = g["price"].min().reindex(v.index)
    at_h = m.sort_values("lag").groupby("index")["price"].last()   # último observado de la ventana
    v["price_at_horizon"] = at_h.reindex(v.index)
    v = v[v["observed_days"] >= min_days].copy()
    v["y_drop"] = (v["best_price"] < v["price"] - DROP_TOL).astype(int)
    return v.reset_index(drop=True)


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index con cortes por cuantiles de la referencia."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def user_value(o: pd.DataFrame, wait_cost: float = WAIT_COST) -> dict:
    """Ahorro de quien sigue el veredicto. Si espera, compra al mejor precio de la
    ventana si baja o al del final si no; y paga el coste de esperar."""
    wait = (o["verdict"] == "espera").to_numpy()
    y = o["y_drop"].to_numpy() == 1
    wait_price = np.where(y, o["best_price"], o["price_at_horizon"])
    gross = np.where(wait, 1 - wait_price / o["price"].to_numpy(), 0.0)
    oracle = np.clip(1 - o["best_price"].to_numpy() / o["price"].to_numpy() - wait_cost, 0, None)
    return {
        "n": int(len(o)),
        "dice_espera_pct": float(wait.mean()),
        "precision_espera": float(y[wait].mean()) if wait.any() else None,
        "recall_espera": float(wait[y].mean()) if y.any() else None,
        "ahorro_neto_pct": float((gross - wait_cost * wait).mean()),
        "ahorro_cuando_dice_espera_pct": float(gross[wait].mean()) if wait.any() else None,
        "ahorro_maximo_posible_pct": float(oracle.mean()),
    }


def ece_null_threshold(p, q: float = ECE_NULL_Q, n_sim: int = 300, seed: int = 0) -> float:
    """ECE que saldría por puro azar si el modelo estuviese perfectamente calibrado:
    se simulan resultados y ~ Bernoulli(p) y se toma el cuantil q."""
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    sims = [expected_calibration_error((rng.random(len(p)) < p).astype(int), p) for _ in range(n_sim)]
    return float(np.quantile(sims, q))


def calibration_gap(y, p) -> tuple[float, float]:
    """(prob media - tasa real, z). z mide el desvío en errores estándar bajo la
    hipótesis de calibración (suma de Bernoullis independientes)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    sd = np.sqrt(np.sum(p * (1 - p)))
    return float(p.mean() - y.mean()), float((p.sum() - y.sum()) / sd) if sd > 0 else 0.0


def _calibration_tests(ow: pd.DataFrame) -> dict:
    """Los veredictos de un mismo juego en días seguidos comparten ventana de 21 días,
    así que no son independientes. Para los contrastes se usa un veredicto por juego
    y semana (el primero); si no, las pruebas darían falsas alarmas."""
    one = ow.sort_values("date").drop_duplicates(["appid", "week"])
    gap, z = calibration_gap(one["y_drop"], one["prob_drop"])
    return {"n_independientes": int(len(one)), "ece_independientes":
            expected_calibration_error(one["y_drop"], one["prob_drop"]),
            "ece_umbral": ece_null_threshold(one["prob_drop"]), "z_calibracion": z}


def seasonal_reference(reference: pd.DataFrame, week_start: pd.Timestamp,
                       window: int = SEASONAL_WINDOW, min_rows: int = MIN_REF) -> np.ndarray:
    """Probabilidades de referencia de las mismas fechas un año antes (±window días).
    Si no hay bastantes, toda la referencia."""
    d = pd.to_datetime(reference["date"])
    a = week_start - pd.Timedelta(days=365 + window)
    b = week_start - pd.Timedelta(days=365 - 6 - window)
    sel = reference.loc[(d >= a) & (d <= b), "prob_drop"]
    return (sel if len(sel) >= min_rows else reference["prob_drop"]).to_numpy()


def weekly(o: pd.DataFrame, verdicts: pd.DataFrame, reference: pd.DataFrame | None = None,
           wait_cost: float = WAIT_COST) -> list[dict]:
    """Métricas por semana de emisión del veredicto. Las de acierto solo existen para
    semanas vencidas; el PSI existe para todas."""
    v = verdicts.copy()
    v["week"] = pd.to_datetime(v["date"]).dt.to_period("W-SUN").dt.start_time
    o = o.assign(week=pd.to_datetime(o["date"]).dt.to_period("W-SUN").dt.start_time)
    rows = []
    for wk, vw in v.groupby("week"):
        row = {"semana": str(wk.date()), "veredictos": int(len(vw)),
               "prob_media": float(vw["prob_drop"].mean()),
               "pct_espera": float((vw["verdict"] == "espera").mean())}
        if reference is not None and len(reference):
            row["psi"] = psi(seasonal_reference(reference, wk), vw["prob_drop"])
        ow = o[o["week"] == wk]
        if len(ow) >= 30 and ow["y_drop"].nunique() == 2:
            cm = classification_metrics(ow["y_drop"], ow["prob_drop"])
            row.update({"vencidos": int(len(ow)), "tasa_bajada_real": cm["prevalencia"],
                        "prob_media_vencidos": float(ow["prob_drop"].mean()),
                        **_calibration_tests(ow),
                        "roc_auc": cm["roc_auc"], "brier": cm["brier"], "ece": cm["ece"],
                        "ahorro_neto_pct": user_value(ow, wait_cost)["ahorro_neto_pct"]})
        rows.append(row)
    return rows


def alerts(weeks: list[dict], reference: dict | None = None) -> list[dict]:
    """Reglas sencillas y explicables, solo sobre semanas vencidas (ver docstring del
    módulo sobre por qué el PSI no avisa).

    - concepto (rojo): la tasa real se aleja de la predicha, con significación
      (|z| >= 3) y relevancia (>= 5 puntos). Es el aviso principal.
    - calibracion / acierto (ámbar): ECE por encima de lo esperable por azar o AUC
      0.10 por debajo del offline. Son más ruidosos semana a semana, así que solo
      avisan si pasa dos semanas seguidas.
    """
    out = []
    ref_auc = (reference or {}).get("roc_auc")
    prev = {"calibracion": False, "acierto": False}
    for w in (w for w in weeks if "roc_auc" in w):
        gap = w["prob_media_vencidos"] - w["tasa_bajada_real"]
        if abs(gap) >= GAP_MIN and abs(w["z_calibracion"]) >= GAP_Z:
            que = "sobreestima" if gap > 0 else "subestima"
            out.append({"semana": w["semana"], "nivel": "rojo", "tipo": "concepto",
                        "detalle": f"El modelo {que} las bajadas: predice {w['prob_media_vencidos']:.0%}, "
                                   f"bajan {w['tasa_bajada_real']:.0%}"})
        now = {"calibracion": w["ece_independientes"] > w["ece_umbral"],
               "acierto": bool(ref_auc) and w["roc_auc"] < ref_auc - AUC_DROP_ALERT}
        if now["calibracion"] and prev["calibracion"]:
            out.append({"semana": w["semana"], "nivel": "ambar", "tipo": "calibracion",
                        "detalle": f"ECE = {w['ece_independientes']:.3f} (un veredicto por juego) dos semanas "
                                   f"seguidas por encima de lo esperable por azar ({w['ece_umbral']:.3f})"})
        if now["acierto"] and prev["acierto"]:
            out.append({"semana": w["semana"], "nivel": "ambar", "tipo": "acierto",
                        "detalle": f"ROC AUC {w['roc_auc']:.3f} frente a {ref_auc:.3f} offline, "
                                   "dos semanas seguidas"})
        prev = now
    return out


def monitor(verdicts: pd.DataFrame, prices: pd.DataFrame, reference: pd.DataFrame | None = None,
            reference_metrics: dict | None = None, wait_cost: float = WAIT_COST) -> dict:
    """`reference`: veredictos del periodo de test offline (date, prob_drop y, si se
    quieren métricas de referencia, price y verdict). Si no se dan `reference_metrics`,
    se calculan cruzando `reference` con `prices`."""
    o = outcomes(verdicts, prices)
    if reference_metrics is None and reference is not None and len(reference):
        ro = outcomes(reference, prices)
        if len(ro) and ro["y_drop"].nunique() == 2:
            reference_metrics = classification_metrics(ro["y_drop"], ro["prob_drop"])
    weeks = weekly(o, verdicts, reference, wait_cost)
    total = {"veredictos": int(len(verdicts)), "vencidos": int(len(o))}
    if len(o) and o["y_drop"].nunique() == 2:
        total["clasificacion"] = classification_metrics(o["y_drop"], o["prob_drop"])
        total["calibracion"] = reliability_table(o["y_drop"], o["prob_drop"])
        total["valor_usuario"] = user_value(o, wait_cost)   # "comprar siempre ya" ahorra 0
    return {"total": total, "semanal": weeks, "avisos": alerts(weeks, reference_metrics),
            "referencia_offline": reference_metrics or {}}
