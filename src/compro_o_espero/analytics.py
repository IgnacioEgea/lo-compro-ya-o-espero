"""KPIs de uso de la web a partir de la tabla de eventos (ver docs/plan_medicion.md).

Entrada: DataFrame con columnas `ts, visitor, name, path, referrer, device, country,
appid, props` (props como dict). Todo se calcula sin cookies: `visitor` es un hash
anónimo que cambia cada día, así que los únicos se cuentan por día y las sesiones
se reconstruyen por pausas de inactividad.
"""
from __future__ import annotations

import hashlib

import pandas as pd

SESSION_GAP = pd.Timedelta(minutes=30)
FUNNEL = ["page_view", "search", "verdict_view", "steam_click"]
FUNNEL_LABELS = {"page_view": "Entra", "search": "Busca", "verdict_view": "Ve veredicto",
                 "steam_click": "Va a Steam"}
EVENT_NAMES = set(FUNNEL) | {"feature_use"}


def visitor_id(ip: str, user_agent: str, daily_salt: str) -> str:
    """Id anónimo diario. La sal se rota y se borra cada día: no es reversible ni
    enlaza días distintos. Es la misma función que usará el colector de la web."""
    return hashlib.sha256(f"{daily_salt}|{ip}|{user_agent}".encode()).hexdigest()[:16]


def prepare(events: pd.DataFrame) -> pd.DataFrame:
    """Ordena, valida y añade `day` y `session` (pausa > 30 min = sesión nueva)."""
    ev = events.copy()
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)
    unknown = set(ev["name"]) - EVENT_NAMES
    if unknown:
        raise ValueError(f"Eventos desconocidos: {sorted(unknown)}")
    if "props" not in ev:
        ev["props"] = [{} for _ in range(len(ev))]
    ev["props"] = ev["props"].apply(lambda p: p if isinstance(p, dict) else {})
    ev = ev.sort_values(["visitor", "ts"], kind="stable").reset_index(drop=True)
    ev["day"] = ev["ts"].dt.tz_convert("Europe/Madrid").dt.date
    # El visitor ya cambia cada día; además cortamos por inactividad.
    new = (ev["visitor"] != ev["visitor"].shift()) | (ev["ts"].diff() > SESSION_GAP)
    ev["session"] = new.cumsum().astype(int)
    return ev


def sessions_table(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby("session")
    s = pd.DataFrame({
        "day": g["day"].first(),
        "visitor": g["visitor"].first(),
        "start": g["ts"].min(),
        "duration_s": (g["ts"].max() - g["ts"].min()).dt.total_seconds(),
        "events": g.size(),
        "device": g["device"].first(),
        "referrer": g["referrer"].first(),
    })
    for name in EVENT_NAMES:
        s[f"n_{name}"] = ev[ev["name"] == name].groupby("session").size().reindex(s.index, fill_value=0)
    s["bounce"] = s["events"] == 1
    return s


def daily(ev: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({
        "visitas": ev[ev["name"] == "page_view"].groupby("day").size(),
        "unicos": ev.groupby("day")["visitor"].nunique(),
        "sesiones": sessions.groupby("day").size(),
        "busquedas": ev[ev["name"] == "search"].groupby("day").size(),
        "veredictos": ev[ev["name"] == "verdict_view"].groupby("day").size(),
        "clics_steam": ev[ev["name"] == "steam_click"].groupby("day").size(),
    }).fillna(0).astype(int)
    d.index.name = "dia"
    return d


def funnel(sessions: pd.DataFrame) -> list[dict]:
    """Embudo por sesión: cada paso exige los anteriores (una sesión que va a Steam
    sin haber buscado, p. ej. desde un enlace compartido, no cuenta como 'busca')."""
    reached = pd.Series(True, index=sessions.index)
    out, first = [], None
    for step in FUNNEL:
        reached &= sessions[f"n_{step}"] > 0
        n = int(reached.sum())
        first = first or n
        prev = out[-1]["sesiones"] if out else n
        out.append({"paso": FUNNEL_LABELS[step], "evento": step, "sesiones": n,
                    "pct_del_total": n / first if first else 0.0,
                    "pct_del_anterior": n / prev if prev else 0.0})
    return out


def _top(series: pd.Series, n: int, total: int, key: str) -> list[dict]:
    vc = series.value_counts().head(n)
    return [{key: k, "n": int(v), "pct": v / total if total else 0.0} for k, v in vc.items()]


def kpis(events: pd.DataFrame, top_n: int = 10) -> dict:
    ev = prepare(events)
    s = sessions_table(ev)
    n_sessions = len(s)
    searches = ev[ev["name"] == "search"]
    verdicts = ev[ev["name"] == "verdict_view"]
    clicks = ev[ev["name"] == "steam_click"]
    features = ev[ev["name"] == "feature_use"]

    zero = searches["props"].apply(lambda p: p.get("results") == 0)
    verdict_of = verdicts["props"].apply(lambda p: p.get("verdict"))
    click_verdict = clicks["props"].apply(lambda p: p.get("verdict"))
    feat_sessions = (features.assign(f=features["props"].apply(lambda p: p.get("feature")))
                     .drop_duplicates(["session", "f"])["f"])

    by_verdict = []
    for v in ["compra ya", "espera"]:
        nv = int((verdict_of == v).sum())
        nc = int((click_verdict == v).sum())
        by_verdict.append({"veredicto": v, "vistos": nv, "pct_vistos": nv / len(verdicts) if len(verdicts) else 0.0,
                           "clics_steam": nc, "tasa_clic": nc / nv if nv else 0.0})

    days = daily(ev, s)
    return {
        "periodo": [str(ev["day"].min()), str(ev["day"].max())],
        "resumen": {
            "visitas": int((ev["name"] == "page_view").sum()),
            "unicos_dia_medio": float(days["unicos"].mean()),
            "sesiones": n_sessions,
            "busquedas_por_sesion": float(s["n_search"].mean()),
            "veredictos_por_sesion": float(s["n_verdict_view"].mean()),
            "duracion_mediana_s": float(s.loc[~s["bounce"], "duration_s"].median()) if (~s["bounce"]).any() else 0.0,
            "rebote": float(s["bounce"].mean()),
            "busquedas_sin_resultado": float(zero.mean()) if len(zero) else 0.0,
            "clic_steam_por_veredicto": len(clicks) / len(verdicts) if len(verdicts) else 0.0,
        },
        "diario": [{"dia": str(k), **{c: int(v) for c, v in row.items()}} for k, row in days.iterrows()],
        "embudo": funnel(s),
        "juegos_top": _top(verdicts["appid"].dropna().astype(int), top_n, len(verdicts), "appid"),
        "funciones_top": _top(feat_sessions.dropna(), top_n, n_sessions, "funcion"),
        "veredictos": by_verdict,
        "procedencia": _top(s["referrer"].fillna("directo"), top_n, n_sessions, "origen"),
        "dispositivo": _top(s["device"].fillna("desconocido"), top_n, n_sessions, "dispositivo"),
        "pais": _top(ev.drop_duplicates("session")["country"].fillna("??"), top_n, n_sessions, "pais"),
        "semana_vs_anterior": week_over_week(days),
    }


def week_over_week(days: pd.DataFrame) -> dict:
    """Últimos 7 días frente a los 7 anteriores (rellenando días sin datos con 0)."""
    if days.empty:
        return {}
    idx = pd.date_range(min(days.index), max(days.index), freq="D").date
    d = days.reindex(idx, fill_value=0)
    last, prev = d.iloc[-7:].sum(), d.iloc[-14:-7].sum()
    return {c: {"ultimos_7": int(last[c]), "anteriores_7": int(prev[c]),
                "cambio": (last[c] / prev[c] - 1) if prev[c] else None}
            for c in d.columns}


__all__ = ["visitor_id", "prepare", "sessions_table", "daily", "funnel", "kpis", "week_over_week",
           "SESSION_GAP", "FUNNEL"]
