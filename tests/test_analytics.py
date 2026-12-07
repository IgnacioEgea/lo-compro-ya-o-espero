import pandas as pd
import pytest

from compro_o_espero import analytics as A
from compro_o_espero import synthetic_usage


def ev(minute, visitor, name, appid=None, **props):
    return {"ts": pd.Timestamp("2026-12-01 10:00", tz="UTC") + pd.Timedelta(minutes=minute),
            "visitor": visitor, "name": name, "path": "/", "referrer": None, "device": "mobile",
            "country": "ES", "appid": appid, "props": props}


@pytest.fixture
def toy():
    return pd.DataFrame([
        # a: entra, busca, ve veredicto "compra ya", va a Steam
        ev(0, "a", "page_view"), ev(1, "a", "search", results=3),
        ev(2, "a", "verdict_view", 10, verdict="compra ya"), ev(3, "a", "feature_use", 10, feature="grafico_precio"),
        ev(4, "a", "steam_click", 10, verdict="compra ya"),
        # a vuelve 2 h después: sesión nueva, solo mira
        ev(120, "a", "page_view"),
        # b: busca sin resultados
        ev(5, "b", "page_view"), ev(6, "b", "search", results=0),
        # c: llega por enlace al veredicto y va a Steam sin buscar
        ev(7, "c", "page_view"), ev(7, "c", "verdict_view", 20, verdict="espera"),
        ev(8, "c", "steam_click", 20, verdict="espera"),
    ])


def test_visitor_id_is_anonymous_and_daily():
    a = A.visitor_id("1.2.3.4", "ua", "sal-1")
    assert a == A.visitor_id("1.2.3.4", "ua", "sal-1")
    assert a != A.visitor_id("1.2.3.4", "ua", "sal-2")      # otro día, otro id
    assert "1.2.3.4" not in a and len(a) == 16


def test_sessions_split_by_inactivity(toy):
    s = A.sessions_table(A.prepare(toy))
    assert len(s) == 4
    assert s["bounce"].sum() == 1


def test_funnel_requires_previous_steps(toy):
    f = {x["evento"]: x["sesiones"] for x in A.funnel(A.sessions_table(A.prepare(toy)))}
    assert f == {"page_view": 4, "search": 2, "verdict_view": 1, "steam_click": 1}


def test_kpis(toy):
    k = A.kpis(toy)
    r = k["resumen"]
    assert r["visitas"] == 4 and r["sesiones"] == 4
    assert r["busquedas_sin_resultado"] == 0.5
    assert r["clic_steam_por_veredicto"] == 1.0
    v = {x["veredicto"]: x for x in k["veredictos"]}
    assert v["espera"]["tasa_clic"] == 1.0 and v["compra ya"]["vistos"] == 1
    assert k["funciones_top"][0] == {"funcion": "grafico_precio", "n": 1, "pct": 0.25}
    assert k["diario"][0]["unicos"] == 3


def test_unknown_event_rejected(toy):
    with pytest.raises(ValueError):
        A.prepare(pd.concat([toy, pd.DataFrame([ev(9, "d", "click_raro")])]))


def test_synthetic_events_shape():
    e = synthetic_usage.events(end=pd.Timestamp("2026-10-20").date())
    k = A.kpis(e)
    assert k["periodo"][1] <= "2026-10-20"
    steps = [x["sesiones"] for x in k["embudo"]]
    assert steps == sorted(steps, reverse=True)
    v = {x["veredicto"]: x["tasa_clic"] for x in k["veredictos"]}
    assert v["compra ya"] > v["espera"]
