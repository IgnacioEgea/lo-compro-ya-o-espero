import csv

import pytest
import responses

from compro_o_espero import catalog, itad, steam


@responses.activate
def test_steam_current_prices_eur_and_free():
    responses.get(steam.URL, json={
        "1091500": {"success": True, "data": {"price_overview": {
            "currency": "EUR", "initial": 5999, "final": 2999, "discount_percent": 50}}},
        "570": {"success": True, "data": []},  # gratuito: Steam devuelve lista vacía
    })
    prices = steam.SteamStore(min_interval=0).current_prices([1091500, 570])
    assert prices[0].final == 29.99 and prices[0].currency == "EUR"
    assert prices[0].discount_percent == 50
    assert prices[1].is_free_or_unavailable
    assert "cc=es" in responses.calls[0].request.url


def test_itad_requires_key(monkeypatch):
    monkeypatch.delenv("ITAD_API_KEY", raising=False)
    monkeypatch.setattr(itad, "load_dotenv", lambda: None)
    with pytest.raises(itad.MissingApiKey):
        itad.ITADClient()


@responses.activate
def test_itad_lookup_and_history():
    responses.get(f"{itad.BASE_URL}/games/lookup/v1",
                  json={"found": True, "game": {"id": "abc", "title": "Cyberpunk 2077"}})
    responses.get(f"{itad.BASE_URL}/games/history/v2", json=[{
        "timestamp": "2023-06-29T17:00:00+02:00",
        "shop": {"id": 61, "name": "Steam"},
        "deal": {"price": {"amount": 29.99, "currency": "EUR"},
                 "regular": {"amount": 59.99, "currency": "EUR"}, "cut": 50},
    }])
    c = itad.ITADClient(api_key="test", min_interval=0)
    game = c.lookup_steam_appid(1091500)
    hist = c.price_history(game["id"])
    assert hist[0].cut == 50 and hist[0].currency == "EUR"
    url = responses.calls[1].request.url
    assert "country=ES" in url and "shops=61" in url and "key=test" in url


@responses.activate
def test_catalog_excludes_free_and_sorts_by_ccu(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "Throttle", lambda s: type("T", (), {"wait": lambda self: None})())
    responses.get(catalog.URL, json={
        "570": {"appid": 570, "name": "Dota 2", "ccu": 600000, "initialprice": "0"},
        "1": {"appid": 1, "name": "A", "ccu": 10, "initialprice": "1999"},
        "2": {"appid": 2, "name": "B", "ccu": 500, "initialprice": "999"},
    })
    entries = catalog.build_catalog(size=10, pages=1)
    assert [e.appid for e in entries] == [2, 1]
    path = tmp_path / "catalog.csv"
    catalog.save_catalog(entries, path)
    assert catalog.load_appids(path) == [2, 1]
