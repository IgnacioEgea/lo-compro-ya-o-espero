"""Precio actual en la tienda de Steam (endpoint appdetails, región ES -> EUR).

Endpoint no documentado oficialmente; límite aproximado de 200 peticiones / 5 min.
Con filters=price_overview acepta varios appids por petición.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

from .http import Throttle, make_session

URL = "https://store.steampowered.com/api/appdetails"


@dataclass
class SteamPrice:
    date: str
    appid: int
    currency: str | None
    initial: float | None  # precio base
    final: float | None  # precio con descuento
    discount_percent: int | None
    is_free_or_unavailable: bool


def _chunks(seq: list[int], n: int):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


class SteamStore:
    def __init__(self, country: str = "es", batch_size: int = 50,
                 min_interval: float = 1.6, session=None):
        self.country = country
        self.batch_size = batch_size
        self.session = session or make_session()
        self.throttle = Throttle(min_interval)

    def current_prices(self, appids: Iterable[int], today: date | None = None) -> list[SteamPrice]:
        today_s = (today or date.today()).isoformat()
        out: list[SteamPrice] = []
        for chunk in _chunks(list(appids), self.batch_size):
            self.throttle.wait()
            r = self.session.get(URL, params={
                "appids": ",".join(map(str, chunk)),
                "cc": self.country,
                "filters": "price_overview",
            }, timeout=30)
            r.raise_for_status()
            data = r.json() or {}
            for appid in chunk:
                entry = data.get(str(appid)) or {}
                po = entry.get("data") if entry.get("success") else None
                po = po.get("price_overview") if isinstance(po, dict) else None
                if po:
                    out.append(SteamPrice(today_s, appid, po["currency"],
                                          po["initial"] / 100, po["final"] / 100,
                                          po["discount_percent"], False))
                else:
                    out.append(SteamPrice(today_s, appid, None, None, None, None, True))
        return out
