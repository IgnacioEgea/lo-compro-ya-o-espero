"""Cliente mínimo de la API de IsThereAnyDeal (https://docs.isthereanydeal.com/).

La clave se lee de la variable de entorno ITAD_API_KEY (o de un fichero .env).
Límite oficial: 1000 peticiones / 5 min -> por defecto esperamos 0,4 s entre llamadas.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

from .http import Throttle, make_session

BASE_URL = "https://api.isthereanydeal.com"
STEAM_SHOP_ID = 61  # id de Steam en ITAD; se comprueba en la primera llamada real


class MissingApiKey(RuntimeError):
    pass


@dataclass
class PricePoint:
    timestamp: str  # ISO 8601
    shop: str
    price: float
    regular: float
    cut: int  # % de descuento
    currency: str


class ITADClient:
    def __init__(self, api_key: str | None = None, country: str = "ES",
                 min_interval: float = 0.4, session=None):
        load_dotenv()
        self.api_key = api_key or os.environ.get("ITAD_API_KEY")
        if not self.api_key:
            raise MissingApiKey(
                "Falta ITAD_API_KEY. Copia .env.example a .env y pon tu clave."
            )
        self.country = country
        self.session = session or make_session()
        self.throttle = Throttle(min_interval)

    def _get(self, path: str, **params) -> Any:
        self.throttle.wait()
        params["key"] = self.api_key
        r = self.session.get(f"{BASE_URL}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def lookup_steam_appid(self, appid: int) -> dict | None:
        """Devuelve {'id', 'slug', 'title', ...} del juego en ITAD, o None."""
        data = self._get("/games/lookup/v1", appid=appid)
        return data.get("game") if data.get("found") else None

    def price_history(self, itad_id: str, since: datetime | None = None,
                      shops: tuple[int, ...] = (STEAM_SHOP_ID,)) -> list[PricePoint]:
        """Registro de cambios de precio (más reciente primero, según ITAD)."""
        params: dict[str, Any] = {
            "id": itad_id,
            "country": self.country,
            "shops": ",".join(str(s) for s in shops),
        }
        if since:
            params["since"] = since.isoformat()
        rows = self._get("/games/history/v2", **params)
        return [
            PricePoint(
                timestamp=row["timestamp"],
                shop=row["shop"]["name"],
                price=row["deal"]["price"]["amount"],
                regular=row["deal"]["regular"]["amount"],
                cut=row["deal"]["cut"],
                currency=row["deal"]["price"]["currency"],
            )
            for row in rows
        ]
