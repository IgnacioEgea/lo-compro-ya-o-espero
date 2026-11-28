"""Catálogo inicial: juegos de pago más populares según SteamSpy (API pública).

SteamSpy pide no superar 1 petición/s, y 1 por minuto para request=all.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path

from .http import Throttle, make_session

URL = "https://steamspy.com/api.php"
FIELDS = ["appid", "name", "developer", "publisher", "ccu", "owners", "initialprice"]


@dataclass
class CatalogEntry:
    appid: int
    name: str
    developer: str
    publisher: str
    ccu: int
    owners: str
    initialprice: int  # céntimos en USD, según SteamSpy


def build_catalog(size: int = 500, pages: int = 2, session=None) -> list[CatalogEntry]:
    """Descarga `pages` páginas de request=all (1000 juegos cada una, ordenadas por
    propietarios), descarta los gratuitos y se queda con los `size` de más jugadores
    concurrentes (ccu)."""
    session = session or make_session()
    throttle = Throttle(61)
    games: dict[int, dict] = {}
    for page in range(pages):
        throttle.wait()
        r = session.get(URL, params={"request": "all", "page": page}, timeout=60)
        r.raise_for_status()
        games.update({int(k): v for k, v in r.json().items()})
    paid = [g for g in games.values() if int(g.get("initialprice") or 0) > 0]
    paid.sort(key=lambda g: int(g.get("ccu") or 0), reverse=True)
    return [
        CatalogEntry(int(g["appid"]), g.get("name", ""), g.get("developer", ""),
                     g.get("publisher", ""), int(g.get("ccu") or 0),
                     g.get("owners", ""), int(g.get("initialprice") or 0))
        for g in paid[:size]
    ]


def save_catalog(entries: list[CatalogEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(asdict(e) for e in entries)


def load_appids(path: Path) -> list[int]:
    with path.open(encoding="utf-8") as f:
        return [int(row["appid"]) for row in csv.DictReader(f)]
