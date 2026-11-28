"""Calendario de rebajas de Steam y features derivadas para el modelo.

Fuente: data/steam_sales_calendar.csv (una fila por evento, con su fuente y un
estado: 'verificada', 'anunciada' o 'inferida').

Convenciones
- Fechas en día natural; start_date y end_date son inclusivas. Valve abre y cierra
  los eventos a las 10:00 hora del Pacífico (19:00 en España), así que el día de
  fin aún hay descuentos durante buena parte de la jornada.
- Tipos de evento: summer, winter, autumn, spring (rebajas de temporada),
  lunar_new_year, halloween, black_friday, themed_fest, next_fest.
- Next Fest es un festival de demos: no se cuenta como evento con descuentos.

Fuga de información: "días hasta la próxima rebaja" usa fechas futuras. Es legítimo
porque Valve publica su calendario con 6-12 meses de antelación y las rebajas de
temporada caen cada año en fechas casi fijas, pero conviene recordarlo al validar.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Iterable

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "steam_sales_calendar.csv"

SEASONAL = frozenset({"summer", "winter", "autumn", "spring"})
BIG = frozenset({"summer", "winter"})
NO_DISCOUNT = frozenset({"next_fest"})
# Si coinciden varios eventos, gana el de más peso.
PRIORITY = ["summer", "winter", "autumn", "spring", "lunar_new_year", "black_friday",
            "halloween", "themed_fest", "next_fest"]


@dataclass(frozen=True)
class SaleEvent:
    event_id: str
    name: str
    event_type: str
    start: date
    end: date
    status: str
    source: str
    notes: str = ""

    def contains(self, d: date) -> bool:
        return self.start <= d <= self.end

    @property
    def is_seasonal(self) -> bool:
        return self.event_type in SEASONAL

    @property
    def has_discounts(self) -> bool:
        return self.event_type not in NO_DISCOUNT

    @property
    def length_days(self) -> int:
        return (self.end - self.start).days + 1


def load_calendar(path: Path | str | None = None) -> list[SaleEvent]:
    path = Path(path) if path else DEFAULT_PATH
    return list(_load_cached(str(path)))


@lru_cache(maxsize=4)
def _load_cached(path: str) -> tuple[SaleEvent, ...]:
    with open(path, encoding="utf-8") as f:
        events = [
            SaleEvent(r["event_id"], r["name"], r["event_type"],
                      date.fromisoformat(r["start_date"]), date.fromisoformat(r["end_date"]),
                      r["status"], r["source"], r.get("notes", ""))
            for r in csv.DictReader(f)
        ]
    for e in events:
        if e.end < e.start:
            raise ValueError(f"{e.event_id}: end_date anterior a start_date")
    return tuple(sorted(events, key=lambda e: (e.start, e.event_id)))


def events_on(d: date, events: Iterable[SaleEvent]) -> list[SaleEvent]:
    return [e for e in events if e.contains(d)]


def _next_start(d: date, events: list[SaleEvent], types) -> SaleEvent | None:
    """Próximo evento de esos tipos que empieza después de d (no el que está en curso)."""
    return next((e for e in events if e.event_type in types and e.start > d), None)


def _last_end(d: date, events: list[SaleEvent], types) -> SaleEvent | None:
    past = [e for e in events if e.event_type in types and e.end < d]
    return max(past, key=lambda e: e.end) if past else None


def calendar_features(d: date, events: list[SaleEvent] | None = None) -> dict:
    """Features de calendario para una fecha.

    Los 'days_to_*' son None si el calendario no llega tan lejos (por ejemplo, la
    rebaja de otoño de 2027 aún no tiene fecha).
    """
    events = events if events is not None else load_calendar()
    all_types = {e.event_type for e in events}
    discount_types = all_types - NO_DISCOUNT
    active = [e for e in events_on(d, events) if e.has_discounts]
    active.sort(key=lambda e: PRIORITY.index(e.event_type) if e.event_type in PRIORITY else 99)
    seasonal_now = next((e for e in active if e.is_seasonal), None)

    nxt_seasonal = _next_start(d, events, SEASONAL)
    nxt_big = _next_start(d, events, BIG)
    nxt_any = _next_start(d, events, discount_types)
    last_seasonal = _last_end(d, events, SEASONAL)

    def days(e: SaleEvent | None, attr: str = "start") -> int | None:
        return None if e is None else abs((getattr(e, attr) - d).days)

    return {
        "date": d.isoformat(),
        "in_discount_event": bool(active),
        "in_seasonal_sale": seasonal_now is not None,
        "in_big_sale": any(e.event_type in BIG for e in active),
        "active_event_type": active[0].event_type if active else "none",
        "active_event_id": active[0].event_id if active else "",
        # Día dentro de la rebaja de temporada (1 = primer día), 0 si no hay.
        "seasonal_sale_day": (d - seasonal_now.start).days + 1 if seasonal_now else 0,
        "days_to_next_seasonal": days(nxt_seasonal),
        "next_seasonal_type": nxt_seasonal.event_type if nxt_seasonal else "unknown",
        "days_to_next_big": days(nxt_big),
        "days_to_next_discount_event": days(nxt_any),
        "days_since_last_seasonal": days(last_seasonal, "end"),
        # Útil para filtrar filas con fechas poco fiables.
        "next_seasonal_status": nxt_seasonal.status if nxt_seasonal else "unknown",
    }


def features_for_dates(dates: Iterable[date], events: list[SaleEvent] | None = None) -> list[dict]:
    events = events if events is not None else load_calendar()
    return [calendar_features(d, events) for d in dates]
