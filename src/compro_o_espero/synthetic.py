"""Histórico de precios SINTÉTICO para desarrollar el modelo sin la API de ITAD.

Todo lo que sale de aquí es inventado, salvo las fechas de las rebajas de Steam,
que vienen del calendario real (`data/steam_sales_calendar.csv`). Sirve para que el
pipeline funcione de punta a punta; las métricas que se obtengan con estos datos
dicen si el código funciona, no cómo de bien predice en la realidad.

Qué intenta imitar (reglas simplificadas de cómo rebaja Steam):
- Cada editora tiene un estilo (`STYLES`): con qué frecuencia entra en las rebajas
  de temporada, en las menores (Año Nuevo Lunar, Halloween, festivales temáticos),
  cuántas ofertas propias hace al año y cómo de hondos son sus descuentos.
- Cada juego varía alrededor del estilo de su editora (más o menos "rebajón").
- Tras el lanzamiento hay un periodo de gracia sin descuentos.
- El descuento crece con la antigüedad del juego, suele repetir el anterior y se
  ajusta a los porcentajes típicos de Steam (10, 15, 20, 25, 33, 40, 50...).
- Las rebajas de verano e invierno son más profundas que las ofertas sueltas.
- Las ofertas fuera de calendario respetan un periodo de espera de 28 días tras la
  anterior (Steam exige algo parecido; el detalle exacto es una suposición).
- Rebajas de editora: varios juegos de la misma editora a la vez.
- Bajadas permanentes del precio base con los años.

El resultado tiene el mismo esquema que el historial de ITAD (ver `history.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .history import GAMES_COLUMNS, HISTORY_COLUMNS
from .sales_calendar import SaleEvent, load_calendar

STEAM_CUTS = np.array([10, 15, 20, 25, 30, 33, 35, 40, 45, 50, 55, 60, 65, 66, 70, 75, 80, 85, 90])
DATA_START = date(2015, 1, 1)


@dataclass(frozen=True)
class PublisherStyle:
    name: str
    weight: float             # proporción de editoras con este estilo
    p_seasonal: float         # prob. de entrar en una rebaja de verano/invierno
    p_minor: float            # Año Nuevo Lunar, Halloween, Black Friday
    p_themed: float           # festivales temáticos
    deals_per_year: float     # ofertas propias fuera de calendario
    publisher_sales_per_year: float
    grace_days: tuple[int, int]   # días sin rebajas tras el lanzamiento
    cut_start: float          # % de la primera rebaja
    cut_growth: float         # puntos de descuento más por año de antigüedad
    cut_cap: float
    prices: tuple[float, ...]
    p_price_drop_per_year: float


STYLES = (
    PublisherStyle("agresiva", 0.25, 0.92, 0.65, 0.15, 3.0, 2.0, (45, 150), 30, 8, 85,
                   (29.99, 39.99, 49.99, 59.99, 69.99), 0.10),
    PublisherStyle("conservadora", 0.15, 0.45, 0.10, 0.02, 0.3, 0.5, (300, 720), 15, 4, 50,
                   (49.99, 59.99, 69.99), 0.04),
    PublisherStyle("indie_activa", 0.30, 0.85, 0.50, 0.35, 2.0, 1.0, (20, 120), 20, 7, 80,
                   (9.99, 14.99, 19.99, 24.99), 0.06),
    PublisherStyle("indie_tranquila", 0.22, 0.60, 0.20, 0.10, 0.5, 0.3, (90, 365), 15, 5, 60,
                   (9.99, 14.99, 19.99, 24.99, 29.99), 0.05),
    PublisherStyle("casi_nunca", 0.08, 0.06, 0.0, 0.0, 0.05, 0.0, (365, 1000), 10, 3, 30,
                   (19.99, 39.99, 59.99), 0.02),
)

# Multiplicador de participación según el tipo de evento.
EVENT_KIND = {
    "summer": ("seasonal", 1.0, 5), "winter": ("seasonal", 1.0, 5),
    "autumn": ("seasonal", 0.85, 0), "spring": ("seasonal", 0.6, -5),
    "lunar_new_year": ("minor", 1.0, -5), "halloween": ("minor", 0.8, -5),
    "black_friday": ("minor", 0.8, 0), "themed_fest": ("themed", 1.0, -5),
}  # tipo -> (grupo, multiplicador de prob., bonus de descuento)


def _snap_cut(x: float, cap: float) -> int:
    x = float(np.clip(x, 10, max(10, cap)))
    allowed = STEAM_CUTS[STEAM_CUTS <= max(10, cap)]
    return int(allowed[np.argmin(np.abs(allowed - x))])


def _snap_price(x: float) -> float:
    return max(0.99, round(np.floor(x) + 0.99, 2) if x >= 1 else 0.99)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class _Game:
    """Estado diario de un juego mientras se le aplican eventos."""

    def __init__(self, rng, appid, publisher, style: PublisherStyle, release: date,
                 start: date, end: date):
        self.rng, self.appid, self.publisher, self.style = rng, appid, publisher, style
        self.release, self.start, self.end = release, start, end
        self.n = (end - start).days + 1
        self.cut = np.zeros(self.n, dtype=np.int16)
        self.regular = np.full(self.n, rng.choice(style.prices), dtype=float)
        self.grace_end = release + timedelta(days=int(rng.integers(*style.grace_days)))
        # Rasgos propios del juego alrededor del estilo de la editora.
        self.eager = rng.normal(0, 0.8)          # en logit
        self.depth = rng.normal(0, 6)            # puntos de descuento
        self.deal_mult = float(rng.lognormal(0, 0.5))
        self.last_cut: int | None = None
        self.last_sale_end: date | None = None

    def idx(self, d: date) -> int:
        return (d - self.start).days

    def free(self, a: date, b: date, cooldown: int = 0) -> bool:
        lo, hi = self.idx(a) - cooldown, self.idx(b) + cooldown
        lo, hi = max(lo, 0), min(hi, self.n - 1)
        return lo <= hi and not self.cut[lo:hi + 1].any()

    def pick_cut(self, d: date, bonus: float) -> int:
        age_years = max(0.0, (d - self.release).days / 365.25)
        s = self.style
        target = s.cut_start + s.cut_growth * age_years + self.depth + bonus + self.rng.normal(0, 5)
        if self.last_cut is not None and self.rng.random() < 0.45:
            target = self.last_cut + bonus  # Steam: se repite mucho el mismo descuento
        cut = _snap_cut(target, s.cut_cap + max(0, self.depth))
        if self.last_cut is not None:
            cut = max(cut, _snap_cut(self.last_cut - 10, s.cut_cap + max(0, self.depth)))
        return cut

    def apply(self, a: date, b: date, cut: int) -> None:
        a, b = max(a, self.start), min(b, self.end)
        if a > b:
            return
        self.cut[self.idx(a):self.idx(b) + 1] = cut
        self.last_cut, self.last_sale_end = cut, b

    def eligible(self, d: date) -> bool:
        return d >= self.grace_end and self.start <= d <= self.end


def _apply_calendar(g: _Game, events: list[SaleEvent]) -> None:
    s = g.style
    for e in events:
        if e.event_type not in EVENT_KIND or not g.eligible(e.start):
            continue
        group, mult, bonus = EVENT_KIND[e.event_type]
        base = {"seasonal": s.p_seasonal, "minor": s.p_minor, "themed": s.p_themed}[group]
        p = _sigmoid(_logit(base * mult) + g.eager)
        if group == "themed":
            p *= 0.5  # solo juegos del género del festival
        if g.rng.random() < p and g.free(e.start, e.end):
            g.apply(e.start, e.end, g.pick_cut(e.start, bonus))


def _apply_deals(g: _Game) -> None:
    """Ofertas propias del juego (semanales, de mitad de semana, de fin de semana)."""
    rate = g.style.deals_per_year * g.deal_mult
    years = g.n / 365.25
    for _ in range(g.rng.poisson(rate * years)):
        a = g.start + timedelta(days=int(g.rng.integers(0, g.n)))
        dur = int(g.rng.choice([3, 4, 7, 7, 7, 14]))
        b = a + timedelta(days=dur - 1)
        if g.eligible(a) and g.free(a, b, cooldown=28):
            g.apply(a, b, g.pick_cut(a, -5))


def _apply_publisher_sales(games: list[_Game], rng, start: date, end: date) -> None:
    if not games:
        return
    style = games[0].style
    n_days = (end - start).days + 1
    for _ in range(rng.poisson(style.publisher_sales_per_year * n_days / 365.25)):
        a = start + timedelta(days=int(rng.integers(0, n_days)))
        b = a + timedelta(days=6)
        for g in games:
            if g.eligible(a) and rng.random() < 0.8 and g.free(a, b, cooldown=14):
                g.apply(a, b, g.pick_cut(a, 0))


def _apply_price_drops(g: _Game) -> None:
    p_day = g.style.p_price_drop_per_year / 365.25
    drops = 0
    for i in range(g.n):
        d = g.start + timedelta(days=i)
        if drops >= 2 or (d - g.release).days < 540:
            continue
        if g.cut[i] == 0 and g.rng.random() < p_day:
            new = _snap_price(g.regular[i] * (1 - g.rng.choice([0.25, 0.33, 0.5])))
            g.regular[i:] = new
            drops += 1


def generate(n_games: int = 300, n_publishers: int = 60, seed: int = 7,
             end: date = date(2026, 11, 27), events: list[SaleEvent] | None = None
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve (historial, juegos, verdad).

    `verdad` guarda los parámetros ocultos (estilo de editora, rasgos del juego) para
    analizar el modelo; no se usa como feature.
    """
    rng = np.random.default_rng(seed)
    events = [e for e in (events if events is not None else load_calendar())
              if e.has_discounts and e.start <= end]
    weights = np.array([s.weight for s in STYLES])
    pub_styles = rng.choice(len(STYLES), size=n_publishers, p=weights / weights.sum())
    pub_names = [f"Editora {i:02d}" for i in range(n_publishers)]
    # Pocas editoras grandes con muchos juegos, muchas pequeñas.
    pub_weights = rng.zipf(1.6, n_publishers).astype(float).clip(max=40)
    release_lo, release_hi = date(2010, 1, 1), end - timedelta(days=150)
    span = (release_hi - release_lo).days

    by_pub: dict[int, list[_Game]] = {}
    for i in range(n_games):
        p = int(rng.choice(n_publishers, p=pub_weights / pub_weights.sum()))
        release = release_lo + timedelta(days=int(rng.integers(0, span)))
        start = max(release, DATA_START)
        g = _Game(rng, 9_000_000 + i, pub_names[p], STYLES[pub_styles[p]], release, start, end)
        by_pub.setdefault(p, []).append(g)

    games = [g for gs in by_pub.values() for g in gs]
    for g in games:
        _apply_calendar(g, events)
    for gs in by_pub.values():
        _apply_publisher_sales(gs, rng, DATA_START, end)
    for g in games:
        _apply_deals(g)
        _apply_price_drops(g)

    hist_rows, game_rows, truth_rows = [], [], []
    for g in sorted(games, key=lambda g: g.appid):
        price = np.round(g.regular * (1 - g.cut / 100), 2)
        change = np.ones(g.n, dtype=bool)
        change[1:] = (g.cut[1:] != g.cut[:-1]) | (g.regular[1:] != g.regular[:-1])
        for i in np.flatnonzero(change):
            d = g.start + timedelta(days=int(i))
            hist_rows.append((g.appid, f"{d.isoformat()}T18:00:00+00:00", "Steam",
                              float(price[i]), float(g.regular[i]), int(g.cut[i]), "EUR"))
        game_rows.append((g.appid, f"Juego sintético {g.appid - 9_000_000:03d}",
                          g.publisher, g.release.isoformat()))
        truth_rows.append({"appid": g.appid, "publisher": g.publisher, "style": g.style.name,
                           "eager": g.eager, "depth": g.depth, "deal_mult": g.deal_mult,
                           "grace_end": g.grace_end.isoformat()})
    history = pd.DataFrame(hist_rows, columns=HISTORY_COLUMNS)
    games_df = pd.DataFrame(game_rows, columns=GAMES_COLUMNS)
    return history, games_df, pd.DataFrame(truth_rows)
