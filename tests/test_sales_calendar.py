from collections import Counter
from datetime import date, timedelta

import pytest

from compro_o_espero import sales_calendar as sc

VALID_TYPES = {"summer", "winter", "autumn", "spring", "lunar_new_year", "halloween",
               "black_friday", "themed_fest", "next_fest"}


@pytest.fixture(scope="module")
def events():
    return sc.load_calendar()


# --- Integridad del CSV -----------------------------------------------------

def test_csv_rows_are_well_formed(events):
    assert len(events) > 100
    assert len({e.event_id for e in events}) == len(events)
    for e in events:
        assert e.event_type in VALID_TYPES, e.event_id
        assert e.status in {"verificada", "anunciada", "inferida"}, e.event_id
        assert e.source, e.event_id
        assert 1 <= e.length_days <= 21, e.event_id


def test_one_summer_and_winter_sale_per_year_2015_2026(events):
    for kind in ("summer", "winter"):
        years = Counter(e.start.year for e in events if e.event_type == kind)
        for y in range(2015, 2027):
            assert years[y] == 1, (kind, y)


def test_seasonal_sales_do_not_overlap(events):
    seasonal = sorted((e for e in events if e.is_seasonal), key=lambda e: e.start)
    for a, b in zip(seasonal, seasonal[1:]):
        assert a.end < b.start, (a.event_id, b.event_id)


def test_summer_sale_falls_in_june_july(events):
    for e in events:
        if e.event_type == "summer":
            assert e.start.month == 6 and e.end.month in (6, 7), e.event_id


# --- Features con un calendario pequeño y controlado ------------------------

def ev(eid, kind, start, end, status="verificada"):
    return sc.SaleEvent(eid, eid, kind, date.fromisoformat(start), date.fromisoformat(end),
                        status, "test")


TOY = [
    ev("summer24", "summer", "2024-06-27", "2024-07-11"),
    ev("fest24", "themed_fest", "2024-07-29", "2024-08-05"),
    ev("nextfest24", "next_fest", "2024-10-14", "2024-10-21"),
    ev("autumn24", "autumn", "2024-11-27", "2024-12-04"),
    ev("winter24", "winter", "2024-12-19", "2025-01-02", "anunciada"),
]


def test_features_inside_big_sale():
    f = sc.calendar_features(date(2024, 6, 27), TOY)
    assert f["in_big_sale"] and f["in_seasonal_sale"] and f["in_discount_event"]
    assert f["active_event_type"] == "summer"
    assert f["seasonal_sale_day"] == 1
    # La siguiente es la de otoño, no la de verano en curso.
    assert f["next_seasonal_type"] == "autumn"
    assert f["days_to_next_seasonal"] == (date(2024, 11, 27) - date(2024, 6, 27)).days


def test_last_day_of_sale_still_counts():
    f = sc.calendar_features(date(2024, 7, 11), TOY)
    assert f["in_big_sale"] and f["seasonal_sale_day"] == 15


def test_features_between_sales():
    d = date(2024, 9, 1)
    f = sc.calendar_features(d, TOY)
    assert not f["in_discount_event"] and f["active_event_type"] == "none"
    assert f["days_to_next_seasonal"] == 87
    assert f["days_to_next_big"] == (date(2024, 12, 19) - d).days
    assert f["days_since_last_seasonal"] == (d - date(2024, 7, 11)).days
    # Next Fest no tiene descuentos: el próximo evento con descuentos es otoño.
    assert f["days_to_next_discount_event"] == 87


def test_next_fest_is_not_a_discount_event():
    f = sc.calendar_features(date(2024, 10, 15), TOY)
    assert not f["in_discount_event"] and f["active_event_type"] == "none"


def test_themed_fest_counts_as_discount_but_not_seasonal():
    f = sc.calendar_features(date(2024, 8, 1), TOY)
    assert f["in_discount_event"] and not f["in_seasonal_sale"]
    assert f["active_event_type"] == "themed_fest" and f["seasonal_sale_day"] == 0


def test_beyond_calendar_returns_none():
    f = sc.calendar_features(date(2025, 3, 1), TOY)
    assert f["days_to_next_seasonal"] is None and f["next_seasonal_type"] == "unknown"
    assert f["days_since_last_seasonal"] == (date(2025, 3, 1) - date(2025, 1, 2)).days


def test_status_of_next_sale_is_exposed():
    f = sc.calendar_features(date(2024, 12, 10), TOY)
    assert f["next_seasonal_status"] == "anunciada"


def test_features_for_dates_with_real_calendar(events):
    start = date(2026, 11, 28)
    rows = sc.features_for_dates([start + timedelta(days=i) for i in range(40)], events)
    winter = [r for r in rows if r["active_event_type"] == "winter"]
    assert winter and winter[0]["date"] == "2026-12-17"
    assert rows[0]["next_seasonal_type"] == "winter"
    assert rows[0]["days_to_next_big"] == 19
