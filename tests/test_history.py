from datetime import date

from compro_o_espero.history import daily_states, points_to_frame
from compro_o_espero.itad import PricePoint


def pp(ts, price, regular, cut):
    return PricePoint(ts, "Steam", price, regular, cut, "EUR")


def test_itad_points_expand_to_daily_states():
    # ITAD devuelve el más reciente primero; el orden no debe importar.
    points = [
        pp("2024-01-10T18:00:00+00:00", 20.0, 20.0, 0),
        pp("2024-01-05T18:00:00+00:00", 10.0, 20.0, 50),
        pp("2024-01-05T09:00:00+00:00", 15.0, 20.0, 25),  # mismo día: gana el último
        pp("2024-01-01T18:00:00+00:00", 20.0, 20.0, 0),
    ]
    d = daily_states(points_to_frame(42, points), date(2024, 1, 12))
    assert len(d) == 12 and (d["appid"] == 42).all()
    cuts = d.set_index(d["date"].dt.day)["cut"]
    assert cuts[4] == 0 and cuts[5] == 50 and cuts[9] == 50 and cuts[10] == 0 and cuts[12] == 0


def test_daily_states_ignores_changes_after_end():
    points = [pp("2024-01-01T18:00:00+00:00", 20.0, 20.0, 0),
              pp("2024-02-01T18:00:00+00:00", 10.0, 20.0, 50)]
    d = daily_states(points_to_frame(1, points), date(2024, 1, 31))
    assert d["cut"].max() == 0 and d["date"].max().day == 31
