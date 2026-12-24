"""Ședințele NYSE și seriile întârziate. Referința: programul oficial NYSE 2026–2028; prețuri sintetice."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from analytics.us_sessions import close_time, is_session, last_closed_session, nyse_holidays, stale_notice, stale_series

RO = ZoneInfo("Europe/Bucharest")


@pytest.mark.parametrize("year,days", [
    (2026, ["01-01", "01-19", "02-16", "04-03", "05-25", "06-19", "07-03", "09-07", "11-26", "12-25"]),
    (2027, ["01-01", "01-18", "02-15", "03-26", "05-31", "06-18", "07-05", "09-06", "11-25", "12-24"]),
    (2028, ["01-17", "02-21", "04-14", "05-29", "06-19", "07-04", "09-04", "11-23", "12-25"]),   # 1 ian. sâmbătă
])
def test_sarbatorile_oficiale(year, days):
    assert sorted(nyse_holidays(year)) == [date.fromisoformat(f"{year}-{d}") for d in days]


def test_inchiderile_la_13():
    for d in (date(2026, 11, 27), date(2026, 12, 24), date(2027, 11, 26), date(2028, 7, 3), date(2028, 11, 24)):
        assert is_session(d) and close_time(d).hour == 13
    assert close_time(date(2026, 12, 23)).hour == 16
    assert not is_session(date(2026, 7, 3)) and not is_session(date(2027, 12, 24))


@pytest.mark.parametrize("when,expected", [
    (datetime(2026, 12, 23, 15, 34, tzinfo=RO), date(2026, 12, 22)),    # cazul real, înainte de deschidere
    (datetime(2026, 12, 23, 16, 43, tzinfo=RO), date(2026, 12, 22)),    # în timpul ședinței
    (datetime(2026, 12, 23, 23, 10, tzinfo=RO), date(2026, 12, 22)),    # la 10 minute după închidere
    (datetime(2026, 12, 23, 23, 30, tzinfo=RO), date(2026, 12, 23)),
    (datetime(2026, 12, 24, 20, 29, tzinfo=RO), date(2026, 12, 23)),    # zi scurtă: închide la 20:00 RO
    (datetime(2026, 12, 24, 20, 30, tzinfo=RO), date(2026, 12, 24)),
    (datetime(2026, 12, 28, 10, 0, tzinfo=RO), date(2026, 12, 24)),     # după Crăciun și weekend
    (datetime(2027, 1, 4, 12, 0, tzinfo=RO), date(2026, 12, 31)),       # peste an
    (datetime(2026, 3, 9, 22, 30, tzinfo=RO), date(2026, 3, 9)),        # SUA la ora de vară, România nu
])
def test_ultima_sedinta(when, expected):
    assert last_closed_session(when) == expected


NOW = datetime(2026, 12, 23, 15, 34, tzinfo=RO)
IDX = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])


def test_rand_lipsa_e_semnalat():
    idx = pd.DataFrame({"^GSPC": [100.0, np.nan, np.nan], "^IXIC": [200.0, np.nan, np.nan]}, index=IDX)
    ok = pd.DataFrame({"RSP": [1.0, 2.0, np.nan], "SPY": [1.0, 2.0, 3.0]}, index=IDX)      # 23.12 = ședința în curs
    expected, stale = stale_series({"indici": idx, "lățime": ok}, NOW)
    assert expected == date(2026, 12, 22)
    assert stale == [("indici", ["^GSPC", "^IXIC"], date(2026, 12, 21))]
    note = stale_notice(expected, stale)
    assert "22.12.2026" in note and "indici (^GSPC, ^IXIC): 21.12.2026" in note


def test_un_singur_simbol_si_o_serie():
    frame = pd.DataFrame({"XLK": [1.0, np.nan], "XLF": [1.0, 2.0]}, index=IDX[:2])
    ratio = pd.Series([1.0], index=IDX[:1])
    _, stale = stale_series({"sectoare": frame, "credit HYG/IEF": ratio}, NOW)
    assert stale == [("sectoare", ["XLK"], date(2026, 12, 21)), ("credit HYG/IEF", [""], date(2026, 12, 21))]
    assert "credit HYG/IEF: 21.12.2026" in stale_notice(date(2026, 12, 22), stale)


def test_la_zi_sau_fara_date_nu_apare_nimic():
    ok = pd.DataFrame({"SPY": [1.0, 2.0]}, index=IDX[:2])
    empty = pd.DataFrame({"SPY": [np.nan]}, index=IDX[:1])
    expected, stale = stale_series({"a": ok, "b": None, "c": pd.DataFrame(), "d": empty, "e": pd.Series(dtype=float)}, NOW)
    assert stale == [] and stale_notice(expected, stale) is None
