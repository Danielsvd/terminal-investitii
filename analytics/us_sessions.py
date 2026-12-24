"""Ultima ședință SUA încheiată (calendarul NYSE) și datele rămase în urma ei. Pur (fără `st.*`, fără rețea).

De ce: pe 23.12.2026, la 15:34, „4. Piață Globală” avea S&P 500, Nasdaq și sectoarele la închiderea din 21.12, deși
ședința din 22.12 se încheiase, fără niciun avertisment. Aici se compară data fiecărei serii cu ședința așteptată.

Calendarul se calculează din regulile NYSE (sărbătorile și închiderile la 13:00), verificat cu programul oficial
2026–2028 (nyse.com/trade/hours-calendars). Limită: închiderile neprogramate (doliu național, furtuni) nu se cunosc;
în ziua următoare unei astfel de închideri avertismentul poate apărea degeaba.
"""
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
CLOSE, EARLY_CLOSE = time(16, 0), time(13, 0)
GRACE = timedelta(minutes=30)          # după închidere, cât i se lasă sursei să publice închiderea


def _nth_weekday(year, month, weekday, n):
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_monday_of_may(year):
    d = date(year, 5, 31)
    return d - timedelta(days=d.weekday())


def _easter(year):
    """Duminica Paștelui apusean (algoritmul gregorian anonim)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def _observed(day):
    """Sâmbăta se ține vineri, duminica se ține luni."""
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


@lru_cache(maxsize=16)
def nyse_holidays(year):
    """Zilele lucrătoare din `year` în care NYSE e închisă."""
    days = {_nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3), _easter(year) - timedelta(days=2),
            _last_monday_of_may(year), _observed(date(year, 6, 19)), _observed(date(year, 7, 4)),
            _nth_weekday(year, 9, 0, 1), _nth_weekday(year, 11, 3, 4), _observed(date(year, 12, 25))}
    if date(year, 1, 1).weekday() != 5:         # 1 ianuarie sâmbăta nu se recuperează (regula NYSE)
        days.add(_observed(date(year, 1, 1)))
    return frozenset(days)


def is_session(day):
    return day.weekday() < 5 and day not in nyse_holidays(day.year)


def close_time(day):
    """Ora închiderii (New York): 13:00 a doua zi după Thanksgiving, pe 24.12 și pe 3.07; altfel 16:00."""
    early = (day == _nth_weekday(day.year, 11, 3, 4) + timedelta(days=1)
             or (day.month, day.day) in ((12, 24), (7, 3)))
    return EARLY_CLOSE if early else CLOSE


def last_closed_session(now, grace=GRACE):
    """Data ultimei ședințe NYSE încheiate de cel puțin `grace` la momentul `now` (cu fus orar)."""
    local = now.astimezone(NY_TZ)
    day = local.date()
    while not (is_session(day) and local >= datetime.combine(day, close_time(day), NY_TZ) + grace):
        day -= timedelta(days=1)
    return day


def _last_dates(closes):
    """{simbol: data ultimei valori}; o serie fără nume primește simbolul "". Seriile goale lipsesc (apar N/A)."""
    if closes is None or len(closes) == 0:
        return {}
    frame = closes if isinstance(closes, pd.DataFrame) else pd.Series(closes).to_frame(name="")
    out = {}
    for sym in frame.columns:
        ser = frame[sym].dropna()
        if len(ser):
            out[str(sym)] = pd.Timestamp(ser.index.max()).date()
    return out


def stale_series(groups, now):
    """(ședința așteptată, [(grup, simboluri, ultima dată)]) pentru seriile rămase în urmă.
    `groups`: {numele afișat: închideri (DataFrame sau Series)}. Datele din ședința în curs nu sunt întârziate."""
    expected = last_closed_session(now)
    stale = []
    for name, closes in groups.items():
        by_date = {}
        for sym, last in _last_dates(closes).items():
            if last < expected:
                by_date.setdefault(last, []).append(sym)
        stale += [(name, syms, last) for last, syms in sorted(by_date.items())]
    return expected, stale


def stale_notice(expected, stale):
    """Avertismentul paginii sau None când toate seriile sunt la zi."""
    if not stale:
        return None
    parts = "; ".join(f"{name}{' (' + ', '.join(syms) + ')' if any(syms) else ''}: {last:%d.%m.%Y}"
                      for name, syms, last in stale)
    return (f"⚠️ Date SUA întârziate. Ultima ședință încheiată la New York: {expected:%d.%m.%Y}. "
            f"Yahoo a trimis date doar până la — {parts}. Valorile și scorurile calculate din ele sunt din ședința veche.")
