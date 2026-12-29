"""Calendarul macro FRED: potrivirea publicărilor, intervalul de 14 zile, eroarea fără cheie."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from data.fred_calendar import (CALENDAR_DAYS, FOMC_DECISIONS, FOMC_LABEL, TRACKED, all_release_names, error_text,
                                RELEASE_TIMES, fomc_in_window, fomc_outdated, is_past, upcoming, window,
                                OFFICIAL_RELEASES, SOURCE_FRED, SOURCE_OFFICIAL, fred_incomplete, official_outdated)

TODAY = date(2026, 11, 5)   # joi


def test_interval_14_zile_inclusiv():
    assert window(TODAY) == (date(2026, 11, 5), date(2026, 11, 18))


def test_potrivire_sortare_si_lipsa():
    data = [
        {"release_id": 50, "release_name": "Employment Situation", "date": "2026-11-06"},
        {"release_id": 10, "release_name": "consumer price index ", "date": "2026-11-12"},   # majuscule/spații
        {"release_id": 10, "release_name": "Consumer Price Index", "date": "2026-11-12"},    # duplicat aceeași zi
        {"release_id": 18, "release_name": "H.15 Selected Interest Rates", "date": "2026-11-06"},  # neurmărită
        {"release_id": 53, "release_name": "Gross Domestic Product", "date": "2026-11-19"},  # după interval
        {"release_id": 53, "release_name": "Gross Domestic Product", "date": "2026-11-04"},  # ieri
        {"release_id": 9, "release_name": "Advance Monthly Sales for Retail and Food Services", "date": "nu e dată"},
        "nu e dict",
    ]
    rows, missing = upcoming(data, TODAY)
    assert [(r["date"], r["key"]) for r in rows] == [(date(2026, 11, 6), "nfp"), (date(2026, 11, 12), "cpi")]
    assert rows[0]["weekday"] == "vineri" and rows[0]["in_days"] == 1
    assert rows[1]["weekday"] == "joi" and rows[1]["in_days"] == 7
    assert rows[0]["updates"] == "Nonfarm Payrolls, Rata Șomajului"
    assert len(missing) == len(TRACKED) - 2 + 1 and "PIB" in missing and "Inflația CPI" not in missing


def test_azi_si_ultima_zi_sunt_incluse():
    data = [{"release_name": "Surveys of Consumers", "date": "2026-11-05"},
            {"release_name": "Producer Price Index", "date": "2026-11-18"}]
    rows, _ = upcoming(data, TODAY)
    assert [r["in_days"] for r in rows] == [0, CALENDAR_DAYS - 1]


def test_raspuns_gol():
    rows, missing = upcoming(None, TODAY)
    assert rows == [] and len(missing) == len(TRACKED) + 1 and "Decizia de dobândă FOMC" in missing
    assert all_release_names(None) == []


def test_lista_completa_de_nume():
    data = [{"release_name": "b"}, {"release_name": "A "}, {"release_name": "b"}, {}]
    assert all_release_names(data) == ["A", "b"]


def test_eroarea_nu_contine_cheia():
    key = "a" * 32
    body = {"error_code": 400, "error_message": f"Bad Request. api_key {key} is not registered."}
    txt = error_text(400, body, key)
    assert key not in txt and "***" in txt and txt.startswith("FRED a răspuns HTTP 400")
    assert error_text(500, None, key) == "FRED a răspuns HTTP 500"


def test_fomc_din_fred_ignorat_chiar_daca_e_zilnic():
    # bug-ul din captura 05.11: FRED listează „FOMC Press Release” în fiecare zi (seriile DFEDTARU/DFEDTARL)
    data = [{"release_id": 101, "release_name": "FOMC Press Release", "date": f"2026-11-{d:02d}"} for d in range(5, 19)]
    rows, missing = upcoming(data, TODAY)
    assert rows == [] and "Decizia de dobândă FOMC" in missing   # nicio ședință 05–18.11.2026


def test_fomc_din_calendarul_fed():
    # 01.12.2026 (marți) → interval 01–14.12: decizia din 09.12 (miercuri), peste 8 zile
    today = date(2026, 12, 1)
    rows, missing = upcoming([{"release_name": "FOMC Press Release", "date": "2026-12-02"}], today)
    assert [(r["date"], r["key"], r["weekday"], r["in_days"]) for r in rows] == [(date(2026, 12, 9), "fomc", "miercuri", 8)]
    assert rows[0]["label"] == FOMC_LABEL and "Decizia de dobândă FOMC" not in missing


def test_fomc_sortat_impreuna_cu_fred():
    today = date(2026, 12, 1)
    data = [{"release_name": "Consumer Price Index", "date": "2026-12-10"},
            {"release_name": "Employment Situation", "date": "2026-12-04"}]
    rows, _ = upcoming(data, today)
    assert [r["key"] for r in rows] == ["nfp", "fomc", "cpi"]


def test_fomc_interval_margini():
    assert fomc_in_window(date(2026, 10, 28)) == [date(2026, 10, 28)]           # azi inclus
    assert fomc_in_window(date(2026, 10, 15)) == [date(2026, 10, 28)]           # ultima zi (15 + 13 = 28) inclusă
    assert fomc_in_window(date(2026, 10, 14)) == []                             # 14 + 13 = 27
    assert fomc_in_window(date(2026, 11, 5)) == []


def test_fomc_lista_valida_si_expirare():
    assert list(FOMC_DECISIONS) == sorted(set(FOMC_DECISIONS)) and len(FOMC_DECISIONS) == 16
    assert all(d.weekday() == 2 for d in FOMC_DECISIONS)                       # deciziile sunt miercurea
    assert not fomc_outdated(date(2027, 11, 24))                               # 24.11 + 13 = 07.12 < 08.12
    assert not fomc_outdated(date(2027, 11, 25))                               # = 08.12, încă acoperit
    assert fomc_outdated(date(2027, 11, 26))
    assert fomc_outdated(TODAY, decisions=())


def test_near_azi_maine_si_urmatoarea():
    from data.fred_calendar import near
    rows = [{"in_days": 0, "label": "A"}, {"in_days": 1, "label": "B"}, {"in_days": 5, "label": "C"}]
    soon, nxt = near(rows)
    assert [r["label"] for r in soon] == ["A", "B"] and nxt is None
    soon, nxt = near(rows[2:])
    assert soon == [] and nxt["label"] == "C"
    assert near([]) == ([], None)


RO = ZoneInfo("Europe/Bucharest")


@pytest.mark.parametrize("key,day,now,past", [
    ("pce", date(2026, 12, 23), datetime(2026, 12, 23, 15, 29, tzinfo=RO), False),
    ("pce", date(2026, 12, 23), datetime(2026, 12, 23, 15, 30, tzinfo=RO), True),    # 8:30 New York
    ("gdp", date(2026, 12, 23), datetime(2026, 12, 23, 16, 43, tzinfo=RO), True),    # textul real din 23.12
    ("umich", date(2026, 12, 23), datetime(2026, 12, 23, 16, 43, tzinfo=RO), False),
    ("cpi", date(2026, 3, 11), datetime(2026, 3, 11, 14, 30, tzinfo=RO), True),      # SUA la ora de vară, România nu
    ("fomc", date(2027, 1, 27), datetime(2027, 1, 27, 20, 59, tzinfo=RO), False),
    ("pce", date(2026, 12, 24), datetime(2026, 12, 23, 23, 0, tzinfo=RO), False),
    ("necunoscut", date(2026, 12, 23), datetime(2026, 12, 23, 23, 0, tzinfo=RO), False),
    ("necunoscut", date(2026, 12, 23), datetime(2026, 12, 24, 8, 0, tzinfo=RO), True),
])
def test_publicarea_a_trecut(key, day, now, past):
    assert is_past({"key": key, "date": day}, now) is past


def test_fiecare_publicare_are_ora():
    assert set(RELEASE_TIMES) == {t[0] for t in TRACKED} | {"fomc"}


# --- P14 (27.12.2026): FRED fără calendarul 2027 -----------------------------------------------------------------

DEC27 = date(2026, 12, 27)
# numărul de publicări pe zi din răspunsul real al FRED, rulat de Daniel pe 27.12.2026
FRED_COUNTS = {"2026-12-27": 3, "2026-12-28": 37, "2026-12-29": 36, "2026-12-30": 38, "2026-12-31": 36, "2027-01-01": 2,
               "2027-01-02": 1, "2027-01-03": 1, "2027-01-04": 1, "2027-01-05": 2, "2027-01-06": 1, "2027-01-07": 5,
               "2027-01-08": 1, "2027-01-09": 1}


def _fred(counts):
    return [{"release_name": f"zilnica {i}", "date": d} for d, n in counts.items() for i in range(n)]


def test_raspunsul_din_27_12_e_completat():
    rows, missing = upcoming(_fred(FRED_COUNTS), DEC27)
    assert [(r["date"], r["key"], r["source"]) for r in rows] == [
        (date(2027, 1, 5), "jolts", SOURCE_OFFICIAL), (date(2027, 1, 6), "adp", SOURCE_OFFICIAL),
        (date(2027, 1, 8), "nfp", SOURCE_OFFICIAL), (date(2027, 1, 8), "umich", SOURCE_OFFICIAL)]
    assert "Piața muncii (NFP, șomaj)" not in missing and "Inflația CPI" in missing      # CPI: 13.01, după interval
    assert fred_incomplete(_fred(FRED_COUNTS), DEC27)


def test_data_fred_are_prioritate():
    # amânare: FRED mută NFP de pe 08.01 pe 09.01 → rămâne doar data FRED
    data = _fred(FRED_COUNTS) + [{"release_name": "Employment Situation", "date": "2027-01-09"}]
    rows, _ = upcoming(data, DEC27)
    assert [(r["date"], r["source"]) for r in rows if r["key"] == "nfp"] == [(date(2027, 1, 9), SOURCE_FRED)]


def test_calendar_incomplet_sau_doar_sarbatori():
    full = {f"2026-12-{d:02d}": 37 for d in range(14, 28)}
    assert not fred_incomplete(_fred(full), date(2026, 12, 14))
    assert not fred_incomplete(_fred(full | {"2026-12-24": 5, "2026-12-25": 2}), date(2026, 12, 14))   # două zile libere
    assert fred_incomplete(_fred(full | {"2026-12-23": 5, "2026-12-24": 5, "2026-12-25": 2}), date(2026, 12, 14))
    assert fred_incomplete(None, date(2026, 12, 14))


def test_programele_oficiale_2027():
    assert set(OFFICIAL_RELEASES) == {t[0] for t in TRACKED}
    for key, dates in OFFICIAL_RELEASES.items():
        assert list(dates) == sorted(set(dates)) and all(d.year == 2027 and d.weekday() < 5 for d in dates), key
        assert len(dates) == (24 if key == "umich" else 12), key
    assert all(d.weekday() == 4 for d in OFFICIAL_RELEASES["nfp"])                       # NFP: vineri
    assert [d for d in OFFICIAL_RELEASES["umich"] if d.weekday() != 4] == [date(2027, 3, 25)]   # singura joi
    assert not official_outdated(date(2027, 12, 18)) and official_outdated(date(2027, 12, 19))
