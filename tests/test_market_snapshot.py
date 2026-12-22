"""analytics/market_snapshot.py: chei, texte afișate, lipsă → None, calendar, titluri, salvare. Valori sintetice."""
import math

import pytest

from analytics.market_snapshot import ALLOWED_CONTEXT, MAX_HEADLINES, PageSnapshot, display_value, slug


def test_slug():
    assert slug("Titluri SUA 10 ani") == "titluri_sua_10_ani"
    assert slug("Δ 3 luni (pp)") == "delta_3_luni_pp"
    assert slug("Δ4s") == "delta_4s"
    assert slug("Piața de credit (HYG/IEF)") == "piata_de_credit_hyg_ief"
    assert slug("—") == "x"


@pytest.mark.parametrize("raw, expected", [
    ("4,99%", "4,99%"), ("  +0,59   pp ", "+0,59 pp"), ("N/A", None), ("—", None), ("", None),
    (None, None), (float("nan"), None),
])
def test_display_value(raw, expected):
    assert display_value(raw) == expected


@pytest.mark.parametrize("raw", [4.99, 3, True])
def test_display_value_refuza_numerele_brute(raw):
    with pytest.raises(TypeError):
        display_value(raw)


def test_metrice_si_tabel_cu_chei_plate():
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("azi", "Azi", {"VIX": "15,20", "Fear & Greed": "N/A"})
    s.add_table("dobanzi", "Dobânzi", [
        {"Piață": "SUA", "Indicator": "Titluri 10 ani", "Valoare (%)": "4,99", "Δ 3 luni (pp)": "+0,21"},
        {"Piață": "România", "Indicator": "Titluri 10 ani", "Valoare (%)": "6,95", "Δ 3 luni (pp)": None},
    ], ["Piață", "Indicator"], ["Valoare (%)", "Δ 3 luni (pp)"])
    assert s.facts() == {
        "azi.vix": "15,20", "azi.fear_greed": None,
        "dobanzi.sua_titluri_10_ani_valoare": "4,99", "dobanzi.sua_titluri_10_ani_delta_3_luni_pp": "+0,21",
        "dobanzi.romania_titluri_10_ani_valoare": "6,95", "dobanzi.romania_titluri_10_ani_delta_3_luni_pp": None,
    }


def test_etichete_repetate_nu_se_suprascriu():
    s = PageSnapshot()
    s.add_table("t", "T", [{"A": "x", "V": "1"}, {"A": "x", "V": "2"}, {"A": "x", "V": "3"}], ["A"], ["V"])
    assert s.facts() == {"t.x_v": "1", "t.x_v_2": "2", "t.x_v_3": "3"}


def test_tabel_cu_numere_brute_e_refuzat():
    s = PageSnapshot()
    with pytest.raises(TypeError):
        s.add_table("t", "T", [{"A": "x", "V": 1.5}], ["A"], ["V"])


def test_calendar_intra_si_ca_fapte():
    s = PageSnapshot()
    s.add_calendar([{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"},
                    {"data": None, "eveniment": "fără dată"}, {"data": "24.12.2026", "eveniment": ""}])
    assert s.calendar == [{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}]
    assert s.facts() == {"calendar.1": "23.12.2026 · Cereri inițiale de șomaj"}


def test_titluri_maxim_zece_fara_dubluri():
    s = PageSnapshot()
    s.add_headlines(["A", "A", " B  b ", ""] + [f"T{i}" for i in range(20)])
    assert s.headlines[:2] == ["A", "B b"]
    assert len(s.headlines) == MAX_HEADLINES


def test_textul_pentru_prompt():
    s = PageSnapshot()
    s.add_metrics("azi", "VIX azi", {"VIX": "15,20", "F&G": None})
    s.add_headlines(["Fed holds rates"])
    assert s.to_prompt_text() == ("## VIX azi\nazi.vix = 15,20\nazi.f_g = N/A\n\n"
                                  "## Titluri de știri (singura sursă admisă pentru cauze)\nT1 = Fed holds rates")


def test_salvare_si_citire():
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("azi", "Azi", {"VIX": "15,20", "X": None})
    s.add_calendar([{"data": "23.12.2026", "eveniment": "CPI"}])
    s.add_headlines(["Titlu"])
    back = PageSnapshot.from_json(s.to_json())
    assert back.to_dict() == s.to_dict()
    assert back.allowed == ALLOWED_CONTEXT


def test_versiune_necunoscuta():
    with pytest.raises(ValueError):
        PageSnapshot.from_dict({"versiune": 99})


def test_allowed_h3():
    assert ALLOWED_CONTEXT == (1, 2, 3, 4, 6, 10, 12, 13, 50, 52, 100, 200, 500, 600)
    assert all(isinstance(a, int) and not math.isnan(a) for a in ALLOWED_CONTEXT)
