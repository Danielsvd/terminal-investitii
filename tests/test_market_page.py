"""analytics/market_page.py: din ce afișează pagina în instantaneu. Valori sintetice."""
import pandas as pd
import pytest

from analytics.market_page import CARDS, ORDER, TABLES, build_market_snapshot, interleave


def shown():
    return {
        "titluri_sectiuni": {"randament_lei": "1 an", "sectoare": "1 lună"},
        "macro": {"Scor": "62,4", "Eticheta": "FAVORABIL", "Ponderi cu date": "100%"},
        "azi": {"VIX": "15,20", "Fear & Greed": "N/A", "Fear & Greed stare": None},
        "randament_lei": pd.DataFrame([{"Piață": "DAX", "Valută": "EUR", "Randament local": "+10,3%",
                                        "Efect curs față de leu": "+0,8%", "Randament în lei": "+11,2%", "Notă": "x"}]),
        "sectoare": {"Cele mai bune 1": "Tehnologie +5,80%"},
        "calendar": [{"data": "23.12.2026", "eveniment": "Cereri de șomaj", "in_days": 1},
                     {"data": "30.12.2026", "eveniment": "Altă publicare", "in_days": 15}],
        "valute": pd.DataFrame([{"Valută": n, "Cod": c, "Unitate": "1", "Curs BNR": v, "Zi %": "+0,10%",
                                 "1 lună %": "+0,20%", "De la 1 ian. %": "N/A", "1 an %": "N/A"}
                                for n, c, v in (("Euro", "EUR", "5,0912"), ("Yen", "JPY", "2,80"))]),
        "titluri": ["Titlul A", "Titlul B"],
    }


def test_sectiuni_ordine_si_titluri():
    s = build_market_snapshot(shown(), "22.12.2026")
    assert list(s.sections) == ["macro", "azi", "randament_lei", "sectoare", "calendar", "valute"]
    assert s.sections["randament_lei"]["titlu"] == "Randamentul în lei (1 an)"
    assert s.sections["sectoare"]["titlu"].endswith("(1 lună)")
    f = s.facts()
    assert f["macro.scor"] == "62,4" and f["azi.fear_greed"] is None and f["azi.fear_greed_stare"] is None
    assert f["randament_lei.dax_randament_in_lei"] == "+11,2%"
    assert not any("nota" in k or "valuta" in k for k in f)          # coloanele nealese nu intră


def test_calendar_doua_saptamani_si_doar_eur_usd():
    s = build_market_snapshot(shown(), "22.12.2026")
    assert s.calendar == [{"data": "23.12.2026", "eveniment": "Cereri de șomaj"}]
    assert [k for k in s.facts() if k.startswith("valute.") and k.endswith("curs_bnr")] == ["valute.euro_curs_bnr"]


def test_sectiunile_lipsa_nu_apar():
    s = build_market_snapshot({"titluri_sectiuni": {}}, "22.12.2026")
    assert s.sections == {} and s.headlines == []


def test_numar_neformatat_e_refuzat():
    d = shown()
    d["macro"]["Scor"] = 62.4
    with pytest.raises(TypeError):
        build_market_snapshot(d, "22.12.2026")


def test_fiecare_sectiune_are_loc_in_ordine():
    assert set(ORDER) == set(TABLES) | set(CARDS) | {"calendar"}


def test_interleave():
    assert interleave(["a1", "a2", "a3"], ["b1"]) == ["a1", "b1", "a2", "a3"]
    assert interleave([], []) == []
