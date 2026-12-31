"""analytics/company_page.py: instantaneul companiei, relațiile și poziția. Valori sintetice, calculate manual."""
import numpy as np
import pandas as pd
import pytest

from analytics import company_page as cp
from analytics import diversification as dv
from analytics.llm_guard import fact_pack, verify_numbers
from analytics.market_snapshot import PageSnapshot


def test_evaluarea():
    s = cp.company_signals({"pe": np.int64(25), "pe_anticipat": np.float64(20.0), "rf": 0.05, "fcf": 4e9, "capitalizare": 100e9})
    # 1 / 25 = 4,00%; 4 − 5 = −1; 25 / 20 − 1 = 25%; 4 / 100 = 4%
    t = s["Randamentul profiturilor (E/P) față de titlurile de stat"]
    assert t.startswith("4,00% față de 5,00%: diferență -1,00 pp") and "cere creștere" in t
    assert s["Ce creștere a profitului presupun analiștii (P/E curent / P/E anticipat)"].startswith("+25%")
    assert s["Free cash flow raportat la capitalizare"] == "4,00%"


@pytest.mark.parametrize("raw", [{}, {"pe": -5.0, "rf": 0.05}, {"pe": None, "pe_anticipat": 10.0},
                                 {"pe": float("nan"), "rf": 0.05}, {"fcf": 1.0, "capitalizare": 0}])
def test_o_intrare_lipsa_nu_da_relatie(raw):
    assert cp.company_signals(raw) == {}


def test_dcf_numara_ipotezele():
    s = cp.company_signals({"pret": 100.0, "sensibilitate": [80.0, 90.0, 110.0, float("nan")], "dcf_fata_de_pret": -0.1,
                            "analisti_fata_de_pret": 0.2})
    assert s["DCF: câte ipoteze susțin prețul"].startswith("1 din 3 combinații") and "de la 80,00 la 110,00" in s["DCF: câte ipoteze susțin prețul"]
    assert s["DCF față de ținta analiștilor"] == "DCF -10,0%, analiștii +20,0% față de preț: sensuri opuse"


@pytest.mark.parametrize("pe, roe, margin, tail", [
    (30, 25, 20, "are un motiv"), (10, 5, 4, "are un motiv"), (30, 5, 4, "mai puțin profitabilă"),
    (10, 25, 20, "ieftină deși"), (30, 25, 4, "amestecate"), (20.5, 15.2, 10.1, "nivelul sectorului"), (-4, 25, 20, None)])
def test_pretul_fata_de_calitate(pe, roe, margin, tail):
    s = cp.company_signals({"companie": {"P/E": pe, "ROE (%)": roe, "Marjă netă (%)": margin},
                            "mediane": {"P/E": (20, 5), "ROE (%)": (15, 5), "Marjă netă (%)": (10, 5)}})
    assert (s == {}) if tail is None else tail in s["Prețul față de calitate, comparativ cu sectorul"]


def test_calitatea_si_momentul():
    s = cp.company_signals({"roe": 0.60, "roa": 0.15, "crestere_venituri": 0.10, "crestere_profit": 0.05,
                            "sursa_randamentului": {"eps": 0.02, "pe": 0.08, "div": 0.01}, "inchidere": 90.0, "maxim_52": 120.0,
                            "sma200": 100.0, "scor": 75.0, "moment": 20.0})
    assert "circa 4,0 ori" in s["ROE față de ROA"] and "capitalul propriu mic" in s["ROE față de ROA"]
    assert s["Venituri față de profit, ultimul an fiscal"].endswith("marja netă a scăzut")
    assert s["Ce a contribuit cel mai mult la randamentul acțiunii"] == "schimbarea P/E (+8,0% pe an)"
    assert s["Prețul față de maximul închiderilor (ajustate) pe 52 de săptămâni"] == "-25,0%" and s["Prețul față de SMA 200"] == "-10,0%"
    assert "nu confirmă" in s["Fundamental față de moment"]
    assert "ROE față de ROA" not in cp.company_signals({"roe": 0.1, "roa": 0.01, "financiar": True})


def holdings():
    cols = dv.HOLDING_COLUMNS
    row = lambda sym, cls, cur, v, sector=None: {**dict.fromkeys(cols), "Symbol": sym, "Class": cls, "Currency": cur,
                                                 "Value": v, "ValueRON": v, "Sector": sector}
    return pd.DataFrame([row("AAA", dv.CLASS_STOCK, "USD", 100.0, "Technology"), row("BBB", dv.CLASS_STOCK, "USD", 200.0, "Technology"),
                         row("CCC.RO", dv.CLASS_STOCK, "RON", 300.0, "Energy"),
                         row("Numerar EUR (X)", dv.CLASS_CASH, "EUR", 400.0)], columns=cols)


def test_pozitia_detinuta():
    f = cp.position_facts(holdings(), "aaa", "Technology", "USD", held=["AAA"], avg_price=80.0, price=100.0)
    assert f[cp.OWNED] == "da" and f["Ponderea în portofoliu"] == "10,0%, poziția 3 din 3 ca mărime (fără numerar)"
    assert f["Dacă acțiunea scade cu 30%"].startswith("portofoliul scade cu circa 3,0%")      # 10% × 30%
    assert f["Prețul de azi față de costul mediu"] == "+25,0% (fără dividende)"
    assert f["Alte acțiuni din același sector"].startswith("20,0%") and f["Alte dețineri în USD"].startswith("20,0%")
    assert f["Acțiuni și ETF-uri în total"].startswith("60,0%") and f["Numerar"].startswith("40,0%")


def test_pozitia_lipsa_si_necunoscuta():
    f = cp.position_facts(holdings(), "ZZZ", "Energy", "RON")
    assert f[cp.OWNED] == "nu" and f["Alte acțiuni din același sector"].startswith("30,0%") and "Ponderea în portofoliu" not in f
    fara_pret = cp.position_facts(holdings(), "ZZZ", held=["zzz"])
    assert fara_pret[cp.OWNED] == "da" and fara_pret["Ponderea în portofoliu"] is None
    snap = PageSnapshot(date="31.12.2026")
    states = [cp.is_owned(cp.with_position(snap, x)) for x in (f, fara_pret, None, cp.position_facts(None, "ZZZ"))]
    assert states == [False, True, None, None] and cp.is_owned(snap) is None and snap.sections == {}


def test_instantaneul():
    shown = {"companie": {"Nume": "Exemplu SA", "Preț": "100,00 USD"},
             "criterii": [{"Criteriu": "P/E", "Prag": "≤ 15", "Valoare": "25,0", "Îndeplinit": "nu"}],
             "optiuni": {}, "surprize": None, "brut": {"pe": 25.0, "rf": 0.05}, "titluri": ["Example beats estimates"]}
    snap = cp.build_company_snapshot(shown, "31.12.2026")
    assert list(snap.sections) == ["companie", "criterii", "relatii", "repere"] and snap.headlines == ["Example beats estimates"]
    f = snap.facts()
    assert f["criterii.p_e_valoare"] == "25,0" and f["companie.pret"] == "100,00 USD"
    # relațiile sunt fapte: verificatorul acoperă numerele din ele
    assert verify_numbers("E/P e 4,00%, cu -1,00 pp sub titluri.", fact_pack(f), allowed=snap.allowed) == []
    assert PageSnapshot.from_json(snap.to_json()).to_dict() == snap.to_dict()
