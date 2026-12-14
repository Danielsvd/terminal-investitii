"""Teste pentru analytics/diversification.py și parsarea foilor Cash / Preturi_manuale. Valori sintetice, calculate manual.

Portofoliul de test (cursuri: USD = 4, EUR = 5 lei):
  AAA      acțiune SUA, Technology   10 × 100 USD  = 1.000 USD = 4.000 RON
  BBB.RO   acțiune RO, Energy       100 × 20 RON   =            2.000 RON
  VWCE.DE  ETF global                2 × 100 EUR  =   200 EUR = 1.000 RON
  PPFB.DE  aur                       1 × 500 EUR  =   500 EUR = 2.500 RON
  R1BOND   titlu de stat            10 × 102% × 100 EUR = 1.020 EUR = 5.100 RON
  Numerar  Tradeville                                            400 RON
  Total = 15.000 RON
"""
import math

import numpy as np
import pandas as pd
import pytest

from analytics import diversification as dv
from data import portfolio_sheet as ps

LT_CSV = pd.DataFrame([
    ("VWCE.DE", "Clasa", "ETF acțiuni", 100), ("VWCE.DE", "Regiune", "SUA", 62.0),
    ("VWCE.DE", "Regiune", "Europa dezvoltată", 15.5), ("VWCE.DE", "Regiune", "Emergente", 22.5),
    ("VWCE.DE", "Valuta", "USD", 63.0), ("VWCE.DE", "Valuta", "EUR", 8.0), ("VWCE.DE", "Valuta", "Altele", 29.0),
    ("VWCE.DE", "Sector", "Technology", 26.0), ("VWCE.DE", "Sector", "Energy", 3.7),
    ("VWCE.DE", "Sector", "Financial Services", 70.3),
    ("PPFB.DE", "Clasa", "Aur", 100), ("PPFB.DE", "Valuta", "Aur (XAU)", 100),
], columns=["Symbol", "Dimension", "Category", "Weight"])


@pytest.fixture
def lt():
    return dv.load_lookthrough(LT_CSV)


@pytest.fixture
def holdings(lt):
    portfolio = pd.DataFrame({"Symbol": ["AAA", "BBB.RO", "VWCE.DE", "PPFB.DE"], "Quantity": [10, 100, 2, 1],
                              "Currency": ["USD", "RON", "EUR", "EUR"]})
    bonds = pd.DataFrame([{"Symbol": "R1BOND", "Quantity": 10.0, "Price": 102.0, "Nominal": 100.0, "Currency": "EUR",
                           "Date": "2026-12-13", "NominalProxy": False}])
    cash = pd.DataFrame([{"Broker": "Tradeville", "Currency": "RON", "Amount": 400.0, "Date": ""}])
    prices = {"AAA": 100.0, "BBB.RO": 20.0, "VWCE.DE": 100.0, "PPFB.DE": 500.0}
    profiles = {"AAA": {"sector": "Technology", "country": "United States", "quote_type": "EQUITY"},
                "BBB.RO": {"sector": "Energy", "country": None, "quote_type": "EQUITY"},
                "VWCE.DE": {"quote_type": "ETF"}, "PPFB.DE": {"quote_type": "ETF"}}
    h, problems = dv.value_holdings(portfolio, bonds, cash, prices, {"USD": 4.0, "EUR": 5.0}, profiles, lt,
                                    brokers={"AAA": "XTB"})
    assert problems == []
    return h


def test_quote_currency():
    assert dv.quote_currency("EGLD-USD", "RON") == "USD"     # foaia spune RON, Yahoo cotează în USD
    assert dv.quote_currency("TLV.RO") == "RON"
    assert dv.quote_currency("VWCE.DE") == "EUR"
    assert dv.quote_currency("NVDA") == "USD"
    assert dv.quote_currency("SGLN.L", "GBP") == "GBP"


def test_classify(lt):
    assert dv.classify("EGLD-USD") == dv.CLASS_CRYPTO
    assert dv.classify("PPFB.DE", "ETF", lt) == dv.CLASS_GOLD
    assert dv.classify("VWCE.DE", "ETF", lt) == dv.CLASS_ETF
    assert dv.classify("XYZ.DE", "ETF", lt) == dv.CLASS_ETF
    assert dv.classify("NVDA", "EQUITY", lt) == dv.CLASS_STOCK


def test_valori_ron(holdings):
    v = holdings.set_index("Symbol")["ValueRON"]
    assert v["AAA"] == pytest.approx(4000)
    assert v["BBB.RO"] == pytest.approx(2000)
    assert v["VWCE.DE"] == pytest.approx(1000)
    assert v["PPFB.DE"] == pytest.approx(2500)
    assert v["R1BOND"] == pytest.approx(5100)            # 10 × 102 × 100/100 = 1.020 EUR × 5
    assert holdings["ValueRON"].sum() == pytest.approx(15000)
    assert holdings.set_index("Symbol").loc["AAA", "Broker"] == "XTB"
    assert holdings.set_index("Symbol").loc["BBB.RO", "Country"] == "Romania"


def test_lipsa_pret_si_curs_nu_devin_zero(lt):
    portfolio = pd.DataFrame({"Symbol": ["AAA", "ZZZ.L"], "Quantity": [1, 1], "Currency": ["USD", "GBP"]})
    h, problems = dv.value_holdings(portfolio, None, None, {"AAA": None, "ZZZ.L": 5.0}, {"USD": 4.0}, {}, lt)
    assert h.empty
    assert len(problems) == 2


def test_clase(holdings):
    t = dv.class_exposure(holdings).set_index("Clasă")["Pondere %"]
    assert t[dv.CLASS_STOCK] == pytest.approx(40.0)
    assert t[dv.CLASS_BOND] == pytest.approx(34.0)
    assert t[dv.CLASS_GOLD] == pytest.approx(2500 / 150)
    assert t[dv.CLASS_CASH] == pytest.approx(400 / 150)


def test_sectoare_cu_defalcare(holdings, lt):
    t = dv.exposure(holdings, "Sector", lt, classes=dv.EQUITY_CLASSES).set_index("Categorie")["ValoareRON"]
    assert t["Technology"] == pytest.approx(4000 + 1000 * 0.26)
    assert t["Energy"] == pytest.approx(2000 + 1000 * 0.037)
    assert t.sum() == pytest.approx(7000)                 # aurul, titlurile și numerarul nu au sector


def test_regiuni_si_valuta_economica(holdings, lt):
    r = dv.exposure(holdings, "Regiune", lt, classes=dv.EQUITY_CLASSES).set_index("Categorie")["ValoareRON"]
    assert r["SUA"] == pytest.approx(4000 + 620)
    assert r["România"] == pytest.approx(2000)
    c = dv.exposure(holdings, "Valuta", lt).set_index("Categorie")["ValoareRON"]
    assert c["USD"] == pytest.approx(4000 + 630)
    assert c["EUR"] == pytest.approx(5100 + 80)           # titlul în EUR + 8% din VWCE
    assert c["Aur (XAU)"] == pytest.approx(2500)
    assert c["RON"] == pytest.approx(2400)
    lst = dv.listing_currency_exposure(holdings).set_index("Categorie")["ValoareRON"]
    assert lst["EUR"] == pytest.approx(1000 + 2500 + 5100)  # cotare: tot ce e în EUR


def test_concentrare(holdings):
    c = dv.concentration(holdings)
    expected = (4000**2 + 2000**2 + 1000**2 + 2500**2) / 9500**2   # fără numerar și fără titlurile de stat
    assert c["hhi"] == pytest.approx(expected)
    assert c["n_eff"] == pytest.approx(1 / expected)
    assert c["largest"] == "AAA" and c["largest_pct"] == pytest.approx(4000 / 9500)
    assert c["n"] == 4


def test_hhi_plafonat():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    # A la 0,3: excesul 0,2 merge proporțional → B 0,42, C 0,28
    assert dv.hhi_if_capped(w, "A", 0.3) == pytest.approx(0.09 + 0.42**2 + 0.28**2)
    assert dv.hhi_if_capped(w, "C", 0.3) == pytest.approx(0.25 + 0.09 + 0.04)


def test_risc_doua_active_independente():
    n = 80
    a = np.tile([0.01, -0.01, 0.01, -0.01], n // 4)
    b = np.tile([0.01, 0.01, -0.01, -0.01], n // 4)
    rets = pd.DataFrame({"A": a, "B": b})
    r = dv.risk_decomposition(rets, {"A": 1, "B": 1})
    assert r["ok"]
    assert r["dr"] == pytest.approx(math.sqrt(2))
    assert r["enb"] == pytest.approx(2.0)
    assert r["table"]["Contribuție risc %"].sum() == pytest.approx(100)
    assert r["table"]["Contribuție risc %"].iloc[0] == pytest.approx(50)


def test_risc_active_identice_un_singur_pariu():
    a = np.tile([0.01, -0.02, 0.015, -0.005], 20)
    r = dv.risk_decomposition(pd.DataFrame({"A": a, "B": a}), {"A": 0.7, "B": 0.3})
    assert r["dr"] == pytest.approx(1.0)
    assert r["enb"] == pytest.approx(1.0, abs=1e-6)


def test_risc_esantion_mic_fara_verdict():
    r = dv.risk_decomposition(pd.DataFrame({"A": [0.01] * 30, "B": [0.02] * 30}), {"A": 1, "B": 1})
    assert r["ok"] is False and r["n_obs"] == 30


def test_rc_if_scaled():
    cov = np.diag([0.04, 0.01])          # volatilități 20% și 10%, independente
    w = np.array([0.5, 0.5])
    # RC_A = 0,25·0,04 / (0,25·0,04 + 0,25·0,01) = 0,8; la pondere 1/3: (1/9·0,04)/((1/9)·0,04 + (4/9)·0,01) = 0,5
    assert dv.rc_if_scaled(cov, w, 0, 1.0) == pytest.approx(0.8)
    assert dv.rc_if_scaled(cov, w, 0, 0.5) == pytest.approx(0.5)


def test_pret_ron_doar_zile_lucratoare():
    idx = pd.to_datetime(["2026-12-11", "2026-12-12", "2026-12-14"])   # vineri, sâmbătă, luni
    closes = pd.DataFrame({"X": [10.0, 11.0, 12.0], "Y.RO": [5.0, np.nan, 6.0]}, index=idx)
    fx = pd.DataFrame({"USD": [4.0, np.nan, 4.5]}, index=idx)
    out = dv.ron_price_frame(closes, {"X": "USD", "Y.RO": "RON"}, fx)
    assert list(out.index) == [idx[0], idx[2]]
    assert out.loc[idx[2], "X"] == pytest.approx(54.0)
    assert out.loc[idx[0], "Y.RO"] == pytest.approx(5.0)


def test_propuneri(holdings, lt):
    conc = dv.concentration(holdings)
    sectors = dv.exposure(holdings, "Sector", lt, classes=dv.EQUITY_CLASSES)
    regions = dv.exposure(holdings, "Regiune", lt, classes=dv.EQUITY_CLASSES)
    econ = dv.exposure(holdings, "Valuta", lt)
    props = dv.proposals(holdings, conc, sectors, regions, econ, None, eur_ron=5.0,
                         global_sector=dv.reference_weights(lt, "Sector"),
                         global_region=dv.reference_weights(lt, "Regiune"))
    ids = [p["id"] for p in props]
    # R1: AAA 26,7% și BBB 13,3% > 10%
    assert ids.count("R1") == 2
    # R2: tehnologia = 4.260 / 7.000 = 60,9% din acțiuni; sub 25% cu 4.260/0,25 − 7.000 = 10.040 RON în alte sectoare
    r2 = [p for p in props if p["id"] == "R2" and "Tehnologie" in p["titlu"]][0]
    assert "10 040" in r2["efect"]
    # R6: numerar 2,67% < 3%: lipsesc 0,03 × 15.000 − 400 = 50 RON
    r6 = [p for p in props if p["id"] == "R6"][0]
    assert "50 RON" in r6["efect"]
    assert "R7" not in ids                 # 15.000 RON < 20.000 EUR × 5
    assert "R9" not in ids                 # USD 30,9% < 50%; EUR e în blocul RON/EUR
    # R1, efectul: AAA plafonat la 10% din total = 1.500 RON = 1.500/9.500 din componenta riscantă
    w = dv.concentration(holdings)["weights"]
    r1 = [p for p in props if p["id"] == "R1" and p["titlu"].startswith("AAA")][0]
    assert dv._fmt(dv.hhi_if_capped(w, "AAA", 1500 / 9500), 3) in r1["efect"]
    st = dv.dimension_status(props, conc, None)
    assert st["Concentrare"] == "Concentrat" and st["Risc"] == dv.NA and st["Sectoare"] == "Concentrat"


def test_r9_valuta_straina_dominanta():
    h = pd.DataFrame({"Symbol": ["X", "Y"], "Class": [dv.CLASS_CASH, dv.CLASS_CASH], "Currency": ["USD", "EUR"],
                      "Value": [1, 1], "ValueRON": [600.0, 400.0], "Issuer": [None, None], "Broker": ["A", "A"],
                      "Country": [None, None], "Sector": [None, None], "PriceSource": ["", ""]})
    econ = dv.exposure(h, "Valuta")
    ids = [p["id"] for p in dv.proposals(h, dv.concentration(h), None, None, econ, None)]
    assert ids.count("R9") == 1           # USD 60% > 50%
    h.loc[:, "Currency"] = ["EUR", "USD"]
    ids = [p["id"] for p in dv.proposals(h, dv.concentration(h), None, None, dv.exposure(h, "Valuta"), None)]
    assert "R9" not in ids                # EUR 60%: blocul RON/EUR nu e semnalat


def test_abatere_regiuni(holdings, lt):
    regions = dv.exposure(holdings, "Regiune", lt, classes=dv.EQUITY_CLASSES)
    dev = dv.active_deviation(regions, dv.reference_weights(lt, "Regiune")).set_index("Categorie")
    # SUA: 4.620 / 7.000 = 66% față de 62%
    assert dev.loc["SUA", "Abatere pp"] == pytest.approx(4620 / 70 - 62)
    assert dev.loc["România", "Global %"] == 0


def test_parse_cash():
    df, prob = ps.parse_cash_values([["Broker", "Currency", "Amount", "Date"], ["Tradeville", "RON", "4.710,00 lei", "x"],
                                     ["IBRK", "USD", "959,00 $", ""], ["XTB", "EUR", "", ""], ["", "", "", ""]])
    assert df["Amount"].tolist() == [4710.0, 959.0]
    assert df["Broker"].tolist() == ["Tradeville", "IBKR"]
    assert len(prob) == 1


def test_parse_titluri():
    df, prob = ps.parse_bond_holdings([["Symbol", "Price", "Date", "Quantity", "Currency", "Nominal"],
                                       ["R3206AE", "103,78", "2026-12-13", "50,0", "EUR", "100"],
                                       ["EGLD", "15,00", "2026-12-13", "", "RON"],
                                       ["R9", "101", "", "5", "EUR", ""]])
    assert df["Symbol"].tolist() == ["R3206AE", "R9"]
    assert df.loc[1, "NominalProxy"] and df.loc[1, "Nominal"] == 100
    assert prob == []


# --- Profil SEC, risc istoric, risc pe grupe, explicații (PR 2) ---------------------------------------------------
def test_sec_country_si_profil():
    assert dv.sec_country({"addresses": {"business": {"stateOrCountry": "NC", "stateOrCountryDescription": "NC"}}}) \
        == "United States"
    assert dv.sec_country({"addresses": {"business": {"stateOrCountry": "G7", "stateOrCountryDescription": "DENMARK"}}}) \
        == "Denmark"
    assert dv.sec_country({}) is None
    subs = {"sic": "6021", "addresses": {"business": {"stateOrCountry": "NC"}}}
    assert dv.sec_profile(subs, lambda sic: "Financial Services" if sic == "6021" else None) \
        == ("Financial Services", "United States")


def _cadere():
    """95 de zile +0,1%, apoi 5 zile −2%, −3%, −4%, −5%, −6%."""
    idx = pd.bdate_range("2026-01-01", periods=100)
    return pd.Series([0.001] * 95 + [-0.02, -0.03, -0.04, -0.05, -0.06], index=idx)


def test_risc_istoric():
    r = _cadere()
    h = dv.historical_risk(pd.DataFrame({"A": r}), {"A": 1.0})
    # cuantila 5% (interpolare liniară): poziția 99 × 0,05 = 4,95 între −0,02 și 0,001 → −0,00005
    assert h["var"] == pytest.approx(0.00005)
    assert h["cvar"] == pytest.approx(0.04)                  # media celor 5 zile sub cuantilă
    drop = 1 - 0.98 * 0.97 * 0.96 * 0.95 * 0.94               # 18,507%
    assert h["max_dd"] == pytest.approx(drop)
    assert h["worst_day"] == pytest.approx(-0.06)
    assert h["worst_week"] == pytest.approx(-drop)
    assert dv.historical_risk(pd.DataFrame({"A": r.iloc[:30]}), {"A": 1.0}) is None   # eșantion mic


def test_risc_istoric_ponderat():
    r = _cadere()
    h = dv.historical_risk(pd.DataFrame({"A": r, "B": 0.0 * r}), {"A": 1.0, "B": 1.0})
    assert h["worst_day"] == pytest.approx(-0.03)            # jumătate din −6%


def test_risc_pe_grupe_si_perechi():
    n = 80
    a = np.tile([0.01, -0.01, 0.01, -0.01], n // 4)
    b = np.tile([0.01, 0.01, -0.01, -0.01], n // 4)
    risk = dv.risk_decomposition(pd.DataFrame({"A": a, "B": b, "C": a}), {"A": 1, "B": 1, "C": 2})
    grp = dv.risk_by_group(risk, {"A": {"SUA": 1.0}, "B": {"România": 1.0}, "C": {"SUA": 0.5, "România": 0.5}})
    assert grp["Pondere %"].sum() == pytest.approx(100)
    assert grp["Contribuție risc %"].sum() == pytest.approx(100)
    g = grp.set_index("Grupă")["Pondere %"]
    assert g["SUA"] == pytest.approx(25 + 25) and g["România"] == pytest.approx(25 + 25)
    pairs = dv.top_correlated_pairs(risk)
    assert pairs.iloc[0]["Pereche"] == "A – C" and pairs.iloc[0]["Corelație"] == pytest.approx(1.0)


def test_text_risc_si_r4_dupa_cauza():
    n = 80
    a = np.tile([0.01, -0.01, 0.01, -0.01], n // 4)
    b = np.tile([0.01, 0.01, -0.01, -0.01], n // 4)
    risk = dv.risk_decomposition(pd.DataFrame({"A": a, "B": b * 0.1}), {"A": 9, "B": 1})
    story = " ".join(dv.risk_story(risk, None, 10000, 20000))
    assert "concentrare" in story and "A singură" in story
    h = pd.DataFrame({"Symbol": ["A", "B"], "Class": [dv.CLASS_STOCK] * 2, "Currency": ["RON"] * 2, "Value": [9, 1],
                      "ValueRON": [9000.0, 1000.0], "Issuer": ["A", "B"], "Broker": ["X", "X"],
                      "Country": ["Romania"] * 2, "Sector": ["Energy"] * 2, "PriceSource": ["", ""]})
    r4 = [p for p in dv.proposals(h, dv.concentration(h), None, None, None, risk) if p["id"] == "R4"][0]
    assert "nu e mișcarea împreună" in r4["observatie"]


def test_scadenta_iso_si_format_romanesc():
    assert ps.parse_sheet_date("2032-06-01") == pd.Timestamp("2032-06-01")
    assert ps.parse_sheet_date("01.06.2032") == pd.Timestamp("2032-06-01")     # ziua întâi, nu 6 ianuarie
    assert pd.isna(ps.parse_sheet_date("")) and pd.isna(ps.parse_sheet_date("iunie 2032"))
    df, _ = ps.parse_bond_holdings([["Symbol", "Price", "Date", "Quantity", "Currency", "Nominal", "Scadenta", "Cupon"],
                                    ["R3206AE", "103,78", "2026-12-13", "50,0", "EUR", "100", "2032-06-01", "6,5"],
                                    ["R3207AE", "102,81", "2026-12-13", "21,0", "EUR", "100", "01.07.2032", "6,3"]])
    assert list(df["Maturity"]) == [pd.Timestamp("2032-06-01"), pd.Timestamp("2032-07-01")]
    assert list(df["Coupon"]) == [6.5, 6.3]


# --- Diversificarea din registrul `Tranzactii` (15.12.2026): același total ca „Poziții și rezultate” -----------------
def _ledger_frames():
    """Registru sintetic evaluat. Cursuri: USD = 4, EUR = 5.
    AAA     10 × 100 USD                     = 1.000 USD = 4.000 RON
    BBB.RO 100 ×  20 RON                     =            2.000 RON
    R1BOND  10 × 102 (% din 100) EUR         = 1.020 EUR = 5.100 RON
    Numerar Tradeville 400 RON; IBKR 100 EUR = 500 RON; XTB 0 USD (ignorat)
    Total = 4.000 + 2.000 + 5.100 + 400 + 500 = 12.000 RON
    """
    from analytics import ledger as L
    valued = pd.DataFrame([
        {"Symbol": "AAA", "Class": "Actiuni SUA", "Currency": "USD", "Quantity": 10.0, "Price": 100.0,
         "PriceSource": L.PRICE_LIVE, "PriceDate": pd.NaT, "MarketValue": 1000.0},
        {"Symbol": "BBB.RO", "Class": "Actiuni RO", "Currency": "RON", "Quantity": 100.0, "Price": 20.0,
         "PriceSource": L.PRICE_CLOSE, "PriceDate": pd.NaT, "MarketValue": 2000.0},
        {"Symbol": "R1BOND", "Class": "Obligatiuni", "Currency": "EUR", "Quantity": 10.0, "Price": 102.0,
         "PriceSource": L.PRICE_MANUAL, "PriceDate": pd.Timestamp("2026-12-13"), "MarketValue": 1020.0},
    ])
    cash = pd.DataFrame([{"Broker": "Tradeville", "Currency": "RON", "Cash": 400.0},
                         {"Broker": "IBKR", "Currency": "EUR", "Cash": 100.0},
                         {"Broker": "XTB", "Currency": "USD", "Cash": 0.0}])
    return valued, cash


def test_ledger_inputs_total_equals_ledger_consolidation():
    from analytics import ledger as L
    valued, cash = _ledger_frames()
    meta = pd.DataFrame([{"Symbol": "R1BOND", "Quantity": 99.0, "Price": 1.0, "Nominal": 100.0, "Currency": "EUR",
                          "Date": "", "NominalProxy": False, "Maturity": pd.Timestamp("2032-06-01"), "Coupon": 6.5}])
    pf, bonds, cash_in, fixed = dv.ledger_inputs(valued, cash, meta)
    assert list(pf["Symbol"]) == ["AAA", "BBB.RO"]
    assert fixed["AAA"][0] == 100.0 and fixed["BBB.RO"][0] == 20.0
    # cantitatea titlului vine din registru (10), nu din foaie (99); scadența și cuponul din foaie
    assert bonds.loc[0, "Quantity"] == 10.0 and bonds.loc[0, "Price"] == 102.0 and bonds.loc[0, "Coupon"] == 6.5
    assert len(cash_in) == 2                                  # numerarul 0 nu devine rând
    fx = {"USD": 4.0, "EUR": 5.0}
    holdings, problems = dv.value_holdings(pf, bonds, cash_in, prices={}, fx=fx, fixed_prices=fixed)
    assert problems == []
    assert holdings["ValueRON"].sum() == pytest.approx(12000.0)
    # aceeași valoare ca `ledger.consolidate` (cardul „Valoare totală azi”)
    results = pd.DataFrame([{"Currency": "USD", "MarketValue": 1000.0}, {"Currency": "RON", "MarketValue": 2000.0},
                            {"Currency": "EUR", "MarketValue": 1020.0}])
    _, total, _ = L.consolidate(results, cash, fx)
    assert holdings["ValueRON"].sum() == pytest.approx(total)
    assert set(holdings.loc[holdings["Symbol"] == "AAA", "PriceSource"]) == {"registru (live)"}


def test_ledger_inputs_missing_price_is_flagged_not_zero():
    valued, cash = _ledger_frames()
    valued.loc[0, "Price"] = np.nan
    pf, bonds, cash_in, fixed = dv.ledger_inputs(valued, cash)
    assert "AAA" not in fixed
    holdings, problems = dv.value_holdings(pf, bonds, cash_in, prices={}, fx={"USD": 4.0, "EUR": 5.0},
                                           fixed_prices=fixed)
    assert "AAA" not in set(holdings["Symbol"])
    assert any("AAA" in p for p in problems)


def test_sheet_differences_reports_stale_sheets():
    valued, cash = _ledger_frames()
    pf, bonds, cash_in, _ = dv.ledger_inputs(valued, cash)
    sheet_pf = pd.DataFrame({"Symbol": ["AAA", "BBB.RO", "ZZZ-USD"], "Quantity": [9.75, 100.0, 2.0]})
    sheet_bonds = pd.DataFrame({"Symbol": ["R1BOND"], "Quantity": [10.0]})
    sheet_cash = pd.DataFrame({"Broker": ["Tradeville", "IBRK"], "Currency": ["RON", "EUR"],
                               "Amount": [400.4, 150.5]})
    d = dv.sheet_differences(pf, bonds, cash_in, sheet_pf, sheet_bonds, sheet_cash)
    assert any(x.startswith("ZZZ-USD: în foi (2)") for x in d)
    assert any(x.startswith("AAA: registru 10, foi 9,75") for x in d)
    assert "Numerar IBKR EUR: registru 100, foaia Cash 150,5 (diferență 50,5)." in d
    assert not any("Tradeville" in x for x in d)               # 0,40 RON = rotunjire, sub prag
    assert not any(x.startswith("BBB.RO") or x.startswith("R1BOND") for x in d)
