"""Teste pentru analytics/diversification_deep.py. Valori sintetice, calculate manual (portofoliul din
tests/test_diversification.py: AAA 4.000, BBB.RO 2.000, VWCE 1.000, PPFB 2.500, titlu 5.100, numerar 400 RON)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from analytics import diversification as dv
from analytics import diversification_deep as dd
from data.portfolio_sheet import cell_number
from tests.test_diversification import LT_CSV  # noqa: F401  (aceeași defalcare)
from tests.test_diversification import holdings, lt  # noqa: F401  (fixture-uri)


def test_expunere_romania(holdings):
    ro = dd.romania_exposure(holdings)
    assert ro["total"] == pytest.approx(2000 + 5100 + 400)
    assert ro["pct"] == pytest.approx(0.5)


def test_titlu_la_par_randament_egal_cu_cuponul():
    m = dd.bond_metrics(100.0, 5.0, "2029-01-01", "2026-01-01")
    assert m["ytm"] == pytest.approx(0.05, abs=2e-4)
    # Macaulay la 3 ani, 5%: (5/1,05·1 + 5/1,05²·2 + 105/1,05³·3)/100 = 2,8594; modificată = 2,8594/1,05 = 2,7232
    assert m["mod_duration"] == pytest.approx(2.7232, abs=5e-3)
    assert dd.bond_metrics(100.0, 5.0, "2020-01-01", "2026-01-01") is None
    assert dd.bond_metrics(100.0, np.nan, "2029-01-01", "2026-01-01") is None


def test_dobanda_acumulata_pret_curat():
    # Cupon 6%, plătit la 1 iulie; azi = 1 ianuarie → jumătate de perioadă scursă, acumulat 3. Prețul curat 100 =
    # plătit 103; randamentul trebuie să fie ~6% (la par), nu ~12% cum ar ieși ignorând dobânda acumulată.
    m = dd.bond_metrics(100.0, 6.0, "2031-07-01", "2027-01-01")
    assert m["accrued"] == pytest.approx(3.0, abs=0.05)          # zile / 365,25: 181 de zile ≈ 0,4956 ani
    assert m["ytm"] == pytest.approx(0.06, abs=1.5e-3)


def test_titlu_peste_par_randament_sub_cupon():
    m = dd.bond_metrics(103.78, 6.0, "2032-06-15", "2026-12-14")
    assert m["ytm"] < 0.06 and m["mod_duration"] > 4


def test_stres(holdings, lt):
    sc = {"name": "T", "bet": -0.2, "sp": -0.1, "global": -0.1, "gold": 0.0, "crypto": 0.0, "ro_rates_pp": 1.0,
          "fx": {"EUR": 0.1, "USD": 0.0}, "desc": ""}
    df, skipped = dd.stress_test(holdings, [sc], betas={"BBB.RO": 1.5}, durations={"R1BOND": 4.0}, lookthrough=lt)
    r = df.iloc[0]
    # Cursul se aplică pe valuta ECONOMICĂ: VWCE = 63% USD + 8% EUR + 29% „Altele” (→ USD, proxy); aurul → USD.
    # AAA −400; BBB 1,5 × −20% × 2.000 = −600; VWCE local −10%, curs 8% × 10% = +0,8% → (0,9 × 1,008 − 1) × 1.000
    # = −92,8; PPFB: aur în USD, șoc 0 → 0; titlu EUR: (1 − 0,04) × 1,1 − 1 = 5,6% × 5.100 = +285,6; numerar RON 0
    assert r[dv.CLASS_STOCK] == pytest.approx(-1000)
    assert r[dv.CLASS_ETF] == pytest.approx(-92.8)
    assert r[dv.CLASS_GOLD] == pytest.approx(0.0)
    assert r[dv.CLASS_BOND] == pytest.approx(285.6)
    assert r["Total RON"] == pytest.approx(-807.2)
    assert r["Total %"] == pytest.approx(-807.2 / 150)
    assert skipped == []
    df2, skipped = dd.stress_test(holdings, [sc], lookthrough=lt)    # titlul fără durată: doar cursul (+10%)
    assert skipped == ["R1BOND"] and df2.iloc[0][dv.CLASS_BOND] == pytest.approx(510)
    assert df2.iloc[0]["Fără dobândă RON"] == pytest.approx(5100) and r["Fără dobândă RON"] == 0
    sc0 = dict(sc, ro_rates_pp=0.0)
    _, skipped = dd.stress_test(holdings, [sc0], lookthrough=lt)       # fără șoc de dobândă nu lipsește nimic
    assert skipped == []


def test_curs_pe_valuta_economica():
    assert dd.fx_shock({"USD": 0.6, "EUR": 0.4}, {"EUR": -0.05, "USD": -0.08}) == pytest.approx(-0.068)
    assert dd.fx_shock({"DKK": 1.0}, {"EUR": 0.1, "USD": 0.0}) == pytest.approx(0.1)     # DKK legat de EUR
    assert dd.fx_shock({dv.CURRENCY_GOLD: 1.0}, {"EUR": 0.1, "USD": 0.03}) == pytest.approx(0.03)
    assert dd.fx_shock({"RON": 1.0}, {"EUR": 0.1}) == 0.0


def test_simulator_numerar_din_valuta_tintei():
    h = pd.DataFrame([
        {"Symbol": "N1", "Class": dv.CLASS_CASH, "Currency": "RON", "Value": 1000.0, "ValueRON": 1000.0,
         "Issuer": None, "Broker": "Tradeville", "Country": None, "Sector": None, "PriceSource": ""},
        {"Symbol": "N2", "Class": dv.CLASS_CASH, "Currency": "EUR", "Value": 200.0, "ValueRON": 1000.0,
         "Issuer": None, "Broker": "Tradeville", "Country": None, "Sector": None, "PriceSource": ""},
        {"Symbol": "N3", "Class": dv.CLASS_CASH, "Currency": "EUR", "Value": 100.0, "ValueRON": 500.0,
         "Issuer": None, "Broker": "IBKR", "Country": None, "Sector": None, "PriceSource": ""},
        {"Symbol": "N4", "Class": dv.CLASS_CASH, "Currency": "USD", "Value": 100.0, "ValueRON": 400.0,
         "Issuer": None, "Broker": "XTB", "Country": None, "Sector": None, "PriceSource": ""}])
    new, msg = dd.simulate(h, {"VWCE.DE": 1800})
    v = new.set_index("Symbol")["ValueRON"]
    # 500 din EUR la IBKR, 1.000 din EUR la Tradeville, 300 din USD; leii rămân neatinși
    assert v["N3"] == pytest.approx(0) and v["N2"] == pytest.approx(0)
    assert v["N4"] == pytest.approx(100) and v["N1"] == pytest.approx(1000)
    assert new.set_index("Symbol").loc["N4", "Value"] == pytest.approx(25)   # 100 USD × (100/400)
    assert sorted(new.attrs["cash_used"]) == [("IBKR", "EUR", 500.0), ("Tradeville", "EUR", 1000.0),
                                              ("XTB", "USD", 300.0)]
    assert dd.romania_exposure(new)["total"] == pytest.approx(1000)          # leii nu s-au mișcat


def test_beta_blume():
    assert dd.blume_beta(0.6) == pytest.approx(0.7333, abs=1e-4)
    assert dd.blume_beta(1.0) == pytest.approx(1.0)
    assert dd.blume_beta(None) is None


def test_simulator(holdings, lt):
    new, msg = dd.simulate(holdings, {"VWCE.DE": 200})
    assert msg is None
    v = new.groupby("Symbol")["ValueRON"].sum()
    assert v["VWCE.DE"] == pytest.approx(1200)
    assert new.loc[new["Class"] == dv.CLASS_CASH, "ValueRON"].sum() == pytest.approx(200)
    assert new["ValueRON"].sum() == pytest.approx(15000)                      # banii doar se mută
    new, msg = dd.simulate(holdings, {"TITLURI_RO": 100, "SXR8.DE": 100})
    assert set(new["Symbol"]) >= {"SXR8.DE", "Titluri RO (simulat)"}
    _, msg = dd.simulate(holdings, {"PPFB.DE": 1000})
    assert msg and "depășește" in msg


def test_sumar(holdings, lt):
    m = dd.summary_metrics(holdings, lt)
    assert m["ro_pct"] == pytest.approx(0.5) and m["cash_pct"] == pytest.approx(400 / 15000)
    assert m["top_sector"] == "Technology"
    assert m["sigma"] is None


def test_venituri():
    led = pd.DataFrame([
        {"Date": pd.Timestamp("2026-06-01"), "Symbol": "TLV.RO", "Type": "DIV", "Currency": "RON", "Amount": 1000.0},
        {"Date": pd.Timestamp("2026-06-01"), "Symbol": "TLV.RO", "Type": "TAX", "Currency": "RON", "Amount": -100.0},
        {"Date": pd.Timestamp("2026-08-01"), "Symbol": "R1", "Type": "COUPON", "Currency": "EUR", "Amount": 100.0},
        {"Date": pd.Timestamp("2025-01-01"), "Symbol": "SNP.RO", "Type": "DIV", "Currency": "RON", "Amount": 999.0},
        {"Date": pd.Timestamp("2026-07-01"), "Symbol": "AAPL", "Type": "DIV", "Currency": "GBP", "Amount": 5.0},
    ])
    df, s = dd.income_by_source(led, {"EUR": 5.0}, pd.Timestamp("2026-12-14"), held=["TLV.RO"])
    t = df.set_index("Sursă")
    assert t.loc["R1", "Deținut azi"] == "nu" and s["net_held"] == pytest.approx(900)
    assert s["bonds_pct"] == pytest.approx(500 / 1400) and s["top_is_coupon"] is False
    assert t.loc["TLV.RO", "Net RON"] == pytest.approx(900)
    assert t.loc["R1", "Net RON"] == pytest.approx(500)
    assert "SNP.RO" not in t.index                      # în afara ferestrei de 12 luni
    assert s["net"] == pytest.approx(1400) and s["missing_fx"] == ["GBP"]
    assert s["hhi"] == pytest.approx((900 / 1400) ** 2 + (500 / 1400) ** 2)


def test_istoric_si_propuneri(holdings):
    m = dd.summary_metrics(holdings, dv.load_lookthrough(LT_CSV))
    row = dd.snapshot_row(date(2026, 12, 14), m)
    assert row[0] == "2026-12-14" and row[1] == 15000 and row[2] == 50.0 and row[10] == ""
    hist = dd.parse_history([dd.HISTORY_COLUMNS, row], cell_number)
    assert dd.month_logged(hist, date(2026, 12, 31)) and not dd.month_logged(hist, date(2027, 1, 1))
    assert hist.loc[0, "Romania_pct"] == 50.0 and np.isnan(hist.loc[0, "Vol_pct"])
    # R10: 50% nu depășește pragul; R11: 15.000 RON < 80% × 20.000 EUR × 1
    ids = [p["id"] for p in dd.deep_proposals(holdings, eur_ron=1.0)]
    assert "R10" not in ids and "R11" not in ids
    h2 = holdings.copy()
    h2.loc[h2["Symbol"] == "R1BOND", "ValueRON"] = 9000                 # România 11.400 / 18.900 = 60%
    assert "R10" in [p["id"] for p in dd.deep_proposals(h2)]
