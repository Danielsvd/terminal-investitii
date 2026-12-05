"""Teste pentru costurile și reținerile pe broker și an. Toate datele sunt inventate (repo-ul e public)."""
import numpy as np
import pandas as pd
import pytest

from analytics import ledger as L


def ledger(*rows):
    """Registru tipizat din rânduri: Date, Symbol, Class, Type, Quantity, Price, Currency, Fees, Amount, Broker, ID, Notes."""
    values = [L.COLUMNS] + [list(r) for r in rows]
    df, problems = L.parse_ledger(values)
    assert problems == []
    return df


ROWS = (
    # Tradeville, cumpărare: 100 × 10 = 1000; comision 6,5; taxe de piață 0,6 (0,06%) → Amount −1007,1
    ["2024-03-01 10:00:00", "AAA.RO", "Actiuni RO", "BUY", "100", "10", "RON", "6,5", "-1007,1", "Tradeville", "t1", ""],
    # Tradeville, vânzare: 100 × 12 = 1200; comision 7,8; impozit 1% din profit (≈ 2) → Amount 1190,2
    ["2024-09-02 11:00:00", "AAA.RO", "Actiuni RO", "SELL", "100", "12", "RON", "7,8", "1190,2", "Tradeville", "t2", ""],
    # Tradeville, titlu de stat: diferența e dobânda acumulată, nu cost
    ["2024-05-02 11:00:00", "R2604A", "Obligatiuni", "SELL", "10", "100", "RON", "1,5", "1080", "Tradeville", "t3", ""],
    # Tradeville, dividend net 92 (după impozit 8% în 2024), comision 0,92 → Amount 91,08
    ["2024-06-20 12:00:00", "AAA.RO", "Actiuni RO", "DIV", "", "", "RON", "0,92", "91,08", "Tradeville", "t4", "dividend AAA"],
    # Tradeville, cupon: fără impozit estimat
    ["2024-04-15 12:00:00", "R2604A", "Obligatiuni", "COUPON", "", "", "RON", "", "50", "Tradeville", "t5", "plata cupon"],
    # Tradeville, răscumpărare de fracție: fără impozit estimat
    ["2024-07-01 12:00:00", "AAA.RO", "Actiuni RO", "DIV", "", "", "RON", "0", "3", "Tradeville", "t6", "Rascump fractie AAA"],
    # Tradeville, returnare de taxă: cost negativ
    ["2024-08-01 12:00:00", "", "Numerar", "FEE", "", "", "RON", "0", "2,5", "Tradeville", "t7", "Returnare taxa ASF"],
    # XTB: fără comision; Amount în altă monedă decât prețul → fără calculul diferenței
    ["2025-02-01 10:00:00", "BBB", "Actiuni SUA", "BUY", "2", "50", "EUR", "0", "-96", "XTB", "x1", ""],
    ["2025-03-01 10:00:00", "BBB", "Actiuni SUA", "TAX", "", "", "USD", "0", "-0,15", "XTB", "x2", "BBB.US USD WHT 15%"],
    ["2025-03-02 10:00:00", "BBB", "Actiuni SUA", "TAX", "", "", "USD", "0", "-0,8", "XTB", "x3", "Romania Tax 3% BBB.US"],
    ["2025-03-03 10:00:00", "BBB", "Actiuni SUA", "TAX", "", "", "USD", "0", "-0,23", "XTB", "x4", "RO tax BBB.US 2025-03-02 (1.00 RON)"],
    ["2025-03-04 10:00:00", "BBB", "Actiuni SUA", "FEE", "", "", "USD", "0", "-0,01", "XTB", "x5", "Sec Fee adj BBB.US 20250303"],
    ["2025-03-05 10:00:00", "BBB", "Actiuni SUA", "FEE", "", "", "USD", "0", "0,01", "XTB", "x6", "corr Sec Fee adj BBB.US 20250303"],
    # IBKR: comision 1,25 în moneda titlului, taxă de stat 3 (0,3% din 1000) → Amount −1004,25
    ["2026-02-01 10:00:00", "CCC.PA", "Actiuni UE", "BUY", "10", "100", "EUR", "1,25", "-1004,25", "IBKR", "IB-1", ""],
    # IBKR: comision la schimbul valutar, rând FEE separat
    ["2026-02-01 10:00:00", "", "Numerar", "FEE", "", "", "USD", "-2", "-2", "IBKR", "IB-2-FEE", "Comision EUR.USD"],
    ["2026-03-01 10:00:00", "CCC.PA", "Actiuni UE", "TAX", "", "", "EUR", "0", "-4", "IBKR", "IB-3", "Withholding"],
    ["2026-03-02 10:00:00", "", "Numerar", "FEE", "", "", "USD", "0", "-10", "IBKR", "IB-4", "Market data"],
)


def costs():
    out, problems = L.broker_costs(ledger(*ROWS))
    assert problems == []
    return out


def cost(table, broker, category):
    sel = table[(table["Broker"] == broker) & (table["Category"] == category)]
    return float(sel["Amount"].sum()) if not sel.empty else 0.0


def test_tradeville_comision_taxe_impozit():
    c = costs()
    assert cost(c, "Tradeville", L.COST_EXEC) == pytest.approx(6.5 + 7.8 + 1.5)
    assert cost(c, "Tradeville", L.COST_MARKET) == pytest.approx(0.6)                   # 1007,1 − 1000 − 6,5
    assert cost(c, "Tradeville", L.COST_GAIN_TAX) == pytest.approx(2.0)                 # 1200 − 7,8 − 1190,2
    assert cost(c, "Tradeville", L.COST_INCOME_FEE) == pytest.approx(0.92)
    assert cost(c, "Tradeville", L.COST_OTHER) == pytest.approx(-2.5)                   # returnare


def test_obligatiunile_nu_au_diferenta_calculata():
    c = costs()
    assert c[c["ID"] == "t3"]["Category"].tolist() == [L.COST_EXEC]                     # doar comisionul, nu dobânda


def test_impozit_dividend_proxy_doar_pe_dividende_nete():
    c = costs()
    proxy = c[c["Category"] == L.COST_DIV_TAX_PROXY]
    assert proxy["ID"].tolist() == ["t4"]                                               # nu cupon, nu fracție
    assert proxy["Amount"].iloc[0] == pytest.approx(92 / 0.92 - 92)                     # = 8,00


@pytest.mark.parametrize("year,rate", [(2020, 0.05), (2022, 0.05), (2023, 0.08), (2024, 0.08), (2025, 0.10), (2026, 0.16)])
def test_cote_impozit_dividende(year, rate):
    assert L.ro_dividend_tax_rate(year) == rate


def test_xtb_impozite_si_sec():
    c = costs()
    assert cost(c, "XTB", L.COST_EXEC) == 0.0
    assert cost(c, "XTB", L.COST_MARKET) == 0.0                                         # fără diferență la XTB
    assert cost(c, "XTB", L.COST_DIV_TAX) == pytest.approx(0.15)
    assert cost(c, "XTB", L.COST_GAIN_TAX) == pytest.approx(0.8 + 0.23)
    sec = c[(c["Broker"] == "XTB") & (c["Category"] == L.COST_SEC)]
    assert len(sec) == 2 and sec["Amount"].sum() == pytest.approx(0.0)                 # taxă + corecție


def test_ibkr_comision_taxe_retinere():
    c = costs()
    assert cost(c, "IBKR", L.COST_EXEC) == pytest.approx(1.25 + 2.0)
    assert cost(c, "IBKR", L.COST_MARKET) == pytest.approx(3.0)                         # 1004,25 − 1000 − 1,25
    assert cost(c, "IBKR", L.COST_DIV_TAX) == pytest.approx(4.0)
    assert cost(c, "IBKR", L.COST_OTHER) == pytest.approx(10.0)


def test_diferenta_negativa_e_raportata_nu_trecuta_la_cost():
    df = ledger(["2024-03-01 10:00:00", "AAA.RO", "Actiuni RO", "BUY", "100", "10", "RON", "5", "-1000", "Tradeville", "t1", ""])
    out, problems = L.broker_costs(df)
    assert out["Category"].tolist() == [L.COST_EXEC]
    assert len(problems) == 1 and "AAA.RO" in problems[0]


def test_tabel_pe_ani_si_total():
    table = L.costs_by_year(costs())
    row = table[(table["Year"] == 2024) & (table["Currency"] == "RON")].iloc[0]
    assert row[L.COST_EXEC] == pytest.approx(15.8)
    assert row[L.COST_SEC] == 0.0                                                       # categorie prezentă în alt an
    assert row["Total"] == pytest.approx(15.8 + 0.6 + 2.0 + 0.92 - 2.5 + 8.0)
    assert list(table.columns[:2]) == ["Year", "Currency"]
    assert table.columns[-1] == "Total"


def test_conversie_ron_si_total_lipsa_fara_curs():
    c = costs()
    fx = pd.DataFrame({"EUR": [5.0], "USD": [4.5]}, index=pd.to_datetime(["2025-01-01"]))
    based, problems = L.costs_in_base(c, fx)
    eur_2026 = based[(based["Currency"] == "EUR") & (based["Year"] == 2026)]
    assert eur_2026["AmountBase"].sum() == pytest.approx((1.25 + 3.0 + 4.0) * 5.0)
    assert (based.loc[based["Currency"] == "RON", "Rate"] == 1.0).all() and problems == []
    table = L.costs_by_year(based, value="AmountBase", by_currency=False)
    assert table.loc[table["Year"] == 2024, "Total"].iloc[0] == pytest.approx(15.8 + 0.6 + 2.0 + 0.92 - 2.5 + 8.0)
    assert table.loc[table["Year"] == 2026, "Total"].iloc[0] == pytest.approx((1.25 + 3.0 + 4.0) * 5.0 + (2.0 + 10.0) * 4.5)


def test_total_lipsa_cand_lipseste_un_curs():
    c = costs()
    fx = pd.DataFrame({"EUR": [5.0]}, index=pd.to_datetime(["2020-01-01"]))           # fără USD
    based, problems = L.costs_in_base(c, fx)
    assert problems and all("USD" in p for p in problems)
    table = L.costs_by_year(based, value="AmountBase", by_currency=False)
    assert np.isnan(table.loc[table["Year"] == 2025, "Total"].iloc[0])                  # nu total parțial
    assert table.loc[table["Year"] == 2024, "Total"].iloc[0] == pytest.approx(24.82)


def test_registru_fara_costuri():
    out, problems = L.broker_costs(ledger(
        ["2024-01-10 10:00:00", "", "Numerar", "DEPOSIT", "", "", "RON", "0", "3000", "Tradeville", "d1", ""]))
    assert out.empty and problems == []
    assert list(L.costs_by_year(out).columns) == ["Year", "Currency", "Total"]


def test_tabel_pe_brokeri_in_ron():
    fx = pd.DataFrame({"EUR": [5.0], "USD": [4.5]}, index=pd.to_datetime(["2020-01-01"]))
    based, _ = L.costs_in_base(costs(), fx)
    table = L.costs_by_year(based, value="AmountBase", by_currency=False, column="Broker")
    assert list(table.columns) == ["Year", "IBKR", "Tradeville", "XTB", "Total"]
    row = table[table["Year"] == 2025].iloc[0]
    assert row["XTB"] == pytest.approx((0.15 + 0.8 + 0.23) * 4.5) and row["Tradeville"] == 0.0
    assert row["Total"] == pytest.approx(row["XTB"])
