"""Teste pentru analytics/model_portfolio.py. Valori sintetice, calculate manual.

Portofoliul de probă, 10.000 RON: VWCE 2.000, AAA (SUA) 1.000, BBB.RO 1.500, aur 500, titlu 2.500, cripto 500,
numerar 2.000. Modelul „Echilibrat”: global 40, România 15, aur 15, titluri 30."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from analytics import diversification as dv
from analytics import diversification_deep as dd
from analytics import model_portfolio as mp
from data.portfolio_sheet import cell_number


def _row(symbol, cls, value, country=None):
    return {"Symbol": symbol, "Class": cls, "Currency": "EUR", "Value": value, "ValueRON": float(value),
            "Issuer": symbol, "Broker": "X", "Country": country, "Sector": None, "PriceSource": "test"}


@pytest.fixture
def holdings():
    return pd.DataFrame([
        _row("VWCE.DE", dv.CLASS_ETF, 2000), _row("AAA", dv.CLASS_STOCK, 1000, "United States"),
        _row("BBB.RO", dv.CLASS_STOCK, 1500, "Romania"), _row("PPFB.DE", dv.CLASS_GOLD, 500),
        _row("R9999", dv.CLASS_BOND, 2500, "Romania"), _row("CCC-USD", dv.CLASS_CRYPTO, 500),
        _row("Numerar EUR (X)", dv.CLASS_CASH, 2000)])


@pytest.fixture
def model():
    return mp.default_model("Echilibrat")


# --- modelul ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(mp.DEFAULT_MODELS))
def test_modelele_implicite_sunt_valide_si_au_istoric(name):
    m = mp.default_model(name)
    assert mp.validate_model(m) == []
    assert mp.reference_return(m) is not None and mp.reference_shock(m) is not None


def test_sunt_cinci_modele():
    assert len(mp.DEFAULT_MODELS) == 5


@pytest.mark.parametrize("name,y10,y30,shock", [
    ("Echilibrat", 10.8, 6.9, -33.7), ("Creștere globală", 12.2, 8.0, -48.2), ("Dinamic", 15.2, 8.9, -52.3),
    ("Guda original", 15.4, 8.7, -62.3), ("Guda adaptat", 13.8, 8.1, -49.8)])
def test_cifrele_din_propunere(name, y10, y30, shock):
    m = mp.default_model(name)
    assert 100 * mp.reference_return(m, mp.REF_10Y) == pytest.approx(y10, abs=0.06)
    assert 100 * mp.reference_return(m, mp.REF_30Y) == pytest.approx(y30, abs=0.06)
    assert 100 * mp.reference_shock(m) == pytest.approx(shock, abs=0.06)


def test_randament_compus_calculat_manual():
    # 50% la +21% și 50% la 0%: √1,21 − 1 = 10%. Șoc: 0,5·(−40%) + 0,5·0 = −20%.
    ref = {"AAA": (0.21, 0.0, -0.4), "BBB": (0.0, 0.0, 0.0)}
    m = mp.model_frame([(mp.C_US, "AAA", 50), (mp.C_GOLD, "BBB", 50)])
    assert mp.reference_return(m, reference=ref) == pytest.approx(0.10)
    assert mp.reference_shock(m, reference=ref) == pytest.approx(-0.20)


def test_ticker_schimbat_fara_istoric_da_none(model):
    model.loc[model["Component"] == mp.C_GLOBAL, "Symbol"] = "ALTUL.DE"
    assert mp.validate_model(model) == []
    assert mp.reference_return(model) is None and mp.reference_shock(model) is None


def test_normalizare_ticker():
    assert mp.model_frame([(" Aur ", " ppfb.de ", "100")]).iloc[0].tolist() == ["Aur", "PPFB.DE", 100.0]


@pytest.mark.parametrize("rows,fragment", [
    ([], "niciun rând"),
    ([(mp.C_US, "AAA", 60), (mp.C_GOLD, "BBB", 30)], "90,00%"),
    ([(mp.C_US, "AAA", 50), (mp.C_NDX, "aaa", 50)], "mai multe ori: AAA"),
    ([(mp.C_US, "AAA", 110), (mp.C_GOLD, "BBB", -10)], "Rândul 2: ponderea"),
    ([(mp.C_US, "AAA", None), (mp.C_GOLD, "BBB", 100)], "Rândul 1: ponderea"),
    ([("Altceva", "AAA", 100)], "componentă necunoscută"),
    ([(mp.C_US, "", 100)], "ticker lipsă"),
    ([(mp.C_US, "<B>X</B>", 100)], "ticker lipsă sau invalid"),
    ([(mp.C_US, mp.BONDS_SYMBOL, 100)], "se folosește doar cu"),
    ([(mp.C_BOND, "AAA", 100)], "se folosește doar cu"),
])
def test_validare_erori(rows, fragment):
    assert any(fragment in e for e in mp.validate_model(mp.model_frame(rows)))


# --- încadrarea -------------------------------------------------------------------------------------------------------
def test_incadrare_pe_componente_si_pe_ticker(holdings, model):
    r = mp.compare(holdings, model)
    # min: global 30/40 → 30; RO 15/15 → 15; aur 5/15 → 5; titluri 25/30 → 25. Total 75%.
    assert r["fit"] == pytest.approx(0.75)
    # ticker exact: VWCE 20 + aur 5 + titluri 25 = 50% (AAA și BBB.RO nu sunt în model)
    assert r["fit_exact"] == pytest.approx(0.50)
    assert r["outside"] == pytest.approx({"Numerar": 0.20, "Cripto": 0.05, "Fără loc în model": 0.0, "Neîncadrat": 0.0})
    t = r["table"].set_index("Component")
    assert t["GapRON"].to_dict() == pytest.approx({mp.C_GLOBAL: -1000, mp.C_RO: 0, mp.C_GOLD: -1000, mp.C_BOND: -500})
    assert t.loc[mp.C_GLOBAL, "Symbols"] == ["VWCE.DE", "AAA"]
    assert t["State"].to_dict() == {mp.C_GLOBAL: mp.STATE_UNDER, mp.C_RO: mp.STATE_OK, mp.C_GOLD: mp.STATE_UNDER,
                                    mp.C_BOND: mp.STATE_OK}      # exact −5 pp = încă în bandă
    assert t["Current"].sum() + sum(r["outside"].values()) == pytest.approx(1.0)


def test_incadrarea_e_100_minus_jumatate_din_abateri(holdings, model):
    r = mp.compare(holdings, model)
    total_gap = r["table"]["Gap"].abs().sum() + sum(r["outside"].values())
    assert r["fit"] == pytest.approx(1 - total_gap / 2)


def test_portofoliu_identic_cu_modelul(model):
    h = pd.DataFrame([_row("VWCE.DE", dv.CLASS_ETF, 40), _row("TVBETETF.RO", dv.CLASS_STOCK, 15, "Romania"),
                      _row("PPFB.DE", dv.CLASS_GOLD, 15), _row("R1", dv.CLASS_BOND, 20), _row("R2", dv.CLASS_BOND, 10)])
    r = mp.compare(h, model)
    assert r["fit"] == pytest.approx(1.0) and r["fit_exact"] == pytest.approx(1.0)
    assert set(r["table"]["State"]) == {mp.STATE_OK}


def test_banda_relativa_pentru_tinte_mici():
    # Țintă 8%: banda = 25% din 8 = 2 pp, nu 5 pp.
    assert mp._state(0.105, 0.08) == mp.STATE_OVER
    assert mp._state(0.095, 0.08) == mp.STATE_OK
    assert mp._state(0.055, 0.08) == mp.STATE_UNDER


def test_rezerva_de_numerar_iese_din_baza(holdings, model):
    r = mp.compare(holdings, model, cash_reserve=2000)
    # Baza 8.000: 37,5/40 + 18,75/15 + 6,25/15 + 31,25/30 → 37,5 + 15 + 6,25 + 30 = 88,75%
    assert r["base"] == pytest.approx(8000) and r["fit"] == pytest.approx(0.8875)
    assert r["outside"]["Numerar"] == 0 and r["cash"] == 0
    assert mp.compare(holdings, model, cash_reserve=9999)["reserve"] == pytest.approx(2000)


def test_componenta_lipsa_din_model_trece_la_rezerva_sau_in_afara(holdings):
    r = mp.compare(holdings, mp.default_model("Guda original"))
    pos = r["positions"].set_index("Symbol")["Component"]
    assert pos["AAA"] == mp.C_US and pos["VWCE.DE"] == mp.C_GLOBAL
    assert pos["R9999"] == mp.OUT_NO_SLOT and pos["PPFB.DE"] == mp.OUT_NO_SLOT     # fără titluri și aur în model
    assert r["outside"][mp.OUT_NO_SLOT] == pytest.approx(0.30) and r["outside"][mp.OUT_OTHER] == 0


@pytest.mark.parametrize("symbol,cls,country,expected", [
    ("NVO", dv.CLASS_STOCK, "Denmark", mp.C_EU), ("TSM", dv.CLASS_STOCK, "Taiwan", mp.C_EM),
    ("SONY", dv.CLASS_STOCK, "Japan", mp.C_GLOBAL), ("TLV.RO", dv.CLASS_STOCK, None, mp.C_RO),
    ("TVBETETF.RO", dv.CLASS_ETF, None, mp.C_RO), ("SXRV.DE", dv.CLASS_ETF, None, mp.C_NDX),
    ("XYZ.DE", dv.CLASS_ETF, None, None), ("ABC", dv.CLASS_STOCK, None, None), ("ABC", dv.CLASS_STOCK, np.nan, None)])
def test_componenta_fireasca(symbol, cls, country, expected):
    assert mp.natural_component(symbol, cls, country) == expected


def test_tara_lipsa_nu_se_ghiceste(model):
    h = pd.DataFrame([_row("VWCE.DE", dv.CLASS_ETF, 90), _row("ABC", dv.CLASS_STOCK, 10)])
    r = mp.compare(h, model)
    assert r["outside"][mp.OUT_OTHER] == pytest.approx(0.10)
    assert any(p.startswith("ABC") for p in r["problems"])


def test_fara_valoare_da_none(holdings, model):
    assert mp.compare(holdings.iloc[0:0], model) is None
    only_cash = holdings[holdings["Class"] == dv.CLASS_CASH]
    assert mp.compare(only_cash, model, cash_reserve=2000) is None


# --- rebalansarea -----------------------------------------------------------------------------------------------------
def test_bani_din_numerar_impartiti_proportional(holdings, model):
    # Lipsuri 1.000 / 1.000 / 500; 1.250 RON = jumătate din ele. Încadrarea: 75% + 12,5%.
    p, msg = mp.plan_buys(mp.compare(holdings, model), from_cash=1250, min_order=0)
    assert msg is None
    assert p["orders"] == pytest.approx({mp.C_GLOBAL: 500, mp.C_GOLD: 500, mp.C_BOND: 250})
    assert p["fit_after"] == pytest.approx(0.875) and p["leftover"] == pytest.approx(0)


def test_minimul_pe_ordin_aduna_banii(holdings, model):
    # 500/500/250 sunt sub 1.000; rămâne un singur ordin, cel mult lipsa componentei (1.000), iar 250 nefolosiți.
    p, _ = mp.plan_buys(mp.compare(holdings, model), from_cash=1250)
    assert list(p["orders"].values()) == pytest.approx([1000])
    assert p["leftover"] == pytest.approx(250) and len(p["skipped"]) == 2


def test_bani_noi_maresc_baza(holdings, model):
    # Baza 20.000; lipsuri 5.000 / 1.500 / 2.500 / 3.500 = 12.500; 10.000 = 80% din ele.
    p, _ = mp.plan_buys(mp.compare(holdings, model), new_money=10000)
    assert p["orders"] == pytest.approx({mp.C_GLOBAL: 4000, mp.C_RO: 1200, mp.C_GOLD: 2000, mp.C_BOND: 2800})
    assert p["fit_after"] == pytest.approx(0.875)


def test_mai_multi_bani_decat_lipsa(holdings, model):
    p, _ = mp.plan_buys(mp.compare(holdings, model), from_cash=2000, new_money=1000, min_order=0)
    # Baza 11.000; lipsuri: 4.400−3.000, 1.650−1.500, 1.650−500, 3.300−2.500 = 1.400+150+1.150+800 = 3.500 > 3.000
    assert p["used"] == pytest.approx(3000) and p["orders"][mp.C_RO] == pytest.approx(150 * 3000 / 3500)


@pytest.mark.parametrize("kw", [{"from_cash": 2001}, {"from_cash": -1}, {"new_money": float("nan")}, {}])
def test_sume_refuzate(holdings, model, kw):
    plan, msg = mp.plan_buys(mp.compare(holdings, model), **kw)
    assert plan is None and msg


def test_componenta_sub_minim_raportata_fara_ordine(holdings, model):
    p, _ = mp.plan_buys(mp.compare(holdings, model), from_cash=100)
    assert p["orders"] == {} and p["leftover"] == pytest.approx(100) and p["fit_after"] == pytest.approx(0.75)


# --- citirea foii -----------------------------------------------------------------------------------------------------
HEAD = ["Model", "Componenta", "Symbol", "Pondere", "Data"]


def _sheet(name):
    return [[name, c, s, str(w), "2026-12-29"] for c, s, w in mp.DEFAULT_MODELS[name]]


def test_foaia_cu_modelele_implicite_da_aceleasi_modele():
    models, problems = mp.parse_models([HEAD] + [r for n in mp.DEFAULT_MODELS for r in _sheet(n)], cell_number)
    assert problems == [] and list(models) == list(mp.DEFAULT_MODELS)
    for name, model in models.items():
        pd.testing.assert_frame_equal(model, mp.default_model(name))


def test_ponderi_in_format_romanesc_si_coloane_in_alta_ordine():
    models, problems = mp.parse_models([["Pondere", "Model", "Symbol", "Componenta"],
                                        ["62,5", "Al meu", "sxr8.de", mp.C_US], ["37,5%", "Al meu", "PPFB.DE", mp.C_GOLD],
                                        ["", "", "", ""]], cell_number)
    assert problems == [] and models["Al meu"]["Weight"].tolist() == [62.5, 37.5]


def test_model_implicit_stricat_in_foaie_revine_la_varianta_implicita():
    rows = _sheet("Dinamic")
    rows[0][3] = "abc"
    models, problems = mp.parse_models([HEAD] + rows + _sheet("Echilibrat"), cell_number)
    pd.testing.assert_frame_equal(models["Dinamic"], mp.default_model("Dinamic"))
    assert len(problems) == 1 and "Dinamic" in problems[0] and "varianta implicită" in problems[0]


def test_model_propriu_stricat_e_omis():
    models, problems = mp.parse_models([HEAD] + _sheet("Dinamic") + [["Al meu", mp.C_US, "SXR8.DE", "90", ""]], cell_number)
    assert list(models) == ["Dinamic"] and "omis" in problems[0]


@pytest.mark.parametrize("values", [None, [], [HEAD], [["Model", "Symbol"], ["X", "Y"]]])
def test_foaie_lipsa_goala_sau_fara_coloane(values):
    models, problems = mp.parse_models(values, cell_number)
    assert list(models) == list(mp.DEFAULT_MODELS) and problems


# --- efectul cumpărărilor ---------------------------------------------------------------------------------------------
@pytest.fixture
def multi_cash(holdings):
    """Numerarul de 2.000 împărțit: EUR la IBKR 600, EUR la Tradeville 500, USD la IBKR 400, RON la Tradeville 500."""
    h = holdings[holdings["Class"] != dv.CLASS_CASH]
    rows = [("EUR", "IBKR", 600), ("EUR", "Tradeville", 500), ("USD", "IBKR", 400), ("RON", "Tradeville", 500)]
    cash = [{**_row(f"Numerar {c} ({b})", dv.CLASS_CASH, v), "Currency": c, "Broker": b} for c, b, v in rows]
    return pd.concat([h, pd.DataFrame(cash)], ignore_index=True)


def _cash(h):
    c = h[(h["Class"] == dv.CLASS_CASH)]
    return {(r.Broker, r.Currency): r.ValueRON for r in c.itertuples(index=False)}


def test_cumparare_platita_intai_din_valuta_si_brokerul_activului(multi_cash):
    m = mp.default_model("Guda adaptat")
    h, msg = mp.apply_buys(multi_cash, m, {"SXR8.DE": 1600})
    # EUR la IBKR 600, apoi EUR la Tradeville 500, apoi USD 400, iar leii la urmă: 100
    assert msg is None and _cash(h) == pytest.approx({("IBKR", "EUR"): 0, ("Tradeville", "EUR"): 0, ("IBKR", "USD"): 0,
                                                      ("Tradeville", "RON"): 400})
    assert h.loc[h["Symbol"] == "SXR8.DE", "ValueRON"].tolist() == [1600]
    assert h["ValueRON"].sum() == pytest.approx(multi_cash["ValueRON"].sum())
    assert _cash(multi_cash)[("IBKR", "EUR")] == 600          # pozițiile primite rămân neschimbate


def test_banii_noi_se_folosesc_primii_si_restul_ramane_numerar(multi_cash, model):
    h, _ = mp.apply_buys(multi_cash, model, {"VWCE.DE": 700}, new_money=1000)
    assert h.attrs["cash_used"] == [(mp.NEW_MONEY_LABEL, "RON", 700)]
    assert _cash(h)[(mp.NEW_MONEY_LABEL, "RON")] == pytest.approx(300)
    assert h["ValueRON"].sum() == pytest.approx(11000)
    assert h.loc[h["Symbol"] == "VWCE.DE", "ValueRON"].tolist() == [2700]      # poziția existentă crește


@pytest.mark.parametrize("cash,new", [(1250, 0), (2000, 0), (0, 10000), (1500, 3000)])
def test_acelasi_rezultat_ca_planul(holdings, model, cash, new):
    r = mp.compare(holdings, model)
    plan, _ = mp.plan_buys(r, from_cash=cash, new_money=new, min_order=0)
    sym = dict(zip(model["Component"], model["Symbol"]))
    h, msg = mp.apply_buys(holdings, model, {sym[c]: v for c, v in plan["orders"].items()}, new_money=new)
    assert msg is None and mp.compare(h, model)["fit"] == pytest.approx(plan["fit_after"])


def test_active_noi_clasa_tara_valuta(holdings):
    m = mp.default_model("Guda adaptat")
    h, _ = mp.apply_buys(holdings, m, {"TVBETETF.RO": 100, mp.BONDS_SYMBOL: 200, "SXRV.DE": 300})
    p = h.set_index("Symbol")
    assert p.loc["TVBETETF.RO", ["Class", "Country", "Currency"]].tolist() == [dv.CLASS_STOCK, "Romania", "RON"]
    assert p.loc[mp.BONDS_SIM_LABEL, ["Class", "Country", "Currency"]].tolist() == [dv.CLASS_BOND, "Romania", "EUR"]
    assert p.loc["SXRV.DE", ["Class", "Currency"]].tolist() == [dv.CLASS_ETF, "EUR"]


@pytest.mark.parametrize("buys,new,reserve,fragment", [
    ({"VWCE.DE": 2001}, 0, 0, "disponibili"), ({"VWCE.DE": 1600}, 0, 500, "disponibili"),
    ({"VWCE.DE": -1}, 0, 0, "pozitive"), ({"VWCE.DE": 1}, -5, 0, "pozitive"), ({"ALTUL": 1}, 0, 0, "nu e în model")])
def test_cumparari_refuzate(holdings, model, buys, new, reserve, fragment):
    h, msg = mp.apply_buys(holdings, model, buys, new_money=new, cash_reserve=reserve)
    assert h is None and fragment in msg


def _returns(cols, n=120):
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(0, 0.01, (n, len(cols))), columns=cols)


def test_indicatori_inainte_si_dupa(holdings, model):
    rets = _returns(["VWCE.DE", "AAA", "BBB.RO", "PPFB.DE", "CCC-USD"])
    buys = {"PPFB.DE": 1000}
    after, _ = mp.apply_buys(holdings, model, buys)
    m0, m1, notes = mp.buy_metrics(holdings, after, buys, model, {}, rets, None, dd.summary_metrics)
    assert notes == [] and m0["cash_pct"] == pytest.approx(0.20) and m1["cash_pct"] == pytest.approx(0.10)
    assert m0["gold_pct"] == pytest.approx(0.05) and m1["gold_pct"] == pytest.approx(0.15)
    # România: BBB.RO 1.500 + titlu 2.500 = 40%, neschimbată (numerarul e în EUR)
    assert m0["ro_pct"] == pytest.approx(0.40) and m1["ro_pct"] == pytest.approx(0.40)
    # identic cu apelul direct al funcției din Diversificare
    assert m1["sigma_total"] == pytest.approx(dd.summary_metrics(after, {}, rets, None)["sigma_total"])


def test_expunerea_usd_a_etf_urilor_cotate_in_eur(holdings):
    m = mp.default_model("Guda adaptat")
    buys = {"SXRV.DE": 1000, "EUNL.DE": 500}
    after, _ = mp.apply_buys(holdings, m, buys)
    m0, m1, _ = mp.buy_metrics(holdings, after, buys, m, {}, None, None, dd.summary_metrics)
    assert m1["usd_pct"] - m0["usd_pct"] == pytest.approx((1000 + 0.70 * 500) / 10000)


def test_fara_istoric_sau_defalcare_da_none_nu_o_cifra(holdings):
    m = mp.model_frame([(mp.C_US, "NOU.DE", 60), (mp.C_GOLD, "PPFB.DE", 40)])
    rets = _returns(["VWCE.DE", "AAA", "BBB.RO", "PPFB.DE", "CCC-USD"])
    buys = {"NOU.DE": 500, "PPFB.DE": 0}
    after, _ = mp.apply_buys(holdings, m, buys)
    m0, m1, notes = mp.buy_metrics(holdings, after, buys, m, {}, rets, None, dd.summary_metrics)
    assert m0["sigma"] is not None and all(m1[k] is None for k in mp.RISK_KEYS)
    assert m1["usd_pct"] is None and m1["top_sector"] is None and len(notes) == 3


def test_defalcarea_primita_are_prioritate_si_nu_se_modifica():
    lt = {"SXR8.DE": {"Valuta": {"USD": 0.9, "EUR": 0.1}}}
    out = mp.model_lookthrough(lt)
    assert out["SXR8.DE"]["Valuta"] == {"USD": 0.9, "EUR": 0.1} and "SXRV.DE" in out and list(lt) == ["SXR8.DE"]


def test_aceleasi_cifre_ca_simulatorul_din_diversificare(multi_cash, model):
    """Aceleași cumpărări prin Simulator (divdeep.simulate) și prin Rebalansare dau aceiași indicatori."""
    rets = _returns(["VWCE.DE", "AAA", "BBB.RO", "PPFB.DE", "CCC-USD"])
    buys = {"VWCE.DE": 900, "PPFB.DE": 300, mp.BONDS_SYMBOL: 200}
    sim, msg = dd.simulate(multi_cash.astype({"Value": float, "ValueRON": float}), buys)
    after, _ = mp.apply_buys(multi_cash, model, buys)
    assert msg is None
    _, m1, notes = mp.buy_metrics(multi_cash, after, {**buys}, model, {}, rets, None, dd.summary_metrics)
    old = dd.summary_metrics(sim, mp.model_lookthrough({}), rets, None)
    for k in ("cash_pct", "ro_pct", "usd_pct", "hhi", "n_eff", "sigma", "sigma_total", "dr", "enb"):
        assert m1[k] == pytest.approx(old[k]), k


# --- editarea și salvarea ---------------------------------------------------------------------------------------------
TODAY = date(2027, 1, 5)


def _write(values, cells):
    """Aplică celulele pe o copie a foii, ca Google Sheets."""
    out = [list(r) for r in values]
    for row, col, v in cells:
        while len(out) < row:
            out.append([])
        out[row - 1] += [""] * (col - len(out[row - 1]))
        out[row - 1][col - 1] = v
    return out


ALL_ROWS = [HEAD] + [r for n in mp.DEFAULT_MODELS for r in _sheet(n)]


@pytest.mark.parametrize("rows", [
    [(mp.C_US, "SXR8.DE", 62.5), (mp.C_GOLD, "PPFB.DE", 37.5)],                                   # mai puține rânduri
    [(mp.C_US, "SXR8.DE", 40), (mp.C_NDX, "SXRV.DE", 10), (mp.C_EU, "EXSA.DE", 10), (mp.C_EM, "IS3N.DE", 10),
     (mp.C_GOLD, "PPFB.DE", 10), (mp.C_BOND, mp.BONDS_SYMBOL, 20)]])                              # mai multe
def test_salvarea_schimba_doar_modelul_ales(rows):
    new = mp.model_frame(rows)
    out = _write(ALL_ROWS, mp.sheet_cells(ALL_ROWS, "Dinamic", new, TODAY))
    models, problems = mp.parse_models(out, cell_number)
    assert problems == [] and mp.same_model(models["Dinamic"], new)
    for name in set(mp.DEFAULT_MODELS) - {"Dinamic"}:
        assert mp.same_model(models[name], mp.default_model(name))
    touched = {r for r, _, _ in mp.sheet_cells(ALL_ROWS, "Dinamic", new, TODAY)}
    others = {i for i, r in enumerate(ALL_ROWS, start=1) if r[0] != "Dinamic"}
    assert not touched & others


def test_salvarea_de_doua_ori_refoloseste_randurile_golite():
    small = mp.model_frame([(mp.C_US, "SXR8.DE", 100)])
    once = _write(ALL_ROWS, mp.sheet_cells(ALL_ROWS, "Dinamic", small, TODAY))
    twice = _write(once, mp.sheet_cells(once, "Dinamic", mp.default_model("Dinamic"), TODAY))
    assert len(twice) == len(ALL_ROWS)
    assert mp.same_model(mp.parse_models(twice, cell_number)[0]["Dinamic"], mp.default_model("Dinamic"))


def test_salvarea_refuza_model_invalid_sau_foaie_fara_antet():
    with pytest.raises(ValueError, match="nu 100%"):
        mp.sheet_cells(ALL_ROWS, "Dinamic", mp.model_frame([(mp.C_US, "SXR8.DE", 90)]), TODAY)
    for values in ([], [["Altceva"]]):
        with pytest.raises(ValueError, match="nu are coloanele"):
            mp.sheet_cells(values, "Dinamic", mp.default_model("Dinamic"), TODAY)


def test_randurile_goale_din_editor_sunt_ignorate_cele_partiale_nu():
    m = mp.editor_model([(mp.C_US, "sxr8.de", 100), (None, None, None), ("", float("nan"), None)])
    assert mp.validate_model(m) == [] and len(m) == 1
    assert mp.validate_model(mp.editor_model([(mp.C_US, "SXR8.DE", 100), (mp.C_GOLD, None, None)]))
