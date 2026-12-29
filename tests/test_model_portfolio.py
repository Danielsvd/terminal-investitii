"""Teste pentru analytics/model_portfolio.py. Valori sintetice, calculate manual.

Portofoliul de probă, 10.000 RON: VWCE 2.000, AAA (SUA) 1.000, BBB.RO 1.500, aur 500, titlu 2.500, cripto 500,
numerar 2.000. Modelul „Echilibrat”: global 40, România 15, aur 15, titluri 30."""
import numpy as np
import pandas as pd
import pytest

from analytics import diversification as dv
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
    assert r["outside"] == pytest.approx({"Numerar": 0.20, "Cripto": 0.05, "Neîncadrat": 0.0})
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
    assert pos["R9999"] == mp.OUT_OTHER and pos["PPFB.DE"] == mp.OUT_OTHER     # fără titluri și aur în model
    assert r["outside"][mp.OUT_OTHER] == pytest.approx(0.30)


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
