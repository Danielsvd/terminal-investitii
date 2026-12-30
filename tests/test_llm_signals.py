"""analytics/llm_signals.py: relațiile calculate din textul afișat. Valori sintetice, rezultate calculate manual."""
import pytest

from analytics.llm_guard import fact_pack, verify_numbers
from analytics.llm_signals import MARKS_ID, SECTION_ID, derived_signals, with_signals
from analytics.market_snapshot import PageSnapshot
from tools.llm_market_run import example_snapshot


def pillars(credit="60", vix="80", dolar="90", sectoare="70", curba="100", sentiment="50"):
    names = {"piata_de_credit_hyg_ief": credit, "volatilitate_vix": vix, "dolar_vs_actiuni_corelatie_spy_uup": dolar,
             "rotatia_sectoriala_1_luna": sectoare, "curba_randamentelor_10a_3l": curba, "sentimentul_stirilor": sentiment}
    return {f"piloni.{k}_scor": v for k, v in names.items()}


def lei(name, local, fx, total):
    return {f"randament_lei.{name}_randament_local": local, f"randament_lei.{name}_efect_curs_fata_de_leu": fx,
            f"randament_lei.{name}_randament_in_lei": total}


def test_scorul_fara_dolar_si_curba():
    # 60·0,30 + 80·0,20 + 90·0,15 + 70·0,15 + 100·0,10 + 50·0,10 = 73,0; Dolar + Curbă: 40·0,15 + 50·0,10 = 11,0
    # fără ele: (1800 + 1600 + 1050 + 500) / 75 = 66
    s = derived_signals({**pillars(), "macro.scor": "73,0", "macro.eticheta": "FAVORABIL", "piete.s_p_500_trend": "0/3"})
    assert s["Contribuția pilonilor Dolar și Curbă față de neutru (50)"].startswith("+11,0 puncte din +23,0")
    assert s["Scorul macro fără pilonii Dolar și Curbă"] == "circa 66"
    assert "S&P 500 trend 0/3" in s["Scorul macro față de trendul bursei"]


@pytest.mark.parametrize("facts", [
    {**pillars(sentiment=None), "macro.scor": "73,0"},      # pilon lipsă
    {**pillars(), "macro.scor": "80,0"},                    # pilonii nu dau scorul afișat
    pillars(),                                              # fără scor
])
def test_scorul_nu_se_reface_fara_date(facts):
    assert derived_signals(facts) == {}


def test_cat_vine_din_curs():
    # ln(1,10) / (ln(1,10) + ln(1,10)) = 50%; 1,1 · 1,1 = 1,21
    s = derived_signals(lei("s_p_500", "+10,0%", "+10,0%", "+21,0%"))
    assert s["S&P 500: piață și curs"].endswith("cursul explică circa 50% din câștig")
    s = derived_signals({**lei("dax", "−5,0%", "+10,0%", "+4,5%"), **lei("s_p_500", "+10,0%", "−4,0%", "+5,6%"),
                         **lei("nasdaq_composite", "−8,0%", "−1,0%", "−8,9%")})
    assert "a compensat tot" in s["DAX: piață și curs"]
    assert "cursul a scăzut din câștig" in s["S&P 500: piață și curs"]
    assert "%, cursul -1,0%" in s["Nasdaq Composite: piață și curs"] and ";" not in s["Nasdaq Composite: piață și curs"]


def test_creditul_directia_recenta_si_percentila():
    s = derived_signals({"stres.spread_high_yield_delta_o_luna": "-0,20 pp", "stres.spread_high_yield_delta_3_luni": "+0,40 pp",
                         "stres.spread_high_yield_percentila_in_3_ani": "90%",
                         "stres.spread_investment_grade_delta_o_luna": "+0,05 pp",
                         "stres.spread_investment_grade_delta_3_luni": "+0,10 pp"})
    assert "tensiunea a slăbit" in s["Spread high yield: direcția"]
    assert "pe ambele orizonturi" in s["Spread investment grade: direcția"]
    assert "~3 ani" in s["Spread high yield: ce înseamnă percentila"]


def test_spreadul_din_directia_cand_lipseste_din_stres():
    s = derived_signals({"stres.spread_high_yield_delta_o_luna": "+0,10 pp", "directia.spread_high_yield_delta_3_luni": "-0,30 pp"})
    assert "tensiunea crește din nou" in s["Spread high yield: direcția"]


def test_dobanzile():
    s = derived_signals({
        "dobanzi.sua_titluri_de_stat_10_ani_valoare": "5,00", "dobanzi.sua_titluri_de_stat_10_ani_delta_3_luni_pp": "-0,20",
        "directia.dobanda_reala_10_ani_tips_valoare": "2,80%", "directia.dobanda_reala_10_ani_tips_delta_3_luni": "-0,05 pp",
        "dobanzi.sua_dobanda_fed_efectiva_valoare": "4,10", "dobanzi.sua_inflatia_cpi_an_an_valoare": "3,70",
        "dobanzi.sua_dobanda_fed_efectiva_delta_3_luni_pp": "+0,25", "dobanzi.sua_inflatia_cpi_an_an_delta_3_luni_pp": "+0,38",
        "prima_risc.s_p_500_prima_de_risc_pp": "-1,10"})
    assert s["Titluri SUA 10 ani: din ce se compun"] == "dobânda reală 2,80 pp + inflația așteptată circa 2,20 pp"
    assert s["Titluri SUA 10 ani: ce le-a mișcat în 3 luni"].endswith("inflația așteptată circa -0,15 pp")
    assert s["Dobânda Fed minus inflația CPI"].startswith("+0,40 pp")
    assert s["Fed și inflația pe 3 luni"] == "dobânda Fed a crescut (+0,25 pp), inflația CPI a crescut (+0,38 pp)"
    assert "mai puțin decât titlurile" in s["S&P 500 față de titlurile de stat"]


def trends(sp, ndq, stoxx, dax, bet):
    names = ("s_p_500", "nasdaq_composite", "stoxx_europe_600", "dax", "bet_prin_etf_tvbetetf")
    return {f"piete.{n}_trend": t for n, t in zip(names, (sp, ndq, stoxx, dax, bet))}


@pytest.mark.parametrize("t, text", [
    (("0/3", "0/3", "3/3", "3/3", "3/3"), "SUA e mai slabă"), (("3/3", "3/3", "1/3", "0/3", "2/3"), "SUA e mai puternică"),
    (("2/3", "3/3", "2/3", "3/3", "3/3"), "fără o separare clară")])
def test_trendul_pe_regiuni(t, text):
    assert text in derived_signals(trends(*t))["Trendul pe regiuni"]


def test_latimea():
    s = derived_signals({"latime.rsp_spy_diferenta_3_luni": "+4,0 pp", "latime.iwm_spy_diferenta_3_luni": "-1,0 pp"})
    assert "participarea NU e îngustă" in s["Lățimea pieței SUA pe 3 luni"]


def test_semnele_de_stres():
    f = {"azi.vix_stare": "frică", "stres.vix_vix3m_stare": "🟠 tensiune", "directia.spread_high_yield_efect": "≈"}
    assert derived_signals(f)["Semne de stres financiar"].startswith("2 din 3 (VIX, VIX / VIX3M)")
    f.update({"azi.vix_stare": "normal", "stres.vix_vix3m_stare": "🟢 normal"})
    assert derived_signals(f)["Semne de stres financiar"].startswith("0 din 3;")
    assert "Semne de stres financiar" not in derived_signals({"azi.vix_stare": "calm"})     # prea puține măsuri


def test_with_signals_nu_modifica_originalul_si_acopera_numerele():
    snap = example_snapshot()
    before = snap.to_dict()
    out = with_signals(snap)
    assert snap.to_dict() == before and SECTION_ID not in snap.sections and SECTION_ID in out.sections
    assert with_signals(out).to_dict() == out.to_dict()                    # aplicat de două ori: același rezultat
    pack = fact_pack(out.facts())
    assert all(not verify_numbers(v, pack, allowed=out.allowed) for v in out.sections[SECTION_ID]["valori"].values())
    assert list(with_signals(PageSnapshot(date="x")).sections) == [MARKS_ID]


def test_bvb_mai_scumpa_decat_titlurile():
    s = derived_signals({"prima_risc.bvb_prima_de_risc_pp": "-1,55"})
    assert "cu 1,55 pp mai puțin" in s["BVB față de titlurile de stat"] and "mai scumpe decât titlurile" in s["BVB față de titlurile de stat"]
