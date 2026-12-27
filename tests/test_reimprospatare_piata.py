"""P2 (27.12.2026): „Reîmprospătează Piața” golește și sursele Yahoo / CNN din care se fac scorul macro și cardurile."""
import ast
import pathlib

import streamlit as st

SRC = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
TREE = ast.parse(SRC)
# funcția cu cache → argumentele pentru care se golește (None = toată funcția)
WANT = {("_global_quote_closes",): None, ("_briefing_market",): None, ("get_macro_data_visuals",): None,
        ("get_credit_risk_data",): None, ("get_cross_asset_correlation",): None, ("get_sector_performance",): None,
        ("get_sector_month_closes",): None, ("get_vix_last",): None, ("get_vix_curve_closes",): None,
        ("get_breadth_closes",): None, ("get_rotation_ratio",): None, ("get_cnn_fear_greed",): None,
        ("_market_curve_cached", "US"): None, ("_yahoo_rss_news", "^GSPC"): None, ("_yahoo_rss_news", "^IXIC"): None}


def _button_body():
    for n in ast.walk(TREE):
        if (isinstance(n, ast.If) and isinstance(n.test, ast.Call) and n.test.args
                and "Reîmprospătează Piața" in str(getattr(n.test.args[0], "value", ""))):
            return n.body
    raise AssertionError("butonul lipsește")


def test_butonul_goleste_toate_sursele_paginii():
    got = set()
    for stmt in _button_body():
        for c in ast.walk(stmt):
            if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "clear":
                got.add((c.func.value.id, *(a.value for a in c.args)))
    assert got == set(WANT)   # nimic în plus: fără golire globală, FRED / BCE sau curbele EU și RO


def test_functiile_golite_au_cache():
    cached = {n.name for n in TREE.body if isinstance(n, ast.FunctionDef)
              for d in n.decorator_list if "cache_data" in ast.unparse(d)}
    assert {k[0] for k in WANT} <= cached


def test_clear_cu_argument_pastreaza_celelalte_piete():
    """Comportamentul Streamlit pe care se bazează `.clear("US")`: curba EU / RO rămâne în cache."""
    calls = []

    @st.cache_data
    def curve(market):
        calls.append(market)
        return market
    curve("US"), curve("RO")
    curve.clear("US")
    curve("US"), curve("RO")
    assert calls == ["US", "RO", "US"]
