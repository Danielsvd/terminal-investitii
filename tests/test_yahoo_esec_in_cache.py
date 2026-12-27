"""P1 (27.12.2026): un răspuns Yahoo gol sau incomplet nu rămâne în cache la funcțiile din care se face „4. Piață Globală”.

`yf.download` nu ridică excepție când rețeaua cade: întoarce un tabel gol. Testele rulează funcțiile reale din app.py,
cu `st.cache_data` real; doar `yf.download` e înlocuit. Valori sintetice."""
import ast
import logging
import pathlib

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from analytics import cross_asset as cross_asset_calc
from analytics import macro as macro_calc
from analytics.risk import common_day_correlation
from data import helpers

SRC = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
TREE = ast.parse(SRC)
FUNCS = ("get_macro_data_visuals", "get_sector_performance", "get_credit_risk_data", "get_sector_month_closes",
         "get_cross_asset_correlation")
CONSTS = ("SECTOR_ETFS", "MACRO_VISUAL_TICKERS")
N = 64


class FakeYahoo:
    """`yf` cu un singur `download`: `down` = cade tot (tabel gol, ca yfinance 1.7.0), `missing` = simboluri fără date."""

    def __init__(self):
        self.calls, self.down, self.missing = 0, False, set()

    def download(self, tickers, period=None, group_by="column", **_):
        self.calls += 1
        fields = ("Close", "Volume")
        idx = pd.bdate_range("2026-09-25", periods=N)
        if self.down:
            idx = idx[:0]
        rng = np.random.default_rng(1)
        cols = {}
        for sym in tickers:
            path = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))[:len(idx)]
            for f in fields:
                cols[(f, sym)] = np.full(len(idx), np.nan) if sym in self.missing else path
        out = pd.DataFrame(cols, index=idx)
        return out.swaplevel(axis=1).sort_index(axis=1) if group_by == "ticker" else out


class _NoLimit:
    def wait_if_needed(self):
        pass


@pytest.fixture
def app():
    yahoo = FakeYahoo()
    ns = {"pd": pd, "np": np, "st": st, "yf": yahoo, "logger": logging.getLogger("test"), "timed_source": lambda f: f,
          "_yf_limiter": _NoLimit(), "macro_calc": macro_calc, "common_day_correlation": common_day_correlation,
          "cross_asset_calc": cross_asset_calc,
          **{k: v for k, v in vars(helpers).items() if not k.startswith("__")}}
    for node in TREE.body:
        is_const = isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in CONSTS
        if is_const or (isinstance(node, ast.FunctionDef) and node.name in FUNCS):
            exec(compile(ast.Module([node], []), "app.py", "exec"), ns)
    for name in FUNCS:
        ns[name].clear()
    ns["yahoo"] = yahoo
    return ns


def _frame(value):
    """Tabelul din rezultat: get_macro_data_visuals dă (simboluri, tabel), get_cross_asset_correlation (corelații, randamente)."""
    return next(v for v in value if isinstance(v, pd.DataFrame)) if isinstance(value, tuple) else value


@pytest.mark.parametrize("name", FUNCS)
def test_esecul_total_nu_ramane_in_cache(app, name):
    app["yahoo"].down = True
    with pytest.raises(ValueError):
        app[name]()
    app["yahoo"].down = False
    assert _frame(app[name]()).notna().values.any()
    assert app["yahoo"].calls == 2


@pytest.mark.parametrize("name", FUNCS)
def test_succesul_ramane_in_cache(app, name):
    app[name]()
    app[name]()
    assert app["yahoo"].calls == 1


@pytest.mark.parametrize("name, sym", [("get_credit_risk_data", "HYG"), ("get_credit_risk_data", "IEF"),
                                       ("get_cross_asset_correlation", "USO"), ("get_cross_asset_correlation", "UUP"),
                                       ("get_sector_month_closes", "XLU"), ("get_sector_month_closes", "XLK")])
def test_esecul_partial_nu_ramane_in_cache(app, name, sym):
    app["yahoo"].missing = {sym}
    with pytest.raises(ValueError, match=sym):
        app[name]()
    app["yahoo"].missing = set()
    assert not _frame(app[name]()).empty


def test_un_sector_din_afara_pilonului_nu_blocheaza_restul(app):
    app["yahoo"].missing = {"XLRE"}
    closes = app["get_sector_month_closes"]()
    assert closes.shape[1] == 10 and "XLRE" not in closes.columns


def test_un_simbol_lipsa_din_graficele_macro_nu_blocheaza_restul(app):
    app["yahoo"].missing = {"TVBETETF.RO"}
    _, data = app["get_macro_data_visuals"]()
    assert data["^TNX"]["Close"].notna().all() and data["TVBETETF.RO"]["Close"].isna().all()


def test_valorile_la_succes_sunt_cele_dinainte(app):
    """Formulele nu s-au schimbat: raportul HYG/IEF și corelația, recalculate direct din descărcare."""
    raw = FakeYahoo().download(["HYG", "IEF"])["Close"]
    pd.testing.assert_series_equal(app["get_credit_risk_data"](), (raw["HYG"] / raw["IEF"]).dropna())
    raw = FakeYahoo().download(["SPY", "TLT", "GLD", "USO", "UUP"])["Close"]
    want = raw["SPY"].pct_change().corr(raw["UUP"].pct_change())
    assert app["get_cross_asset_correlation"]()[0].loc["Acțiuni (SPY)", "Dolar (UUP)"] == pytest.approx(want)


def test_pagina_prinde_exceptia_la_fiecare_apel():
    """Niciun apel din pagină nu iese dintr-un `try`: o eroare Yahoo dă N/A, nu o pagină căzută."""
    page = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    guarded = {id(c) for t in ast.walk(page) if isinstance(t, ast.Try) for b in t.body for c in ast.walk(b)}
    calls = [c for c in ast.walk(page) if isinstance(c, ast.Call) and getattr(c.func, "id", None) in FUNCS]
    assert sorted({c.func.id for c in calls}) == sorted(FUNCS)
    assert [f"{c.func.id}:{c.lineno}" for c in calls if id(c) not in guarded] == []
    assert len(calls) == len(FUNCS), "o funcție cerută de două ori pe pagină așteaptă Yahoo de două ori la eșec"
