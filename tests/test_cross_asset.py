"""P6, P8, P10, P11 (27.12.2026): textele paginii „Piață Globală” spun ce s-a măsurat. Valori sintetice."""
import pathlib

import numpy as np
import pandas as pd
import pytest

from analytics.cross_asset import BONDS, DOLLAR, GOLD, STOCKS, messages, period_returns
from analytics.macro import rotation_state

SRC = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
RETS = {STOCKS: -0.03, BONDS: 0.01, GOLD: -0.27, DOLLAR: -0.16}


def corr(spy_tlt=0.0, spy_uup=0.0, gld_uup=0.0):
    names = [STOCKS, BONDS, GOLD, DOLLAR]
    m = pd.DataFrame(np.eye(4), index=names, columns=names)
    for a, b, v in ((STOCKS, BONDS, spy_tlt), (STOCKS, DOLLAR, spy_uup), (GOLD, DOLLAR, gld_uup)):
        m.loc[a, b] = m.loc[b, a] = v
    return m


def test_randamentul_pe_zilele_comune():
    px = pd.DataFrame({GOLD: [np.nan, 100.0, 90.0, 73.0], DOLLAR: [50.0, 100.0, 95.0, 84.0]})
    assert period_returns(px) == pytest.approx({GOLD: -0.27, DOLLAR: -0.16})
    assert period_returns(px.iloc[:1]) == {}


def test_aurul_si_dolarul_care_scad_impreuna_nu_sunt_frica():
    (_, bonds), (kind, text) = messages(corr(gld_uup=0.63), RETS)
    assert kind == "warning"
    assert text == "🥇 **Aur și dolar:** se mișcă împreună (+0,63). Pe 3 luni: aur -27,0%, dolar -16,0%."


@pytest.mark.parametrize("value,kind,part", [
    (0.41, "error", "se mișcă împreună (+0,41): obligațiunile au compensat puțin scăderile acțiunilor"),
    (0.40, "warning", "fără legătură clară (+0,40)"), (-0.31, "warning", "fără legătură clară (-0,31)"),
    (-0.40, "warning", "fără legătură clară"), (-0.41, "success", "se mișcă invers (-0,41): obligațiunile au atenuat")])
def test_actiuni_si_obligatiuni(value, kind, part):
    out = messages(corr(spy_tlt=value), RETS)
    assert len(out) == 1 and out[0][0] == kind and part in out[0][1]


def test_dolarul_si_actiunile_cu_directia_masurata():
    out = messages(corr(spy_uup=-0.55), {**RETS, DOLLAR: 0.02})
    assert out[1] == ("info", "💵 **Dolar și acțiuni:** se mișcă invers (-0,55). Pe 3 luni: dolar +2,0%, S&P 500 -3,0%.")
    assert len(messages(corr(spy_uup=-0.50), RETS)) == 1


def test_lipsa_nu_da_valori_inventate():
    assert messages(pd.DataFrame(), {}) == []
    assert messages(corr() * float("nan"), RETS) == []
    assert messages(corr(gld_uup=0.63), {})[1][1] == "🥇 **Aur și dolar:** se mișcă împreună (+0,63)."


@pytest.mark.parametrize("change,state", [(5.03, "nasdaq"), (1.51, "nasdaq"), (1.5, "echilibru"), (0.2, "echilibru"),
                                          (-1.5, "echilibru"), (-1.51, "dow")])
def test_rotatia_are_aceeasi_banda_in_card_si_in_mesaj(change, state):
    assert rotation_state(change) == state


def test_formularile_nemasurate_au_disparut_din_pagina():
    for bad in ("Majoritatea pilonilor", "semnale contradictorii; mediul", "Date în timp real", "Șoc Inflaționist", "Cash-ul este rege",
                "bursa explodează", "Frică Extremă", "Marile fonduri", "nu anticipează schimbări", "Performanță optimă"):
        assert bad not in SRC, bad
