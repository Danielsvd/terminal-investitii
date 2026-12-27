"""ai_engine.generate_macro_ai_summary: panica (aur + dolar + VIX), piața muncii, dobânda Fed; analytics.macro.fed_target_change.
Valori sintetice. ai_engine importă Prophet și transformers: module goale, ca în test_scores.py."""
import sys
import types

import pandas as pd
import pytest

for _name, _attr in (("prophet", "Prophet"), ("transformers", "pipeline")):
    if _name not in sys.modules:
        _mod = types.ModuleType(_name)
        setattr(_mod, _attr, lambda *a, **k: None)
        sys.modules[_name] = _mod

from ai_engine import generate_macro_ai_summary  # noqa: E402
from analytics.macro import fed_target_change  # noqa: E402
from analytics.stress import vix_state  # noqa: E402

DAYS = pd.date_range("2026-10-01", "2026-12-22", freq="D")


def _prices(gold, dxy, oil=0.0, copper=0.0):
    """Prețuri care dau exact randamentele cerute pe ultima lună calendaristică."""
    cut = DAYS[-1] - pd.DateOffset(months=1)
    cols = {(t, "Close"): [100.0 if d <= cut else 100.0 * (1 + r) for d in DAYS]
            for t, r in (("GC=F", gold), ("DX-Y.NYB", dxy), ("CL=F", oil), ("HG=F", copper))}
    return pd.DataFrame(cols, index=DAYS)


def _fred(unrate=4.0, d_unrate=0.0, nfp=100.0, cpi=0.1, retail=0.0, indpro=0.0):
    rows = [("UNRATE", unrate, d_unrate), ("PAYEMS", 159000.0, nfp), ("CPIAUCSL", 337.0, cpi), ("FEDFUNDS", 3.88, 0.0),
            ("RSAFS", 720000.0, retail), ("INDPRO", 103.0, indpro)]
    return pd.DataFrame([{"_simbol": s, "Valoare Curentă": v, "_change_raw": c} for s, v, c in rows])


def bullets(vix=17.4, gold=0.0, dxy=0.0, oil=0.0, copper=0.0, fed=None, corr=None, curve=0.5, **kw):
    return generate_macro_ai_summary(vix, curve, None, None, corr, _prices(gold, dxy, oil, copper), _fred(**kw), fed_target=fed)


def texts(**kw):
    out = bullets(**kw)
    return " | ".join(b["text"] for b in out)


def test_panica_doar_cu_vix_de_la_25():
    calm = texts(vix=17.4, gold=0.032, dxy=0.022)
    assert "CERERE DE REFUGIU: Aurul (+3,2%) și Dolarul (+2,2%)" in calm and "VIX (17,4) nu arată panică" in calm
    assert "PANICĂ" not in calm and "sistemică" not in calm
    assert "PANICĂ: Aurul" in texts(vix=25.0, gold=0.032, dxy=0.022)
    assert "panica nu se poate confirma" in texts(vix=None, gold=0.032, dxy=0.022)
    assert "REFUGIU" not in texts(gold=0.032, dxy=0.010)


@pytest.mark.parametrize("d_unrate,nfp,expected", [
    (0.1, 20.0, "Se răcește. Șomajul a crescut la 4,0% (+0,10 pp)"),
    (-0.1, -6.0, "Semnale mixte. Șomajul a scăzut la 4,0% (-0,10 pp), iar joburile noi sunt la -6K"),   # 22.12.2026
    (0.1, 200.0, "Semnale mixte. Șomajul a crescut"),
    (0.0, 20.0, "Semnale mixte. Șomajul a stagnat"),
    (0.0, 200.0, "Solidă. +200K joburi, șomaj 4,0%"), (-0.1, 100.0, "Echilibrată (+100K joburi, șomaj 4,0%)")])
def test_piata_muncii(d_unrate, nfp, expected):
    assert "PIAȚA MUNCII: " + expected in texts(d_unrate=d_unrate, nfp=nfp)


def _target(before, after, when="2026-12-10"):
    idx = [f"{d:%Y-%m-%d}" for d in pd.date_range("2026-08-01", "2026-12-22", freq="D")]     # index text, ca la FRED
    return pd.Series([before if d < when else after for d in idx], index=idx)


def test_fed_din_intervalul_tinta_zilnic():
    up = fed_target_change(_target(3.75, 4.0), _target(4.0, 4.25))
    assert up == {"low": 4.0, "high": 4.25, "change": 0.25, "months": 3}
    assert "POLITICA FED: Dobândă crescută. Intervalul țintă a crescut cu 0,25 pp în 3 luni, la 4,00–4,25%" in texts(fed=up)
    down = fed_target_change(_target(4.0, 3.75), _target(4.25, 4.0))
    assert "a scăzut cu 0,25 pp în 3 luni, la 3,75–4,00%" in texts(fed=down)
    flat = fed_target_change(_target(4.0, 4.0), _target(4.25, 4.25))
    assert "Dobânda menținută. Intervalul țintă e neschimbat de 3 luni, la 4,00–4,25%" in texts(fed=flat)


def test_fed_lipsa_nu_devine_mentinuta():
    assert fed_target_change(None, _target(4.0, 4.25)) is None
    assert fed_target_change(_target(4, 4).iloc[-5:], _target(4, 4).iloc[-5:]) is None      # istoric sub 3 luni
    t = texts(fed=None)
    assert "POLITICA FED" not in t and "Fără date:" in t and "dobânda Fed" in t.split("Fără date:")[1]


def test_dolarul_puternic_ramane_puternic_langa_cererea_de_refugiu():
    t = texts(gold=0.032, dxy=0.022)
    assert "CERERE DE REFUGIU" in t and "DOLAR: În creștere (+2,2% într-o lună)" in t and "DOLAR: Stabil" not in t
    assert "DOLAR: Stabil (+1,0% într-o lună)" in texts(dxy=0.010) and "DOLAR: În scădere (-2,0% într-o lună)" in texts(dxy=-0.020)


# --- P4, P9, P12 (27.12.2026): textul spune ce s-a măsurat ---
@pytest.mark.parametrize("vix,state,color", [
    (13.0, "calm", "#3FB950"), (14.82, "calm", "#3FB950"), (15.0, "normal", "#8B949E"), (19.9, "normal", "#8B949E"),
    (20.0, "tensiune", "#D29922"), (23.0, "tensiune", "#D29922"), (30.0, "frică", "#F85149")])
def test_vix_are_benzile_cardului(vix, state, color):
    assert vix_state(vix) == state
    b = next(b for b in bullets(vix=vix) if b["text"].startswith("VIX"))
    assert b["text"].startswith(f"VIX: {state} (") and b["color"] == color


def test_vix_lipsa_sau_nenumeric_nu_da_mesaj():
    assert "VIX: " not in texts(vix=None) and "VIX: " not in texts(vix=float("nan"))


def test_dolarul_arata_corelatia_masurata_si_e_gri():
    names = ["Acțiuni (SPY)", "Dolar (UUP)"]
    corr = pd.DataFrame([[1.0, -0.06], [-0.06, 1.0]], index=names, columns=names)
    b = next(b for b in bullets(dxy=0.022, corr=corr) if b["text"].startswith("DOLAR"))
    assert b["text"] == "DOLAR: În creștere (+2,2% într-o lună). Corelația cu S&P 500 pe 3 luni: -0,06."
    assert b["color"] == "#8B949E"
    assert "Corelația" not in texts(dxy=0.022)                         # matrice lipsă: fără valoare inventată
    assert "nan" not in texts(dxy=0.022, corr=corr * float("nan"))


@pytest.mark.parametrize("kw,expected", [
    ({"cpi": 0.3}, "INFLAȚIE (CPI): +0,30% pe lună, peste pragul de 0,2%."),
    ({"cpi": -0.08}, "INFLAȚIE (CPI): -0,08% pe lună, prețuri în scădere ușoară sau stabile."),
    ({"retail": 0.6}, "CONSUM: În creștere. Vânzările de retail +0,60% pe lună."),
    ({"retail": 0.01}, "CONSUM: Stabil. Vânzările de retail +0,01% pe lună."),
    ({"retail": -0.7}, "CONSUM: În scădere. Vânzările de retail -0,70% pe lună."),
    ({"oil": 0.08}, "PETROL: Creștere mare (+8,0% într-o lună). Poate împinge inflația în sus."),
    ({"oil": -0.08}, "PETROL: Scădere mare (-8,0% într-o lună). Poate reduce presiunea pe inflație."),
    ({"oil": 0.08, "cpi": 0.3}, "PETROL ȘI INFLAȚIE: Petrolul a crescut (+8,0% într-o lună), iar CPI e peste prag (+0,30% pe lună)."),
    ({"copper": -0.05, "indpro": -0.6}, "CUPRU ȘI INDUSTRIE: Cuprul a scăzut (-5,0% într-o lună), iar producția industrială la fel (-0,60% pe lună)."),
    ({"curve": -0.3}, "Curba 10 ani − 3 luni e inversată (-0,30 pp)."), ({"curve": 0.59}, "Curba 10 ani − 3 luni e pozitivă (+0,59 pp).")])
def test_texte_masurate(kw, expected):
    assert expected in texts(**kw)


def test_fara_formulari_nemasurate():
    up = {"low": 4.0, "high": 4.25, "change": 0.25, "months": 3}
    down = {**up, "change": -0.25}
    cases = [dict(vix=v, dxy=d, oil=o, copper=c, cpi=i, retail=r, indpro=c * 20, nfp=n, d_unrate=u, fed=f, curve=y)
             for v, d, o, c, i, r, n, u, f, y in ((35, .03, .1, -.06, .3, .9, 200, 0, up, -.5), (12, -.03, -.1, .06, -.1, -.9, 10, .2, down, .5),
                                                (17, 0, 0, 0, .1, 0, 100, 0, up, .1))]
    everything = " ".join(texts(**c) for c in cases)
    for bad in ("explodează", "masiv", "imens", "de fier", "obstacol", "oportunitate", "toxic", "blocată", "Hawkish", "Dovish",
                "Black Swan", "Panică", "violent", "prăbușire", " pct", "atrag capitalul"):
        assert bad not in everything, bad
