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

DAYS = pd.date_range("2026-10-01", "2026-12-22", freq="D")


def _prices(gold, dxy):
    """Prețuri care dau exact randamentele cerute pe ultima lună calendaristică."""
    cut = DAYS[-1] - pd.DateOffset(months=1)
    cols = {(t, "Close"): [100.0 if d <= cut else 100.0 * (1 + r) for d in DAYS]
            for t, r in (("GC=F", gold), ("DX-Y.NYB", dxy), ("CL=F", 0.0), ("HG=F", 0.0))}
    return pd.DataFrame(cols, index=DAYS)


def _fred(unrate=4.0, d_unrate=0.0, nfp=100.0):
    rows = [("UNRATE", unrate, d_unrate), ("PAYEMS", 159000.0, nfp), ("CPIAUCSL", 337.0, 0.1), ("FEDFUNDS", 3.88, 0.0)]
    return pd.DataFrame([{"_simbol": s, "Valoare Curentă": v, "_change_raw": c} for s, v, c in rows])


def texts(vix=17.4, gold=0.0, dxy=0.0, fed=None, **kw):
    out = generate_macro_ai_summary(vix, 0.5, None, None, None, _prices(gold, dxy), _fred(**kw), fed_target=fed)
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
    (0.0, 200.0, "Robustă"), (-0.1, 100.0, "Echilibrată")])
def test_piata_muncii(d_unrate, nfp, expected):
    assert "PIAȚA MUNCII: " + expected in texts(d_unrate=d_unrate, nfp=nfp)


def _target(before, after, when="2026-12-10"):
    idx = [f"{d:%Y-%m-%d}" for d in pd.date_range("2026-08-01", "2026-12-22", freq="D")]     # index text, ca la FRED
    return pd.Series([before if d < when else after for d in idx], index=idx)


def test_fed_din_intervalul_tinta_zilnic():
    up = fed_target_change(_target(3.75, 4.0), _target(4.0, 4.25))
    assert up == {"low": 4.0, "high": 4.25, "change": 0.25, "months": 3}
    assert "POLITICA FED: Restrictivă. Intervalul țintă a crescut cu 0,25 pp în 3 luni, la 4,00–4,25%" in texts(fed=up)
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
    assert "CERERE DE REFUGIU" in t and "DOLAR: Puternic (+2,2% într-o lună)" in t and "DOLAR: Consolidare" not in t
    assert "DOLAR: Consolidare (+1,0%)" in texts(dxy=0.010) and "DOLAR: Slab (-2,0%)" in texts(dxy=-0.020)
