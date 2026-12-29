"""Alerta de stagflație (P5): aceeași regulă și același text în Sinteză și în Barometru. Valori sintetice."""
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
from analytics.macro import SAHM_WATCH, STAGFLATION_CORE_PCE, interpret_fred, stagflation_alert  # noqa: E402


def _table(core_yoy=3.6, sahm=0.33, unrate=4.4, d_unrate=0.1, cpi=0.3, core=0.3, retail=0.1):
    rows = [("PCEPILFE", 130.0, core, core_yoy), ("SAHMREALTIME", sahm, 0.0, None), ("UNRATE", unrate, d_unrate, None),
            ("CPIAUCSL", 330.0, cpi, 3.0), ("RSAFS", 720000.0, retail, None)]
    return pd.DataFrame([{"_simbol": s, "Valoare Curentă": v, "_change_raw": c, "_yoy": y} for s, v, c, y in rows if v is not None])


def _both(**kw):
    """Textul alertei în (Sinteză, Barometru); None unde nu apare."""
    df = _table(**kw)
    sinteza = [b["text"] for b in generate_macro_ai_summary(None, None, None, None, None, pd.DataFrame(), df)]
    find = lambda xs: next((x for x in xs if "STAGFLAȚIE" in x), None)
    return find(sinteza), find(interpret_fred(df))


@pytest.mark.parametrize("core,sahm,on", [
    (3.5, 0.30, True), (3.49, 0.30, False), (3.5, 0.29, False), (5.0, 0.0, False), (2.5, 0.9, False),
    (3.41, -0.03, False),                                                  # noiembrie 2026
    (None, 0.5, False), (4.0, None, False), (float("nan"), 0.5, False)])
def test_pragurile(core, sahm, on):
    assert (stagflation_alert(core, sahm) is not None) is on


def test_textul_arata_valorile_si_pragurile():
    text = stagflation_alert(3.62, 0.33)
    assert all(x in text for x in ("3,62%", "prag 3,5%", "0,33 pp", "prag 0,30 pp", "netestat"))
    assert (STAGFLATION_CORE_PCE, SAHM_WATCH) == (3.5, 0.30)


def test_acelasi_text_in_ambele_locuri():
    sinteza, barometru = _both()
    text = stagflation_alert(3.6, 0.33)
    assert text in sinteza and text in barometru


def test_regulile_vechi_nu_mai_aprind_alerta():
    # CPI +0,3% cu șomaj +0,1 pp (Sinteza veche); șomaj 4,4% cu Core PCE +0,3% pe lună (Barometrul vechi)
    assert _both(core_yoy=3.0, sahm=0.0) == (None, None)


def test_valoare_lipsa_nu_aprinde_si_e_semnalata():
    assert _both(core_yoy=None) == (None, None)
    assert _both(sahm=None) == (None, None)
    assert any("Core PCE pe 12 luni" in b and "Fără date" in b for b in interpret_fred(_table(core_yoy=None)))


def test_goldilocks_nu_apare_langa_stagflatie():
    out = " ".join(interpret_fred(_table(unrate=3.9, core=0.1)))
    assert "STAGFLAȚIE" in out and "GOLDILOCKS" not in out


def test_glosarul_spune_aceleasi_praguri():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "ui" / "glosar.py").read_text(encoding="utf-8")
    ro = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    assert f"Core PCE de cel puțin {ro(STAGFLATION_CORE_PCE, 1)}%" in text and f"regula Sahm de cel puțin {ro(SAHM_WATCH, 2)} pp" in text
    assert "1970 și 2022" not in text
