"""„Indicator Rotație Sectoare” și „Harta Termică a Sectoarelor” măsoară randamente: textele nu afirmă fluxuri de bani."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _section():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    start = src.index('st.subheader("🔄 Indicator Rotație Sectoare (Nasdaq / Dow Jones)")')
    return src[start:src.index("# „Radar de Risc Sistemic”", start)]


@pytest.mark.parametrize("claim", ["Scor real", "Money Flow", "Analiza Fluxului", "Banii ", "apitalul ", "Instituțiile",
                                   "Investitorii fug", "fluxul de capital", "capitalul."])
def test_fara_afirmatii_despre_fluxuri(claim):
    assert claim not in _section()


def test_textele_spun_ce_se_masoara():
    s = _section()
    assert "Raport Nasdaq / Dow:" in s
    assert "nu fluxuri de bani" in s
    assert "Money Flow" not in (ROOT / "ui" / "glosar.py").read_text(encoding="utf-8")
