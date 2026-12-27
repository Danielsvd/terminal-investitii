"""P12, P13 (27.12.2026): Barometrul FRED: unitatea variației și culoarea după sensul economic. Valori sintetice."""
import pathlib

import pytest

from analytics.macro import FRED_ADP, FRED_SAHM, fred_change_text, fred_change_tone

SRC = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("code,change,text", [
    ("UNRATE", -0.1, "-0,10 pp"), ("FEDFUNDS", 0.25, "+0,25 pp"), (FRED_SAHM, 0.03, "+0,03 pp"),
    ("UMCSENT", -1.2, "-1,20 pct."),                       # indice în puncte, nu procente
    ("PAYEMS", -6.0, "-6K"), (FRED_ADP, 41.6, "+42K"), ("JTSJOL", 100.0, "+100K"),
    ("CPIAUCSL", -0.08, "-0,08%"), ("RSAFS", 0.01, "+0,01%"), ("HOUST", 2.5, "+2,50%")])
def test_unitatea(code, change, text):
    assert fred_change_text(code, change) == text


@pytest.mark.parametrize("code", ["PAYEMS", FRED_ADP, "JTSJOL", "RSAFS", "INDPRO", "HOUST", "UMCSENT"])
def test_activitatea_crestere_buna(code):
    assert [fred_change_tone(code, c) for c in (5.0, -5.0, 0.0)] == ["bun", "slab", "neutru"]


@pytest.mark.parametrize("code", ["UNRATE", FRED_SAHM])
def test_somajul_crestere_slaba(code):
    assert [fred_change_tone(code, c) for c in (0.1, -0.1, 0.0)] == ["slab", "bun", "neutru"]


@pytest.mark.parametrize("code,limit", [("CPIAUCSL", 0.2), ("CPILFESL", 0.3), ("PCEPILFE", 0.2)])
def test_preturile_rosii_doar_peste_prag(code, limit):
    assert [fred_change_tone(code, c) for c in (limit + 0.01, limit, 0.05, -0.08)] == ["slab", "neutru", "neutru", "neutru"]


def test_fed_lipsa_si_necunoscut_sunt_neutre():
    assert {fred_change_tone("FEDFUNDS", c) for c in (0.25, -0.25)} == {"neutru"}
    assert fred_change_tone("UNRATE", None) == fred_change_tone("UNRATE", float("nan")) == fred_change_tone("XYZ", 1.0) == "neutru"


def test_variatia_afisata_ca_zero_nu_e_colorata():
    assert fred_change_text("UNRATE", 0.004) == "+0,00 pp" and fred_change_tone("UNRATE", 0.004) == "neutru"
    assert fred_change_tone("PAYEMS", 0.4) == "neutru"


def test_fiecare_indicator_din_barometru_are_o_regula():
    from analytics import macro as m
    block = SRC[SRC.index("def get_fred_macro_data"):SRC.index("# Descarcă fiecare indicator separat")]
    codes = {"CPIAUCSL", "CPILFESL", "PCEPILFE", "UNRATE", "PAYEMS", FRED_ADP, "JTSJOL", "FEDFUNDS", "RSAFS", "INDPRO", "HOUST",
             "UMCSENT", FRED_SAHM}
    assert m.FRED_RISE_GOOD | m.FRED_RISE_BAD | set(m.FRED_PRICE_LIMITS) | {"FEDFUNDS"} == codes
    assert all(c in block for c in codes - {FRED_ADP, FRED_SAHM})


def test_pagina_foloseste_regula():
    assert "color_macro_trend" not in SRC and "macro_calc.fred_change_tone" in SRC and "macro_calc.fred_change_text" in SRC
