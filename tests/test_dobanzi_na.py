"""Tabelul „Dobânzi și risc de țară”: un rând indisponibil apare cu „N/A”, nu cu „None” (captura din 21.12.2026).
Valori sintetice."""
from pathlib import Path

import pandas as pd

from analytics import rates as rates_calc
from data.helpers import na_safe_frame, ro


def _frame(rows):
    pp = lambda v: "N/A" if v is None or pd.isna(v) else f"{ro(v):+.2f}"
    return na_safe_frame(pd.DataFrame([{"Piață": r["Piață"], "Indicator": r["Indicator"], "Valoare (%)": r["value"],
                                        "Perioadă": rates_calc.period_label(r["period"]), "Δ 3 luni (pp)": r["d3m"],
                                        "Δ 1 an (pp)": r["d1y"], "Sursă": r["Sursă"]} for r in rows]),
                         {"Valoare (%)": lambda v: f"{ro(v):.2f}", "Δ 3 luni (pp)": pp, "Δ 1 an (pp)": pp})


def test_rand_indisponibil_na_nu_none():
    rows = [{"Piață": "Zona euro", "Indicator": "Dobânda de depozit BCE", "value": 2.75, "period": "2026-12-23",
             "d3m": 0.25, "d1y": 0.75, "Sursă": "BCE FM DFR"},
            {"Piață": "Germania", "Indicator": "Bund 10 ani", "value": None, "period": None, "d3m": None, "d1y": None,
             "Sursă": "BCE IRS, lunar — indisponibil"}]
    out, fmt = _frame(rows)
    bund = out.iloc[1]
    assert [bund["Valoare (%)"], bund["Perioadă"], bund["Δ 3 luni (pp)"], bund["Δ 1 an (pp)"]] == ["N/A"] * 4
    assert out.iloc[0]["Valoare (%)"] == "2,75" and out.iloc[0]["Perioadă"] == "23.12.2026"
    assert not out.isna().any().any()


def test_fara_lipsuri_coloanele_raman_numerice():
    rows = [{"Piață": "SUA", "Indicator": "Titluri 10 ani", "value": 4.99, "period": "2026-12-17", "d3m": 0.2,
             "d1y": -0.1, "Sursă": "FRED DGS10"}]
    out, fmt = _frame(rows)
    assert out["Valoare (%)"].dtype.kind == "f" and "Valoare (%)" in fmt   # se formatează prin Styler, se sortează corect


def test_app_foloseste_na_safe_frame_la_dobanzi():
    src = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert "df_rates, fmt_rates = na_safe_frame(" in src
