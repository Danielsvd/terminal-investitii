"""Tabloul „Direcția” (analytics/direction.py): valori sintetice, rezultate calculate de mână."""
import numpy as np
import pandas as pd
import pytest

from analytics import direction as dr


def _monthly(values, start="2020-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype="float64")


def test_coduri_fred():
    assert dr.FRED_CODES == ("CFNAIMA3", "INDPRO", "RSAFS", "UNRATE", "ICSA", "PCEPILFE", "T5YIFR", "DGS2", "DFII10",
                             "DGS10", "DGS3MO", "BAMLH0A0HYM2", "NFCI", "DTWEXBGS", "WALCL", "WTREGEN",
                             "RRPONTSYD")
    colored = [i[0] for i in dr.INDICATORS if i[6] is not None]
    assert colored == ["cfnai", "indpro", "retail", "unrate", "claims", "hy", "nfci", "liquidity"]


def test_change_pe_luni_calendaristice():
    s = _monthly([4.0, 4.1, 4.2, 4.3, 4.5, 4.4, 4.8])               # 01–07.2020
    assert dr.change(s, 3) == pytest.approx(4.8 - 4.3)              # iulie − aprilie = 0,5
    assert dr.change(s, 6) == pytest.approx(4.8 - 4.0)              # iulie − ianuarie = 0,8
    assert dr.change(s, 12) is None                                  # fără observație acum un an
    assert dr.change(pd.Series(dtype="float64"), 3) is None


def test_change_zilnic_ia_ziua_dinainte_si_respinge_gol_mare():
    days = pd.to_datetime(["2026-09-03", "2026-12-04"])             # 04.09 lipsește → se ia 03.09
    s = pd.Series([1.0, 1.6], index=days)
    assert dr.change(s, 3) == pytest.approx(0.6)
    gap = pd.Series([1.0, 1.6], index=pd.to_datetime(["2026-07-01", "2026-12-04"]))   # 65 de zile > 40
    assert dr.change(gap, 3) is None


def test_yoy_si_claims_si_slope():
    lvl = _monthly([100.0] * 12 + [103.0, 104.0])                   # 01.2021: 103/100 − 1 = 3%
    yoy = dr.build_series("yoy:INDPRO", {"INDPRO": lvl})
    assert yoy.iloc[0] == pytest.approx(3.0) and yoy.iloc[-1] == pytest.approx(4.0)
    assert yoy.index[-1] == pd.Timestamp("2021-02-01")
    weeks = pd.date_range("2026-10-03", periods=5, freq="7D")
    claims = dr.build_series("claims:ICSA", {"ICSA": pd.Series([200e3, 220e3, 240e3, 260e3, 280e3], index=weeks)})
    assert claims.iloc[-1] == pytest.approx(250.0)                  # media ultimelor 4 săptămâni (28 de zile), în mii
    d = pd.to_datetime(["2026-12-03", "2026-12-04"])
    slope = dr.build_series("slope:DGS10-DGS3MO", {"DGS10": pd.Series([4.4, 4.5], index=d),
                                                   "DGS3MO": pd.Series([3.9, 3.8], index=d)})
    assert slope.iloc[-1] == pytest.approx(0.7)
    assert dr.build_series("slope:DGS10-DGS3MO", {"DGS10": pd.Series([4.4], index=d[:1])}).empty   # lipsă → gol


def test_sigma_si_sageata():
    # v_i = 0,01·i² (27 de luni) → schimbările pe 3 luni d_i = 0,01·(6i − 9), i = 3…26: 0,09; 0,15; …; 1,47 (24 de valori)
    # mediana = (0,75 + 0,81) / 2 = 0,78; distanțele |d − 0,78| = 0,03 + 0,06k, fiecare de două ori (k = 0…11)
    # → MAD = (0,33 + 0,39) / 2 = 0,36 → σ robust = 1,4826 × 0,36 = 0,533736
    s = _monthly([0.01 * i * i for i in range(27)])
    sig, n = dr.sigma_3m(s)
    assert n == 24 and sig == pytest.approx(0.533736)
    assert dr.arrow(0.2, 1.0) == "≈"
    assert dr.arrow(0.3, 1.0) == "↑" and dr.arrow(-0.3, 1.0) == "↓"
    assert dr.arrow(0.01, None) == "↑"                             # fără σ: doar semnul
    assert dr.arrow(None, 1.0) is None
    assert dr.sigma_3m(_monthly([1.0] * 20)) == (None, 17)          # sub 24 de schimbări


@pytest.mark.parametrize("arr, good, expected", [
    ("↑", "up", "favorabil"), ("↓", "up", "nefavorabil"),
    ("↓", "down", "favorabil"), ("↑", "down", "nefavorabil"),
    ("≈", "up", None), ("↑", None, None), (None, "down", None),
])
def test_efect(arr, good, expected):
    assert dr.effect(arr, good) == expected


def test_tabel_si_sinteza():
    idx = pd.date_range("2016-01-01", "2026-10-01", freq="MS")
    rising = pd.Series(np.linspace(-1.0, 1.0, len(idx)) + np.where(np.arange(len(idx)) % 2, 0.3, -0.3), index=idx)
    data = {"CFNAIMA3": rising, "UNRATE": rising + 5.0}            # aceeași mișcare: creștere ↑ bine, șomaj ↑ rău
    t = dr.direction_table(data).set_index("key")
    assert len(t) == len(dr.INDICATORS)
    assert t.loc["cfnai", "Data"] == pd.Timestamp("2026-10-01")
    d3 = float(rising.iloc[-1] - rising.iloc[-4])
    assert t.loc["cfnai", "Δ 3 luni"] == pytest.approx(d3)
    assert t.loc["unrate", "Δ 3 luni"] == pytest.approx(d3)
    # Δ3l = 3 × 2/129 + 0,6 ≈ 0,65; σ al schimbărilor alternante ≈ 0,6 → 0,65 > 0,25σ → „↑”
    assert t.loc["cfnai", "Direcție"] == "↑" and t.loc["unrate", "Direcție"] == "↑"
    assert t.loc["cfnai", "Efect"] == "favorabil" and t.loc["unrate", "Efect"] == "nefavorabil"
    # fără date: rândul rămâne, cu None (N/A), nu 0
    assert pd.isna(t.loc["hy", "Valoare"]) and pd.isna(t.loc["hy", "Direcție"]) and pd.isna(t.loc["hy", "Efect"])
    assert dr.summary(dr.direction_table(data)) == (1, 1, 2)


def test_rand_lichiditate():
    wed = pd.date_range("2026-06-03", "2026-12-02", freq="7D")
    walcl = pd.Series([6.8e6 - 2000.0 * i for i in range(len(wed))], index=wed)
    data = {"WALCL": walcl, "WTREGEN": pd.Series(0.9e6, index=wed), "RRPONTSYD": pd.Series(1.0, index=wed)}
    s = dr.build_series("liquidity:WALCL-WTREGEN-RRPONTSYD", data)
    assert s.iloc[-1] == pytest.approx((6.8e6 - 2000.0 * (len(wed) - 1)) / 1e6 - 0.9 - 0.001)
    assert dr.build_series("liquidity:WALCL-WTREGEN-RRPONTSYD", {"WALCL": walcl}).empty


def test_sigma_robust_nu_se_umfla_de_la_2020():
    # 10 ani de schimbări mici (±0,1 pp) plus un salt de +10 pp (aprilie 2020) și revenirea lui
    idx = pd.date_range("2016-11-01", "2026-10-01", freq="MS")
    vals = np.array([4.0 + (0.1 if i % 2 else 0.0) for i in range(len(idx))])
    jump = (idx >= "2020-04-01") & (idx <= "2020-06-01")
    vals[jump] += 10.0
    s = pd.Series(vals, index=idx)
    sig, n = dr.sigma_3m(s)
    m = s.groupby(s.index.to_period("M")).last()
    d = (m - m.shift(3)).dropna()
    assert d.std(ddof=1) > 1.0                                       # σ clasic: umflat de salt
    assert sig == pytest.approx(1.4826 * float((d - d.median()).abs().median()))
    assert sig < 0.5 and sig < d.std(ddof=1) / 3                      # σ robust: rămâne la scara lunilor normale
    assert dr.arrow(-0.1, sig) == "↓"                                 # −0,1 pp nu mai e „≈”
