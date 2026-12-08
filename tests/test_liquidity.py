"""Lichiditatea netă a Fed (analytics/liquidity.py): valori sintetice, calculate de mână."""
import pandas as pd
import pytest

from analytics import liquidity as lq


def test_net_liquidity_unitati_si_aliniere():
    wed = pd.to_datetime(["2026-11-25", "2026-12-02"])
    walcl = pd.Series([6_750_000.0, 6_737_773.0], index=wed)             # milioane USD
    tga = pd.Series([900_000.0, 962_700.0], index=wed)                   # milioane USD
    rrp = pd.Series([1.2, 0.9, 0.686], index=pd.to_datetime(["2026-11-25", "2026-12-01", "2026-12-07"]))  # miliarde
    net = lq.net_liquidity(walcl, tga, rrp)
    # 02.12: RRP din 01.12 (ultima observație până la miercuri), nu din 07.12
    assert net.loc["2026-12-02"] == pytest.approx(6.737773 - 0.9627 - 0.0009)
    assert net.loc["2026-11-25"] == pytest.approx(6.75 - 0.9 - 0.0012)


def test_net_liquidity_fara_tga_nu_presupune_zero():
    wed = pd.to_datetime(["2026-11-25", "2026-12-02"])
    walcl = pd.Series([6.75e6, 6.74e6], index=wed)
    tga = pd.Series([0.9e6], index=pd.to_datetime(["2026-11-11"]))       # 14 zile > 7 → lipsă
    net = lq.net_liquidity(walcl, tga, pd.Series([1.0], index=pd.to_datetime(["2026-11-25"])))
    assert net.empty
    assert lq.net_liquidity(None, tga, None).empty


def test_change_weeks():
    idx = pd.date_range("2026-01-07", periods=48, freq="7D")              # miercuri
    s = pd.Series([5.0 + 0.01 * i for i in range(48)], index=idx)
    assert lq.change_weeks(s, 4) == pytest.approx(0.04)
    assert lq.change_weeks(s, 13) == pytest.approx(0.13)
    assert lq.change_weeks(s, 60) is None


def test_window_changes_si_corelatia():
    idx = pd.date_range("2015-01-07", "2026-12-02", freq="7D")
    liq = pd.Series(range(len(idx)), index=idx, dtype="float64") * 0.01
    spx = pd.Series(1000.0 * (1.001 ** pd.Series(range(len(idx)))).to_numpy(), index=idx)
    w = lq.window_changes(liq, spx)
    assert (w["d_liq"].round(6) == 0.13).all()                           # 13 săptămâni × 0,01
    assert w["end"].iloc[-1] == pd.Timestamp("2026-12-02")
    assert (w["end"].diff().dropna() == pd.Timedelta(weeks=13)).all()   # fără suprapunere
    assert w["r_spx"].iloc[-1] == pytest.approx((1.001 ** 13 - 1) * 100)
    # S&P care urmează exact schimbarea lichidității → corelație 1
    rnd = pd.Series([1, -2, 3, -1, 2, 0, -3] * 200, dtype="float64")[: len(idx)].to_numpy()
    liq2 = pd.Series(rnd.cumsum(), index=idx)
    spx2 = pd.Series(1000.0 + 10.0 * rnd.cumsum(), index=idx)
    rows = {r["Perioada"]: r for r in lq.correlations(liq2, spx2)}
    full = rows["Tot eșantionul"]
    assert full["n"] == len(lq.window_changes(liq2, spx2)) and full["n"] >= 40
    assert rows["2015–2019"]["n"] + rows["2020–azi"]["n"] == full["n"]
    assert full["corr"] is not None and full["corr"] > 0.9


def test_correlations_fara_date():
    rows = lq.correlations(pd.Series(dtype="float64"), pd.Series(dtype="float64"))
    assert all(r["corr"] is None and r["n"] == 0 for r in rows)
