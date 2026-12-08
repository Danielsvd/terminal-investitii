"""Legături între piețe (analytics/crossasset.py): valori sintetice, calculate de mână."""
import math

import numpy as np
import pandas as pd
import pytest

from analytics import crossasset as xa


def _weekly_fridays(values, start="2025-01-03"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="7D"), dtype="float64")


def _three_windows():
    """40 de vineri; doar indicii 0, 13, 26, 39 contează pentru cele 3 ferestre de 13 săptămâni."""
    x = [np.nan] * 40
    y = [np.nan] * 40
    for i, (a, b) in zip((0, 13, 26, 39), ((1.0, 100.0), (2.0, 110.0), (1.5, 99.0), (3.0, 121.0))):
        x[i], y[i] = a, b
    # valori intermediare oarecare (nu intră în ferestre, dar fac seria continuă)
    for i in range(40):
        if np.isnan(x[i]):
            x[i], y[i] = 9.0, 500.0
    return _weekly_fridays(x), _weekly_fridays(y)


def test_change_pp_si_log():
    assert xa.change("pp", 2.9, 2.4) == pytest.approx(0.5)
    assert xa.change("log", 110.0, 100.0) == pytest.approx(100 * math.log(1.1))      # 9,531 %
    assert np.isnan(xa.change("log", 110.0, 0.0))                                      # preț 0 = eroare, nu randament
    assert np.isnan(xa.change("log", -1.0, 100.0))
    assert xa.change("pct", 110.0, 100.0) == pytest.approx(10.0)                         # randament simplu
    assert xa.change("pct", 3796.0, 4439.0) == pytest.approx(-14.4852, abs=1e-4)
    assert np.isnan(xa.change("pct", 110.0, 0.0))
    with pytest.raises(ValueError):
        xa.change("ret", 1.0, 1.0)


def test_window_changes_ferestre_fara_suprapunere():
    x, y = _three_windows()
    w = xa.window_changes(x, y, "pp", "log")
    assert len(w) == 3
    assert list(w["end"]) == list(x.index[[13, 26, 39]])
    assert list(w["start"]) == list(x.index[[0, 13, 26]])
    assert w["dx"].tolist() == pytest.approx([1.0, -0.5, 1.5])
    assert w["dy"].tolist() == pytest.approx([100 * math.log(1.1), 100 * math.log(99 / 110), 100 * math.log(121 / 99)])


def test_correlations_valoare_de_referinta_si_perioade():
    x, y = _three_windows()
    # Pearson calculat de mână pe dx = [1; −0,5; 1,5] și dy = [9,531; −10,536; 20,067] → 0,99469
    periods = (("toate", "2020-01-01", None), ("până la a doua fereastră", "2020-01-01", str(x.index[26].date())),
               ("după", "2030-01-01", None))
    rows = xa.correlations(x, y, "pp", "log", periods)
    assert rows[0]["n"] == 3 and rows[0]["corr"] == pytest.approx(0.994687, abs=1e-6)
    assert rows[1]["n"] == 2 and rows[1]["corr"] is None                                # sub 3 ferestre
    assert rows[2] == {"Perioada": "după", "corr": None, "n": 0}


def test_window_changes_capat_lipsa_scoate_fereastra():
    x, y = _three_windows()
    y = y.drop(y.index[10:14])               # în jurul indicelui 13 nu există observație în 7 zile → ferestrele 1 și 2 cad
    w = xa.window_changes(x, y, "pp", "log")
    assert list(w["end"]) == [x.index[39]]


def test_window_changes_ultima_data_comuna():
    x, y = _three_windows()
    w = xa.window_changes(x, y.iloc[:-1], "pp", "log")
    assert w["end"].iloc[-1] == y.index[-2]  # numărarea pornește de la ultima dată pe care o au ambele serii


def test_correlation_variatie_zero_da_none():
    x = _weekly_fridays([1.0 + 0.1 * i for i in range(40)])   # schimbări identice → abaterea standard 0
    y = _weekly_fridays([100.0 + i for i in range(40)])
    rows = xa.correlations(x, y, "pp", "log", (("toate", "2020-01-01", None),))
    assert rows[0]["n"] == 3 and rows[0]["corr"] is None


def test_weekly_vineri_fara_umplere():
    days = pd.to_datetime(["2026-11-30", "2026-12-02", "2026-12-04", "2026-12-15"])   # luni, mie, vin; mar. săpt. 3
    w = xa.weekly(pd.Series([1.0, 2.0, 3.0, 4.0], index=days))
    assert list(w.index) == list(pd.to_datetime(["2026-12-04", "2026-12-18"]))         # săptămâna 05–11.12 lipsește
    assert w.tolist() == [3.0, 4.0]
    assert xa.weekly(None).empty


def test_change_weeks():
    x, y = _three_windows()
    assert xa.change_weeks(x, "pp") == pytest.approx(1.5)
    assert xa.change_weeks(y, "log") == pytest.approx(100 * math.log(121 / 99))
    assert xa.change_weeks(y.iloc[:5], "log") is None                                   # istoric prea scurt
    assert xa.change_weeks(None, "pp") is None


def test_change_weeks_pct():
    x, y = _three_windows()
    assert xa.change_weeks(y, "pct") == pytest.approx(100 * (121 / 99 - 1))                # 22,22 %


def test_log_ticks():
    assert xa.log_ticks(620, 5600) == [1000.0, 2000.0, 5000.0]                              # aur 2007–2026
    assert xa.log_ticks(1300, 26000) == [2000.0, 5000.0, 10000.0, 20000.0]                  # Nasdaq 2009–2026
    assert xa.log_ticks(1100, 4000) == [2000.0, 3000.0]                                     # sub 3 etichete: se adaugă 3
    assert xa.log_ticks(0, 100) == [] and xa.log_ticks(None, 5) == [] and xa.log_ticks(10, 5) == []


def test_cross_rate_bce():
    d = pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07"])
    eur_ron = pd.Series([5.0850, 5.0870, 5.0900], index=d)
    eur_usd = pd.Series([1.1000, 1.1050], index=d[[0, 2]])              # 04.12 lipsește la USD
    x = xa.cross_rate(eur_ron, eur_usd)
    assert list(x.index) == list(d[[0, 2]])                                # fără umplere: 04.12 nu apare
    assert x.tolist() == pytest.approx([5.0850 / 1.1000, 5.0900 / 1.1050])  # 4,622727 și 4,606335
    bad = xa.cross_rate(pd.Series([5.0, 0.0], index=d[:2]), pd.Series([1.1, 1.1], index=d[:2]))
    assert bad.tolist() == pytest.approx([5.0 / 1.1])
    assert xa.cross_rate(None, eur_usd).empty


def test_change_offset_luni():
    idx = pd.date_range("2025-12-01", "2026-12-08", freq="D")
    s = pd.Series(np.linspace(4.0, 4.4, len(idx)), index=idx)
    base3 = s.loc["2026-09-08"]
    assert xa.change_offset(s, "pct", pd.DateOffset(months=3)) == pytest.approx(100 * (4.4 / base3 - 1))
    assert xa.change_offset(s, "pct", pd.DateOffset(months=24)) is None   # înainte de începutul seriei


def test_history_position():
    idx = pd.date_range("2025-11-07", periods=60, freq="7D")                    # 60 de vineri
    vals = [-0.5] * 40 + [0.2] * 10 + [-0.1] * 9 + [0.1]                        # maxim 0,2 (primul la indicele 40)
    pos = xa.history_position(pd.Series(vals, index=idx))
    assert pos["last"] == pytest.approx(0.1) and pos["date"] == idx[-1] and pos["n"] == 60
    assert pos["percentile"] == pytest.approx(100 * 50 / 60)                    # ≤ 0,1: 40 × (−0,5) + 9 × (−0,1) + ultima
    assert pos["max"] == pytest.approx(0.2) and pos["max_date"] == idx[40]
    # ultimele 52 de săptămâni: indicii 8…59 (data > ultima − 52 săpt.) → 52 de observații, peste 0: 10 + 1
    assert pos["n_window"] == 52 and pos["above0"] == 11
    empty = xa.history_position(None)
    assert empty["n"] == 0 and empty["percentile"] is None and empty["above0"] is None


def test_ratio_cupru_aur():
    d = pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"])
    copper = pd.Series([5.40, 5.50, 5.60, -1.0], index=d)                # USD/livră; −1 = eroare de date
    gold = pd.Series([3700.0, 3750.0, 3800.0], index=d[[0, 2, 3]])        # USD/uncie; 04.12 lipsește
    r = xa.ratio(copper, gold, xa.COPPER_GOLD_SCALE)
    assert list(r.index) == list(d[[0, 2]])                                # 04.12 fără aur, 08.12 cupru invalid
    assert r.tolist() == pytest.approx([5.40 / 3700 * 1000, 5.60 / 3750 * 1000])   # 1,459459 și 1,493333
    assert xa.ratio(None, gold).empty
