"""Graficul „Ciclul economic” (analytics/cycle.py): valori sintetice, rezultate calculate de mână."""
import numpy as np
import pandas as pd
import pytest

from analytics import cycle


def _monthly(values, start="2020-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype="float64")


def test_recession_spans_benzi_pe_luni_intregi():
    # recesiune în 02–04.2020 și în 08.2020: două benzi, sfârșitul = prima zi a lunii de după
    usrec = _monthly([0, 1, 1, 1, 0, 0, 0, 1, 0])
    assert cycle.recession_spans(usrec) == [
        (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-05-01")),
        (pd.Timestamp("2020-08-01"), pd.Timestamp("2020-09-01")),
    ]


def test_recession_spans_deschisa_la_capat_si_gol_in_serie():
    usrec = _monthly([0, 1, 1])                                   # încă în recesiune în ultima lună
    assert cycle.recession_spans(usrec) == [(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-01"))]
    # NaN în mijloc: valoarea lipsă e scoasă, iar golul de o lună închide banda (nu se presupune 1)
    gap = _monthly([1, np.nan, 1])
    assert cycle.recession_spans(gap) == [(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")),
                                          (pd.Timestamp("2020-03-01"), pd.Timestamp("2020-04-01"))]
    assert cycle.recession_spans(None) == []


def test_monthly_mean_pentru_panta_zilnica():
    days = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-02-02"])
    m = cycle.monthly_mean(pd.Series([-0.2, 0.4, 1.0], index=days))
    assert list(m.index) == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")]
    assert m.iloc[0] == pytest.approx(0.1)                        # (−0,2 + 0,4) ÷ 2
    assert m.iloc[1] == pytest.approx(1.0)


@pytest.mark.parametrize("value, expected", [
    (-0.05, "la trend (banda ±0,10, la graniță)"),
    (0.10, "peste trend"),                                        # la exact +0,10 iese din bandă
    (-0.10, "sub trend"),
    (-0.70, "sub −0,70: zona care a însoțit istoric recesiunile"),
    (None, None),
    (float("nan"), None),
])
def test_cfnai_status(value, expected):
    assert cycle.cfnai_status(value) == expected


@pytest.mark.parametrize("value, expected", [
    (0.50, "declanșată (≥ 0,50 pp)"),
    (0.30, "aproape de prag (0,30–0,50 pp, zonă netestată)"),
    (0.29, "nedeclanșată"),
    (None, None),
])
def test_sahm_status(value, expected):
    assert cycle.sahm_status(value) == expected


def test_slope_status():
    days = pd.bdate_range("2024-01-01", "2026-12-04")
    inverted_then_positive = pd.Series(np.where(days < pd.Timestamp("2025-06-01"), -0.3, 0.5), index=days)
    assert cycle.slope_status(inverted_then_positive) == "pozitivă, după o inversare în ultimele 24 de luni"
    # inversarea s-a terminat cu peste 24 de luni înainte de ultima zi → doar „pozitivă”
    old = pd.Series(np.where(days < pd.Timestamp("2024-11-01"), -0.3, 0.5), index=days)
    assert cycle.slope_status(old) == "pozitivă"
    assert cycle.slope_status(pd.Series([0.4, -0.01], index=days[-2:])) == "inversată (sub 0)"
    assert cycle.slope_status(pd.Series(dtype="float64")) is None


def test_cycle_snapshot():
    cfnai = _monthly([0.2, -0.05], start="2026-09-01")
    sahm = _monthly([0.20, 0.37], start="2026-10-01")
    days = pd.to_datetime(["2026-12-03", "2026-12-04"])
    slope = pd.Series([0.45, 0.52], index=days)
    usrec = _monthly([1, 1, 0, 0], start="2020-02-01")
    snap = cycle.cycle_snapshot(cfnai, sahm, slope, usrec)
    assert snap["cfnai"] == pytest.approx(-0.05) and snap["cfnai_date"] == pd.Timestamp("2026-10-01")
    assert snap["cfnai_status"] == "la trend (banda ±0,10, la graniță)"
    assert snap["sahm"] == pytest.approx(0.37) and snap["sahm_status"].startswith("aproape de prag")
    assert snap["slope"] == pytest.approx(0.52) and snap["slope_date"] == pd.Timestamp("2026-12-04")
    assert snap["usrec_now"] is False and snap["usrec_date"] == pd.Timestamp("2020-05-01")
    assert snap["last_recession"] == (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-01"))


def test_cycle_snapshot_fara_date():
    snap = cycle.cycle_snapshot(None, None, None, None)
    assert all(snap[k] is None for k in ("cfnai", "cfnai_status", "sahm", "slope", "slope_status",
                                         "usrec_now", "last_recession"))
