"""Variația zilei la mărfuri pe același contract. Prețurile sunt cele de la Yahoo din 24.12.2026, ora 17:03."""
import pandas as pd
import pytest

from analytics.briefing import quote_table
from analytics.futures import same_contract_closes, valid_contract
from analytics.macro import last_change

IDX = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
DATA = {
    "BZ=F": [90.61, 93.90, 90.65, 87.83], "BZH27.NYM": [88.59, 91.34, 88.45, 87.83],
    "NG=F": [3.499, 3.579, 3.543, 3.061], "NGG27.NYM": [3.145, 3.181, 3.181, 3.061],
    "CL=F": [81.94, 84.34, 81.29, 80.62], "CLG27.NYM": [81.67, 84.34, 81.29, 80.62],
    "SI=F": [41.925, 40.977, 41.461, 42.685], "SIH27.CMX": [42.306, 41.345, 41.807, 42.685],
    "HG=F": [5.416, 5.389, 5.411, 5.530], "HGH27.CMX": [5.483, 5.454, 5.471, 5.530],
    "^GSPC": [7349.16, 7318.07, 7378.44, None],
}
CONTRACTS = {"BZ=F": "BZH27.NYM", "NG=F": "NGG27.NYM", "CL=F": "CLG27.NYM", "SI=F": "SIH27.CMX", "HG=F": "HGH27.CMX"}


def frame():
    return pd.DataFrame(DATA, index=IDX)


def pct(closes, sym):
    return quote_table(closes, {"x": sym}).iloc[0]["Variație %"]


@pytest.mark.parametrize("sym,wrong,right", [
    ("BZ=F", -3.11, -0.70), ("NG=F", -13.60, -3.77), ("CL=F", -0.82, -0.82), ("SI=F", 2.95, 2.10), ("HG=F", 2.20, 1.08),
])
def test_variatia_pe_acelasi_contract(sym, wrong, right):
    assert pct(frame(), sym) == pytest.approx(wrong, abs=0.006)
    fixed = same_contract_closes(frame(), CONTRACTS)
    assert pct(fixed, sym) == pytest.approx(right, abs=0.006)
    assert quote_table(fixed, {"x": sym}).iloc[0]["Preț"] == DATA[sym][-1]


def test_restul_coloanelor_neschimbat():
    fixed = same_contract_closes(frame(), CONTRACTS)
    assert not set(CONTRACTS.values()) & set(fixed.columns)
    pd.testing.assert_series_equal(fixed["^GSPC"], frame()["^GSPC"])


@pytest.mark.parametrize("contract", [None, "BZX99.NYM"])
def test_fara_contract_pretul_ramane_variatia_lipseste(contract):
    row = quote_table(same_contract_closes(frame(), {"BZ=F": contract}), {"x": "BZ=F"}).iloc[0]
    assert row["Preț"] == 87.83 and pd.isna(row["Variație %"]) and pd.isna(row["Variație"])
    assert last_change(same_contract_closes(frame(), {"BZ=F": contract})["BZ=F"]) is None


def test_contract_ramas_in_urma():
    f = frame()
    f.loc[IDX[-1], "BZH27.NYM"] = None
    row = quote_table(same_contract_closes(f, CONTRACTS), {"x": "BZ=F"}).iloc[0]
    assert row["Preț"] == 87.83 and pd.isna(row["Variație %"]) and row["Data"] == IDX[-1]


def test_simbol_lipsa_din_raspuns():
    f = frame().drop(columns=["BZ=F"])
    assert "BZ=F" not in same_contract_closes(f, CONTRACTS).columns


@pytest.mark.parametrize("sym,raw,expected", [
    ("BZ=F", "BZH27.NYM", "BZH27.NYM"), ("GC=F", " gcg27.cmx ", "GCG27.CMX"), ("BZ=F", "NGG27.NYM", None),
    ("BZ=F", "BZ=F", None), ("BZ=F", None, None), ("BZ=F", "", None),
])
def test_contract_valid(sym, raw, expected):
    assert valid_contract(sym, raw) == expected
