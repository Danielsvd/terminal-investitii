"""Numărătoarea alertei de stagflație (P5): valori calculate manual, fără rețea."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics import stagflation as sf
from tools import stagflatie as tool

ROOT = Path(__file__).resolve().parent.parent


def ser(values, start="2000-01"):
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="M").to_timestamp(), dtype="float64")


def frame(**cols):
    base = {k: [0.0] for k in ("cpi_luna", "core_pce_luna", "core_pce_12l", "somaj", "somaj_luna", "somaj_urcare")}
    return pd.DataFrame(base | {k: [v] for k, v in cols.items()})


def on(m):
    s = sf.signals(m)
    return {c for c in s.columns if s[c].iloc[0] == 1}


def test_regulile_de_azi_si_contradictia_din_p5():
    # exemplul din verificare: CPI +0,21%, șomaj +0,1 pp, 4,1% → alertă doar în Sinteză
    assert on(frame(cpi_luna=0.21, somaj_luna=4.1 - 4.0, somaj=4.1)) == {"sinteza"}
    assert on(frame(core_pce_luna=0.26, somaj=4.3)) == {"barometru"}
    assert on(frame(core_pce_luna=0.26, somaj=4.2)) == set() and on(frame(cpi_luna=0.2, somaj_luna=0.1)) == set()


def test_candidatele():
    assert on(frame(core_pce_12l=3.5, somaj_urcare=0.3)) == {"core3_somaj0.2", "core3_somaj0.3", "core3.5_somaj0.2", "core3.5_somaj0.3"}
    assert len(on(frame(core_pce_12l=9.0, somaj_urcare=2.0))) == 9
    s = sf.signals(frame(core_pce_12l=np.nan, somaj_urcare=2.0))
    assert np.isnan(s["core3_somaj0.2"].iloc[0])                       # lipsă ≠ stinsă


def test_masurile():
    idx = [100 * 1.01 ** i for i in range(14)]                          # +1% pe lună; 12 luni: 1,01^12 − 1 = 12,68%
    un = [4.0] * 12 + [4.3, 4.6]
    m = sf.measures({"CPIAUCSL": ser(idx), "PCEPILFE": ser(idx), "UNRATE": ser(un), "USREC": ser([0] * 14)})
    assert m["cpi_luna"].iloc[1] == pytest.approx(1.0) and m["core_pce_12l"].iloc[12] == pytest.approx(12.6825, abs=1e-4)
    assert m["core_pce_12l"].iloc[:12].isna().all()
    # media 3 luni: (4 + 4 + 4,3) / 3 = 4,1 și (4 + 4,3 + 4,6) / 3 = 4,3; minimul anterior 4,0
    assert m["somaj_urcare"].iloc[12] == pytest.approx(0.1) and m["somaj_urcare"].iloc[13] == pytest.approx(0.3)


def test_luna_nepublicata_nu_se_sare():
    s = ser([100, 101, 102, 103])
    m = sf.monthly(s.drop(s.index[2]))
    assert len(m) == 4 and np.isnan(m.iloc[2])
    ch = m.pct_change(fill_method=None)
    assert np.isnan(ch.iloc[2]) and np.isnan(ch.iloc[3])                # nu compară martie cu februarie „peste” gol


def test_episoade_si_rezumat():
    idx = pd.period_range("2000-01", periods=9, freq="M")
    sig = pd.Series([1, 1, 0, 1, np.nan, 1, 1, 1, 0], index=idx, dtype="float64")
    assert [(str(a), str(b), n) for a, b, n in sf.episodes(sig)] == [
        ("2000-01", "2000-02", 2), ("2000-04", "2000-04", 1), ("2000-06", "2000-08", 3)]
    r = sf.summary(sig, pd.Series([1, 0, 0, 0, 0, 0, 0, 1, 1], index=idx))
    assert r == {"luni": 8, "aprinse": 6, "pct": 75.0, "episoade": 3, "de_o_luna": 1, "maxim": 3, "in_recesiune": 2}
    assert sf.episodes(sig.iloc[:2])[0][2] == 2                          # episod încă deschis la final


def test_regula_din_aplicatie_e_una_dintre_cele_masurate():
    from analytics.macro import SAHM_WATCH, STAGFLATION_CORE_PCE
    assert STAGFLATION_CORE_PCE in sf.INFLATION_LEVELS and SAHM_WATCH in sf.UNEMPLOYMENT_RISES
    app = (ROOT / "ai_engine.py").read_bytes() + (ROOT / "analytics" / "macro.py").read_bytes()
    assert b"cpi_change > 0.2 and unrate_change > 0:" not in app and b"unrate > 4.2 and pce > 0.25" not in app
    for name in ("app.py", "ai_engine.py"):
        assert b"analytics.stagflation" not in (ROOT / name).read_bytes()


def test_rulare_completa(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(1)
    n = 12 * 67 + 11                                                     # 1959-01 … 2026-11
    fake = {"CPIAUCSL": 30 * np.cumprod(1 + rng.normal(.003, .003, n)), "PCEPILFE": 17 * np.cumprod(1 + rng.normal(.0028, .0015, n)),
            "UNRATE": np.round(5.5 + np.cumsum(rng.normal(0, .1, n)) * .3, 1), "USREC": (np.arange(n) % 90 < 10) * 1.0}
    monkeypatch.setenv("FRED_API_KEY", "x" * 32)

    def fetch(code, start, end, key):
        s = ser(fake[code], "1959-01")
        return s.drop(pd.Timestamp("2025-10-01")) if code in ("CPIAUCSL", "UNRATE") else s
    monkeypatch.setattr(tool.fred_api, "fetch_series", fetch)
    assert tool.main(["--out", str(tmp_path)]) == 0
    text = (tmp_path / tool.REPORT_NAME).read_text(encoding="utf-8")
    assert "x" * 32 not in text + capsys.readouterr().out and "2025-10" in text.split("Luni fără date")[1]
    df = pd.read_csv(tmp_path / tool.CSV_NAME, index_col=0)
    k = int((df.loc["1960-01":, "sinteza"] == 1).sum())
    line = next(ln for ln in text.split("== TOT")[1].splitlines() if ln.startswith("sinteza"))
    assert int(line.split()[2]) == k


def test_fred_picat_opreste_fara_fisiere(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRED_API_KEY", "")
    monkeypatch.setattr(tool.fred_api, "key_from_env_or_secrets", lambda p: None)
    assert tool.main(["--out", str(tmp_path / "x")]) == 1
    assert "FRED_API_KEY lipsă" in capsys.readouterr().out and not (tmp_path / "x").exists()
