"""Acoperirea pe univers (tools/backtest_sec.coverage): o lună punctată doar prin B nu intră în „cu_scor” la C.

Înainte (01.12.2026), `cu_scor` număra pentru C și lunile punctate prin B, deci în 2026 ieșea peste `acceptati`
(495,8 > 491,5). Rezultatele testului (IC, benzi) nu erau atinse: ele folosesc rândurile cu `in_C`."""
import pandas as pd

from tools import backtest_sec as tb


def test_cu_scor_pe_univers(monkeypatch):
    d1, d2 = pd.Timestamp("2026-01-31"), pd.Timestamp("2026-02-28")
    # X: membru C, respins la C (simbol refolosit), acceptat în B; punctat în ambele luni prin B.
    # Y: membru C și B, acceptat în ambele; punctat în C și B doar în prima lună.
    status = {"X": {"cik": 1, "facts": True, "accepted_c": False, "accepted_b": True,
                    "scored_c": set(), "scored_b": {d1, d2}},
              "Y": {"cik": 2, "facts": True, "accepted_c": True, "accepted_b": True,
                    "scored_c": {d1}, "scored_b": {d1}}}
    monkeypatch.setattr(tb.bs, "members_at", lambda intervals, d: {"X", "Y"})
    cov = tb.coverage(status, [d1, d2], None, {"X", "Y"})
    c = cov[(cov["univers"] == "C") & (cov["an"] == 2026)].iloc[0]
    b = cov[(cov["univers"] == "B") & (cov["an"] == 2026)].iloc[0]
    # C: 2 membri pe lună; acceptat doar Y → 1,0; cu scor: Y în d1 → (1 + 0) / 2 = 0,5 (X nu mai contează)
    assert c["membri"] == 2.0 and c["acceptati"] == 1.0 and c["cu_scor"] == 0.5
    assert c["cu_scor"] <= c["acceptati"]
    assert c["pct_cu_scor"] == 25.0                       # 1 din 4 perechi (simbol, lună)
    # B: ambii acceptați; cu scor: X în d1 și d2, Y în d1 → 3 / 2 = 1,5
    assert b["acceptati"] == 2.0 and b["cu_scor"] == 1.5
