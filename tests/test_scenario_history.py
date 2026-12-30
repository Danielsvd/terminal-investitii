"""analytics/scenario_history.py și tools/scenarii_istoric.py. Valori sintetice, fără rețea."""
import numpy as np
import pandas as pd
import pytest

import tools.scenarii_istoric as tool
from analytics import scenario_history as sh

DAYS = pd.bdate_range("1989-01-02", "2026-12-29")


def test_semnele():
    up = pd.Series(np.linspace(100, 200, 400), index=DAYS[:400])
    flat = pd.Series(2.0, index=up.index)
    s = sh.signs(up, pd.Series(15.0, index=up.index), flat)
    assert s["semne"].iloc[:199].isna().all() and s["semne"].iloc[-1] == 0          # SMA 200 cere 200 de zile
    down = up.iloc[::-1].set_axis(up.index)
    rising = pd.Series(np.linspace(1, 3, 400), index=up.index)
    s = sh.signs(down, pd.Series(20.0, index=up.index), rising)
    assert list(s.iloc[-1][["trend_slab", "vix", "credit", "semne"]]) == [1, 1, 1, 3]     # VIX 20 e deja tensiune
    s = sh.signs(up, pd.Series(dtype=float, index=pd.DatetimeIndex([])), flat)
    assert s["semne"].isna().all()                                                  # lipsa nu devine 0
    assert [sh.group_of(x) for x in (0, 1, 2, 3, np.nan)] == ["0 semne", "1 semn", "2–3 semne", "2–3 semne", None]


def test_randamentul_nu_se_uita_dupa_ultima_zi():
    c = pd.Series([100.0, 120.0], index=pd.to_datetime(["2020-01-02", "2020-07-02"]))
    r = sh.forward_returns(c)
    assert r.iloc[0] == pytest.approx(0.20) and np.isnan(r.iloc[1])
    late = pd.Series([100.0, 120.0], index=pd.to_datetime(["2020-01-02", "2020-08-02"]))
    assert sh.forward_returns(late).isna().all()                                    # nicio închidere la 6 luni


def test_rezultatele_la_praguri():
    o = sh.outcome_index([-0.051, -0.05, 0.10, 0.101, np.nan])
    assert list(o[:4]) == [0, 1, 1, 2] and np.isnan(o[4])
    assert list(sh.shares([0, 1, 1, 2])) == [0.25, 0.5, 0.25] and np.isnan(sh.shares([])).all()


def test_ferestrele_independente():
    assert sh.independent_windows(pd.bdate_range("2020-01-01", "2021-12-31")) == 4
    assert sh.independent_windows(pd.to_datetime(["2020-01-01", "2020-03-01", "2020-07-01"])) == 2


def frame(informative):
    """Grupele se schimbă la 6 luni; `informative`: rezultatul urmează grupa, altfel e la întâmplare."""
    rng = np.random.default_rng(3)
    block = np.arange(len(DAYS)) // 130
    g = rng.integers(0, 3, block.max() + 1)
    o = 2 - g if informative else rng.integers(0, 3, block.max() + 1)
    return pd.DataFrame({"grupa": [sh.GROUPS[i] for i in g[block]], "rezultat": o[block].astype(float), "randament": 0.0}, index=DAYS)


def test_verificarea_deosebeste_semnalul_de_zgomot():
    good, noise = (sh.skill(sh.walk_forward(frame(x)), n=300) for x in (True, False))
    assert good["castig"] > 0.9 and good["jos"] > 0 and "se pot afișa" in sh.conclusion(good)
    assert noise["jos"] < 0 and "se pot afișa" not in sh.conclusion(noise)
    assert sh.skill(sh.walk_forward(frame(True)).head(59)) is None and "Prea puține" in sh.conclusion(None)


def test_verificarea_foloseste_doar_trecutul():
    t = frame(True)
    a = sh.walk_forward(t)
    changed = t.copy()
    changed.loc["2015-01-01":, "rezultat"] = 1.0
    b = sh.walk_forward(changed)
    early = a["data"] < "2015-01-01"
    pd.testing.assert_frame_equal(a[early], b[b["data"] < "2015-01-01"])


def test_intervalul_contine_frecventa_si_e_repetabil():
    t = frame(False)
    lo, hi = sh.bootstrap_interval(t, "1 semn", n=300)
    p = sh.shares(t.loc[t["grupa"] == "1 semn", "rezultat"])
    assert ((lo <= p) & (p <= hi)).all()
    assert np.array_equal(lo, sh.bootstrap_interval(t, "1 semn", n=300)[0])


def test_sansele_de_azi():
    for windows, rows in sh.FREQUENCIES.values():
        assert windows >= sh.MIN_WINDOWS and abs(sum(p for p, _, _ in rows) - 100) <= 1
        assert all(lo <= p <= hi for p, lo, hi in rows)
    n = 700
    down = pd.Series(np.linspace(200, 100, n), index=DAYS[-n:])
    state = sh.current_state(down, pd.Series(17.0, index=down.index), pd.Series(np.linspace(1, 3, n), index=down.index))
    assert state["grupa"] == "2–3 semne" and state["aprinse"] == ["trend slab", "spread de credit în lărgire pe 3 luni"]
    f = sh.chance_facts(state)
    assert f["nefavorabil"] == "S&P 500 sub −5% după 6 luni: 28% din cazuri (interval 17–38%), față de 15% în mod obișnuit"
    assert "29.12.2026" in f["Starea de azi"] and "49 perioade" in f["Eșantion"]
    assert sh.current_state(None, down, down) is None and sh.chance_facts(None) == {}


def test_unealta(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(5)
    spx = 300 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, len(DAYS))))
    vix = 18 + 6 * np.sin(np.arange(len(DAYS)) / 200)
    cols = pd.MultiIndex.from_product([["Close"], ["^GSPC", "^VIX"]])
    monkeypatch.setattr(tool.yf, "download", lambda *a, **k: pd.DataFrame(np.column_stack([spx, vix]), index=DAYS, columns=cols))
    monkeypatch.setattr(tool.fred_api, "key_from_env_or_secrets", lambda p: "cheie-secreta")
    monkeypatch.setattr(tool.fred_api, "fetch_series",
                        lambda *a, **k: pd.Series(2 + np.sin(np.arange(len(DAYS)) / 150), index=DAYS))
    assert tool.main(["--out", str(tmp_path)]) == 0
    text = (tmp_path / "scenarii_raport.txt").read_text(encoding="utf-8")
    assert "Ultima zi, 29.12.2026" in text and "VERIFICAREA PE DATE NEVĂZUTE" in text and "cheie-secreta" not in text
    print(text)
    monkeypatch.setattr(tool.yf, "download", lambda *a, **k: pd.DataFrame())
    assert tool.main(["--out", str(tmp_path)]) == 1 and "OPRIT: Yahoo" in capsys.readouterr().out
