"""Rularea cap-coadă a tools/macro_salturi.py pe date sintetice (fără rețea)."""
import ast
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from analytics.us_sessions import is_session
from tools import macro_salturi as tool

ROOT = Path(__file__).resolve().parent.parent
# 24.12.2026, 17:36 la București: ședința din 24.12 e în curs, ultima încheiată e 23.12.
NOW = datetime(2026, 12, 24, 17, 36, tzinfo=ZoneInfo("Europe/Bucharest"))


def _fake(calls=None, missing=(), hole=None):
    def download(symbol, start, end, refresh=False, cache_dir=None):
        if calls is not None:
            calls.append((symbol, start, end, str(cache_dir)))
        if symbol in missing:
            return pd.DataFrame()
        idx = pd.DatetimeIndex([d for d in pd.bdate_range(start, end, inclusive="left") if is_session(d.date())])
        rng = np.random.default_rng(sum(map(ord, symbol)))
        walk = np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
        level = {"^VIX": 19 * walk ** 0.3, "^TNX": 4.3 * walk ** 0.1, "^IRX": 4.0 * walk ** 0.1}.get(symbol, 100 * walk)
        out = pd.DataFrame({"adj": level, "raw": level, "volume": 1.0}, index=idx)
        return out.drop(pd.Timestamp(hole)) if hole and symbol == "SPY" else out
    return download


def test_harta_sectoarelor_e_cea_din_aplicatie():
    tree = ast.parse((ROOT / "app.py").read_bytes())
    found = [ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "SECTOR_ETFS" for t in n.targets)]
    assert found == [tool.SECTOR_ETFS]


def test_aplicatia_nu_foloseste_modulul_nou():
    for name in ("app.py", "ai_engine.py"):
        assert b"macro_stability" not in (ROOT / name).read_bytes()


def test_rulare_completa(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(tool, "download", _fake(calls))
    assert tool.main(["--ani", "1", "--out", str(tmp_path)], now=NOW) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["macro_salturi_raport.txt", "macro_salturi_zilnic.csv"]
    df = pd.read_csv(tmp_path / "macro_salturi_zilnic.csv", index_col=0, parse_dates=True)
    assert df.index[-1] == pd.Timestamp("2026-12-23")            # ședința în curs nu intră
    assert df.index[0] == pd.Timestamp("2025-12-23")
    assert df[["credit", "vix", "dolar", "sectoare", "curba"]].notna().all().all()
    # scorul din CSV, refăcut independent din pilonii din CSV
    w = {"credit": 30, "vix": 20, "dolar": 15, "sectoare": 15, "curba": 10}
    assert np.allclose(df["scor_acum"], sum(df[k] * v for k, v in w.items()) / 90)
    # `end` e exclusiv la Yahoo: 24.12 cere date până la 23.12 inclusiv; cache-ul poartă intervalul în nume
    assert {c[2] for c in calls} == {"2026-12-24"}
    assert all(c[3].endswith(f"{c[1]}_2026-12-23") for c in calls)
    text = (tmp_path / "macro_salturi_raport.txt").read_text(encoding="utf-8")
    assert text.strip() in capsys.readouterr().out
    for part in ("acum", "vechi", "toate_3pp", "Sentimentul", "netestat", "23.12.2026", "închideri"):
        assert part in text, part
    # cifra din raport = numărată direct din CSV
    n5 = int((df["scor_acum"].diff().abs() >= 5 - 1e-9).sum())
    line = next(ln for ln in text.splitlines() if ln.startswith("acum "))
    assert line.split()[1] == str(n5)


def test_simbol_lipsa_opreste_rularea(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tool, "download", _fake(missing=("HYG", "XLC")))
    assert tool.main(["--ani", "1", "--out", str(tmp_path)], now=NOW) == 1
    assert "HYG, XLC" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_sedinta_lipsa_la_yahoo_e_raportata(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "download", _fake(hole="2026-06-10"))
    tool.main(["--ani", "1", "--out", str(tmp_path)], now=NOW)
    assert "10.06.2026" in (tmp_path / "macro_salturi_raport.txt").read_text(encoding="utf-8")


def test_intervale_invalide():
    with pytest.raises(SystemExit):
        tool.main(["--intervale", "0", "--out", "x"], now=NOW)


def test_serie_ramasa_in_urma_e_raportata(tmp_path, monkeypatch):
    base = _fake()

    def download(symbol, *args, **kwargs):
        d = base(symbol, *args, **kwargs)
        return d.iloc[:-2] if symbol == "HYG" else d
    monkeypatch.setattr(tool, "download", download)
    tool.main(["--ani", "1", "--out", str(tmp_path)], now=NOW)
    text = (tmp_path / "macro_salturi_raport.txt").read_text(encoding="utf-8")
    assert "ATENȚIE, serii oprite înainte de 23.12.2026: HYG (21.12.2026)" in text
    assert "HYG 2" in next(ln for ln in text.splitlines() if ln.startswith("Ședințe fără închidere, pe simbol"))
