"""Varianta A (01.12.2026): universul nevăzut (S&P 400 + 600 de azi fără membrii S&P 500 din teste) și fișierul
pre-înregistrat. Fără rețea: tabelele HTML sunt construite de mână."""
import json
from pathlib import Path

import pandas as pd
import pytest

from analytics import backtest_sec as bs

ROOT = Path(__file__).resolve().parents[1]


def test_parse_constituent_tables_wikipedia():
    alta = pd.DataFrame({"Date": ["2020"], "Added": ["X"]})                       # tabela schimbărilor: sărită
    t400 = pd.DataFrame({"Symbol": ["AA", "BRK.B", "CAR[1]", " fl ", "AA", "—"],
                         "Security": ["Alcoa", "Berkshire", "Avis", "Foot Locker", "Alcoa", "nimic"]})
    out = bs.parse_constituent_tables([alta, t400], "S&P 400")
    assert out["simbol"].tolist() == ["AA", "BRK.B", "CAR", "FL"]                  # note și dubluri curățate
    assert out["nume"].tolist()[:2] == ["Alcoa", "Berkshire"] and set(out["indice"]) == {"S&P 400"}
    t600 = pd.DataFrame({"Ticker symbol": ["AAON"], "Company": ["AAON Inc."]})
    assert bs.parse_constituent_tables([t600], "S&P 600")["simbol"].tolist() == ["AAON"]
    with pytest.raises(ValueError):
        bs.parse_constituent_tables([alta], "S&P 600")


def test_unseen_universe_exclude_sp500():
    iv = pd.DataFrame({"simbol": ["AAL", "BF.B", "XRX"], "de_la": pd.to_datetime(["2015-01-01"] * 3),
                       "pana_la": pd.to_datetime(["2020-01-01", None, "2019-06-01"])})
    keep, drop = bs.unseen_universe(["AAL", "BF-B", "AAON", "CAR", "XRX", "car"], iv)
    # AAL și XRX au ieșit din S&P 500, BF.B e membru: toate văzute → excluse; forma Yahoo BF-B = BF.B
    assert drop == ["AAL", "BF-B", "XRX"] and keep == ["AAON", "CAR"]


def test_varianta_a_fixata():
    v = json.loads((ROOT / "tools" / "univers" / "varianta_a.json").read_text(encoding="utf-8"))
    assert list(v["variante"]) == ["v1"] and v["variante"]["v1"]["coloana"] == "fund_score"
    c = v["criterii"]
    assert c["univers_decizie"] == "B" and c["orizont_luni"] == 12 and c["t_newey_west_minim"] == 2.0
    assert v["benzi"]["praguri"] == [40, 70]
    # aceleași criterii ca la verificarea S&P 500
    s = json.loads((ROOT / "tools" / "univers" / "varianta_fixata.json").read_text(encoding="utf-8"))["criterii"]
    for k in ("orizont_luni", "trunchiate", "ic_mediu_minim", "t_newey_west_minim", "ani_sus_bate_jos"):
        assert c[k] == s[k]


def test_backtest_a_fara_univers_refuza(tmp_path, monkeypatch):
    from tools import backtest_sec as tb
    monkeypatch.setattr(tb, "UNIV_A_FILE", tmp_path / "lipsa.csv")
    assert tb.main(["--faza", "verificare_a", "--out-dir", str(tmp_path)]) == 2
    assert not (tmp_path / tb.VERIF_MARK_A).exists()


def test_backtest_a_verificare_o_singura_data(tmp_path, monkeypatch):
    from tools import backtest_sec as tb
    u = tmp_path / "u.csv"
    u.write_text("# extras la 2026-12-01\nsimbol,nume,indice\nAAON,AAON,S&P 600\n", encoding="utf-8")
    monkeypatch.setattr(tb, "UNIV_A_FILE", u)
    (tmp_path / tb.VERIF_MARK_A).write_text(json.dumps({"rulata_la": "x", "commit": "y"}), encoding="utf-8")
    assert tb.main(["--faza", "verificare_a", "--out-dir", str(tmp_path)]) == 2                 # deja rulată
    assert tb.main(["--faza", "verificare_a", "--out-dir", str(tmp_path), "--simboluri", "AAON"]) == 2
    # marcajul verificării S&P 500 nu e atins și nu blochează A (fișiere diferite)
    assert tb.VERIF_MARK != tb.VERIF_MARK_A


def test_varianta_a_cap_coada(tmp_path, monkeypatch):
    """A pe datele sintetice: TST nu e în S&P 500 (intervalul e al altui simbol), e în lista S&P 600 de azi →
    un singur univers (B), decide; marcajul A se scrie, cel S&P 500 nu."""
    import tools.backtest_sec as tb
    from tests.test_backtest_sec import _run_synthetic
    u = tmp_path / "sp400_600_azi.csv"
    u.write_text("# Sursa: test; extras la 2026-12-01\nsimbol,nume,indice\nTST,Test,S&P 600\nOLD,Old,S&P 400\n",
                 encoding="utf-8")
    monkeypatch.setattr(tb, "UNIV_A_FILE", u)
    out = _run_synthetic(tmp_path, monkeypatch, tst_interval="ALT,2010-01-04,", phase="verificare_a")
    obs = pd.read_csv(out / "observatii_verificare_a.csv")
    assert obs["in_B"].all() and not obs["in_C"].any() and set(obs["symbol"]) == {"TST"}
    assert obs["date"].min() == "2020-01-31"
    assert pd.read_csv(out / "excluse_sp500_verificare_a.csv")["simbol"].tolist() == ["OLD"]   # a fost în S&P 500
    crit = pd.read_csv(out / "criterii_verificare_a.csv")
    assert crit["varianta"].tolist() == ["v1"] and crit["univers"].tolist() == ["B"] and crit["decide"].all()
    mark = json.loads((out / tb.VERIF_MARK_A).read_text(encoding="utf-8"))
    assert mark["univers_a"]["simboluri"] == 1 and mark["univers_a"]["excluse_sp500"] == 1
    assert len(mark["univers_a"]["sha256"]) == 64 and "extras la 2026-12-01" in mark["univers_a"]["extras"]
    assert not (out / tb.VERIF_MARK).exists()
    assert tb.main(["--faza", "verificare_a", "--out-dir", str(out), "--procese", "1"]) == 2    # o singură dată
