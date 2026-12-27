"""Harta sectoarelor (P7): eticheta vine din aceeași diferență ciclice − defensive ca pilonul „Rotația sectorială”."""
from pathlib import Path

import numpy as np
import pytest

from analytics import macro as m

# media ciclice = (6 + 2 + 0 + 4) / 4 = 3%; media defensive = (1 + 0) / 2 = 0,5%; diferența = +2,5 pp
BASE = {"Tehnologie": 0.06, "Consum Discreționar": 0.02, "Financiar": 0.0, "Comunicații": 0.04,
        "Utilități": 0.01, "Consum de Bază": 0.0,
        "Energie": 0.03, "Sănătate": -0.01, "Industrial": 0.02, "Materiale": 0.01, "Imobiliare": 0.05}


def flat(cyc, dfn=0.0, **other):
    out = {k: cyc for k in m.SECTOR_CYCLICAL} | {k: dfn for k in m.SECTOR_DEFENSIVE}
    return out | other


def test_media_si_diferenta():
    r = m.sector_map_reading(BASE, m.SECTOR_MAP_BAND_MONTH)
    assert r["state"] == "risk_on" and r["notes"] == []
    assert r["gap"] == pytest.approx(0.025)
    assert r["detail"] == "ciclice +3,00% − defensive +0,50% = +2,50 pp"


@pytest.mark.parametrize("band,step", [(m.SECTOR_MAP_BAND_MONTH, 0.008), (m.SECTOR_MAP_BAND_DAY, 0.002)])
def test_praguri(band, step):
    assert band == pytest.approx(step)
    assert m.sector_map_reading(flat(step * 1.01), band)["state"] == "risk_on"
    assert m.sector_map_reading(flat(step * 0.99), band)["state"] == "echilibru"
    assert m.sector_map_reading(flat(0.0), band)["state"] == "echilibru"
    assert m.sector_map_reading(flat(-step * 0.99), band)["state"] == "echilibru"
    assert m.sector_map_reading(flat(-step * 1.01), band)["state"] == "risk_off"


@pytest.mark.parametrize("gap", [-0.06, -0.0081, -0.0079, 0.0, 0.0079, 0.0081, 0.0454])
def test_pe_o_luna_nu_contrazice_pilonul(gap):
    score = m.pillar_sectors(flat(gap))["score"]
    expected = "risk_on" if score >= m.MACRO_FAVORABLE else "risk_off" if score < m.MACRO_ADVERSE else "echilibru"
    assert m.sector_map_reading(flat(gap), m.SECTOR_MAP_BAND_MONTH)["state"] == expected


def test_cazul_din_23_12_2026():
    # regula veche: „ROTAȚIE MIXTĂ” (Comunicații, Imobiliare, Industrial în primele 3); pilonul: 100
    r = {"Comunicații": .1293, "Imobiliare": .0507, "Industrial": .0410, "Energie": .0348, "Tehnologie": .0288,
         "Consum Discreționar": .0148, "Utilități": .0089, "Sănătate": .0059, "Financiar": .0015,
         "Materiale": -.0037, "Consum de Bază": -.0124}
    out = m.sector_map_reading(r, m.SECTOR_MAP_BAND_MONTH)
    assert out["state"] == "risk_on"
    assert out["gap"] == pytest.approx(0.04535)              # 4,36% − (−0,175%)
    assert m.pillar_sectors(r)["score"] == 100


def test_lipsa_unui_sector_da_na():
    for bad in ({k: v for k, v in BASE.items() if k != "Utilități"}, dict(BASE, Financiar=np.nan)):
        r = m.sector_map_reading(bad, m.SECTOR_MAP_BAND_MONTH)
        assert r["state"] is None and r["gap"] is None
    assert "Utilități" in m.sector_map_reading({k: v for k, v in BASE.items() if k != "Utilități"}, 0.008)["detail"]
    assert m.sector_map_reading({}, 0.008)["notes"] == [] and m.sector_map_reading(None, 0.008)["state"] is None


def test_randuri_separate_nu_schimba_eticheta():
    # Energia conduce, 1 sector pe plus: rând separat; eticheta rămâne din ciclice − defensive
    r = m.sector_map_reading(flat(-0.01, -0.03, Energie=0.02), m.SECTOR_MAP_BAND_MONTH)
    assert r["state"] == "risk_on" and r["notes"] == ["Energia conduce (+2,00%), sectoare pe plus: 1 din 7."]
    # niciun sector pe plus (0% nu e pe plus)
    r = m.sector_map_reading(flat(-0.03, -0.01, Energie=0.0), m.SECTOR_MAP_BAND_MONTH)
    assert r["state"] == "risk_off" and r["notes"] == ["Niciun sector nu e pe plus."]
    # exact +1% nu ajunge; cu 4 sectoare pe plus nu apare
    assert m.sector_map_reading(flat(-0.01, -0.03, Energie=0.01), 0.008)["notes"] == []
    assert m.sector_map_reading(flat(-0.01, -0.03, Energie=0.02, A=.001, B=.001, C=.001), 0.008)["notes"] == []


def test_app_foloseste_regula_comuna():
    src = (Path(__file__).parent.parent / "app.py").read_text(encoding="utf-8")
    assert "macro_calc.sector_map_reading(" in src
    for old in ("SELL-OFF GENERAL", "TRADE DE INFLAȚIE", "agg_count", "def_count", "ROTAȚIE MIXTĂ"):
        assert old not in src
