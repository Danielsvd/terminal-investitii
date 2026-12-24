"""Stabilitatea scorului macro: pilonii treptați, istoricul fără date din viitor și numărarea salturilor.
Valorile de referință sunt calculate de mână (în comentarii)."""
import numpy as np
import pandas as pd
import pytest

from analytics import macro as m
from analytics import macro_stability as ms

SECTORS = {"XLK": "Tehnologie", "XLF": "Financiar", "XLE": "Energie", "XLV": "Sănătate",
           "XLY": "Consum Discreționar", "XLP": "Consum de Bază", "XLI": "Industrial", "XLU": "Utilități",
           "XLB": "Materiale", "XLRE": "Imobiliare", "XLC": "Comunicații"}


# --- Pilonii treptați -------------------------------------------------------------------------------------------

def _ratio(last):
    return pd.Series([1.0] * 59 + [last])


def test_credit_treptat_liniar_cu_capetele_de_azi():
    # x = 1,0051: SMA50 = (49 + 1,0051)/50 = 1,000102 → abatere 0,4998% → 50 + 50·0,4998 = 74,99
    p = ms.pillar_credit_graded(_ratio(1.0051))
    dev = 1.0051 / ((49 + 1.0051) / 50) - 1
    assert p["value"] == pytest.approx(dev)
    assert p["score"] == pytest.approx(74.99, abs=0.01)
    assert ms.pillar_credit_graded(_ratio(1.0))["score"] == pytest.approx(50)
    assert ms.pillar_credit_graded(_ratio(1.03))["score"] == 100
    assert ms.pillar_credit_graded(_ratio(0.97))["score"] == 0
    assert ms.pillar_credit_graded(pd.Series([1.0] * 49))["score"] is None
    assert ms.pillar_credit_graded(None)["score"] is None


def test_curba_treptata():
    assert ms.pillar_curve_graded(-0.3)["score"] == 0
    assert ms.pillar_curve_graded(0.0)["score"] == 0
    assert ms.pillar_curve_graded(0.2)["score"] == pytest.approx(40)
    assert ms.pillar_curve_graded(0.5)["score"] == 100
    assert ms.pillar_curve_graded(1.4)["score"] == 100
    assert ms.pillar_curve_graded(None)["score"] is None
    assert ms.pillar_curve_graded(np.nan)["score"] is None


RETS = {"Tehnologie": 0.04, "Consum Discreționar": 0.02, "Financiar": 0.00, "Comunicații": 0.02,   # medie 2%
        "Utilități": 0.00, "Consum de Bază": 0.02,                                                # medie 1%
        "Energie": 0.30}                                                                          # nu contează


def test_diferenta_ciclice_minus_defensive():
    assert ms.sector_gap(RETS) == pytest.approx(0.01)
    assert ms.sector_gap({k: v for k, v in RETS.items() if k != "Utilități"}) is None
    assert ms.sector_gap(dict(RETS, Financiar=np.nan)) is None
    assert ms.sector_gap({}) is None and ms.sector_gap(None) is None


def test_sectoare_treptat():
    # diferență +1 pp: la interval ±2 pp → 75; la ±4 pp → 62,5
    assert ms.pillar_sectors_graded(RETS, 0.02)["score"] == pytest.approx(75)
    assert ms.pillar_sectors_graded(RETS, 0.04)["score"] == pytest.approx(62.5)
    assert ms.pillar_sectors_graded(dict(RETS, Tehnologie=0.40), 0.02)["score"] == 100
    assert ms.pillar_sectors_graded(dict(RETS, Tehnologie=-0.40), 0.02)["score"] == 0
    assert ms.pillar_sectors_graded({}, 0.02)["score"] is None


# --- Istoricul zi de zi -----------------------------------------------------------------------------------------

def _market(n=140, seed=7):
    idx = pd.bdate_range("2025-01-02", periods=n)
    rng = np.random.default_rng(seed)
    walk = lambda vol: 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    adj = pd.DataFrame({s: walk(0.01) for s in ["HYG", "IEF", "SPY", "UUP", *SECTORS]}, index=idx)
    raw = pd.DataFrame({"^VIX": rng.uniform(14, 26, n), "^TNX": rng.uniform(4.0, 4.6, n),
                        "^IRX": rng.uniform(3.8, 4.2, n)}, index=idx)
    return adj, raw


def test_istoricul_foloseste_exact_functiile_aplicatiei():
    adj, raw = _market()
    day = adj.index[-1]
    row = ms.pillar_table(adj, raw, adj.index[-1:], SECTORS, (0.02,)).loc[day]
    assert row["credit"] == m.pillar_credit((adj["HYG"] / adj["IEF"]))["score"]
    assert row["vix"] == pytest.approx(m.pillar_vix(raw["^VIX"].iloc[-1])["score"])
    # aplicația cere „3mo”: închiderile de la aceeași zi de acum 3 luni încoace
    w = adj.loc[adj.index >= day - pd.DateOffset(months=3), ["SPY", "UUP"]].pct_change().dropna()
    assert row["dolar"] == pytest.approx(m.pillar_dollar(w["SPY"].corr(w["UUP"]))["score"])
    rets = {name: m.period_return(adj[tk]) for tk, name in SECTORS.items()}
    assert row["sectoare"] == m.pillar_sectors(rets)["score"]
    assert row["sectoare_2pp"] == pytest.approx(ms.pillar_sectors_graded(rets, 0.02)["score"])
    spread = raw["^TNX"].iloc[-1] - m.tbill_discount_to_bey(raw["^IRX"].iloc[-1])
    assert row["v_curba"] == pytest.approx(spread)
    assert row["curba"] == m.pillar_curve(spread)["score"]


def test_viitorul_nu_schimba_trecutul():
    adj, raw = _market()
    days = adj.index[90:120]
    full = ms.pillar_table(adj, raw, days, SECTORS, (0.02,))
    cut = ms.pillar_table(adj.loc[:days[-1]], raw.loc[:days[-1]], days, SECTORS, (0.02,))
    changed = adj.copy()
    changed.iloc[120:] *= 3
    after = ms.pillar_table(changed, raw, days, SECTORS, (0.02,))
    pd.testing.assert_frame_equal(full, cut)
    pd.testing.assert_frame_equal(full, after)


def test_ajustarea_ulterioara_a_preturilor_nu_schimba_pilonii():
    # Un dividend viitor înmulțește tot trecutul cu același factor: pilonii folosesc doar rapoarte.
    adj, raw = _market()
    days = adj.index[-10:]
    scaled = adj * np.linspace(0.8, 0.99, adj.shape[1])
    pd.testing.assert_frame_equal(ms.pillar_table(adj, raw, days, SECTORS, (0.02,)),
                                  ms.pillar_table(scaled, raw, days, SECTORS, (0.02,)))


def test_serie_oprita_devine_lipsa_nu_ultima_valoare_veche():
    adj, raw = _market()
    raw.iloc[-20:, raw.columns.get_loc("^VIX")] = np.nan     # 20 de ședințe fără VIX: aplicația cere doar 10 zile
    row = ms.pillar_table(adj, raw, adj.index[-1:], SECTORS, (0.02,)).iloc[0]
    assert np.isnan(row["vix"])
    raw2 = _market()[1]
    raw2.iloc[-1, raw2.columns.get_loc("^TNX")] = np.nan     # o zi fără obligațiuni: se ia ultima zi comună
    row2 = ms.pillar_table(adj, raw2, adj.index[-1:], SECTORS, (0.02,)).iloc[0]
    assert row2["v_curba"] == pytest.approx(raw2["^TNX"].iloc[-2] - m.tbill_discount_to_bey(raw2["^IRX"].iloc[-2]))


# --- Scorul și salturile ----------------------------------------------------------------------------------------

BASE = {k: k for k in ("credit", "vix", "dolar", "sectoare", "curba")}


def _pillars(rows):
    return pd.DataFrame(rows, columns=list(BASE), index=pd.bdate_range("2026-11-02", periods=len(rows)), dtype="float64")


def test_scorul_e_macro_verdict_si_contributiile_se_insumeaza():
    p = _pillars([[100, 50, 40, 100, 50]])
    s = ms.score_table(p, BASE)
    # (100·30 + 50·20 + 40·15 + 100·15 + 50·10)/90 = 6600/90 = 73,33
    assert s["score"].iloc[0] == pytest.approx(6600 / 90)
    assert s["label"].iloc[0] == "FAVORABIL" and s["weight_used"].iloc[0] == 90
    assert s[[f"c_{k}" for k in BASE]].iloc[0].sum() + 50 == pytest.approx(6600 / 90)


def test_saltul_si_pilonul_vinovat():
    p = _pillars([[100, 50, 40, 100, 50], [100, 47, 40, 50, 50]])
    ch = ms.score_changes(ms.score_table(p, BASE))
    # sectoare: −50·15/90 = −8,33; vix: −3·20/90 = −0,67; total −9,00
    assert ch["delta"].iloc[0] == pytest.approx(-9.0)
    assert ch["culprit"].iloc[0] == "sectoare"


def test_acoperire_diferita_nu_e_numarata_ca_salt():
    p = _pillars([[100, 50, 40, 100, 50], [100, np.nan, 40, 100, 50], [100, 50, 40, 100, 50]])
    s = ms.score_table(p, BASE)
    assert len(ms.score_changes(s)) == 0
    assert ms.stability(s, pd.Series(0.0, index=p.index))["coverage_changes"] == 2


def test_stabilitatea_numara_salturile():
    # scoruri: 73,33 → 65,00 (sectoare −8,33) → 48,33 (credit −16,67) → 65,00 (+16,67) → 65,00
    p = _pillars([[100, 50, 40, 100, 50], [100, 50, 40, 50, 50], [50, 50, 40, 50, 50],
                  [100, 50, 40, 50, 50], [100, 50, 40, 50, 50]])
    s = ms.score_table(p, BASE)
    ret = pd.Series([0.0, 0.004, -0.02, 0.0049, 0.0], index=p.index)
    r = ms.stability(s, ret)
    assert r["n_days"] == 5 and r["n_changes"] == 4
    assert r["jumps"][5.0] == {"n": 3, "calm": 2, "calm_unknown": 0, "culprits": {"credit": 2, "sectoare": 1}}
    assert r["jumps"][7.5]["n"] == 3
    assert r["jumps"][10.0] == {"n": 2, "calm": 1, "calm_unknown": 0, "culprits": {"credit": 2}}
    # etichete: F F M F F → 2 schimbări; F→M se întoarce a doua zi; M→F nu
    assert r["label_changes"] == 2 and r["label_reversed"] == 1
    assert r["label_share"] == {"FAVORABIL": pytest.approx(80.0), "MIXT": pytest.approx(20.0),
                                "DEFAVORABIL": 0.0}


def test_pragul_saltului_nu_pierde_egalitatea_din_virgula_mobila():
    # curba 50 → 5: −45·10/90 = −5,00 exact pe hârtie
    s = ms.score_table(_pillars([[50, 50, 50, 50, 50], [50, 50, 50, 50, 5]]), BASE)
    assert ms.stability(s, pd.Series(0.0, index=s.index))["jumps"][5.0]["n"] == 1


def test_randamentul_pietei_lipsa_nu_e_zi_linistita():
    s = ms.score_table(_pillars([[100, 50, 40, 100, 50], [100, 50, 40, 50, 50]]), BASE)
    j = ms.stability(s, pd.Series(np.nan, index=s.index))["jumps"][5.0]
    assert j["n"] == 1 and j["calm"] == 0 and j["calm_unknown"] == 1


def test_intoarcerea_dupa_mai_mult_de_3_sedinte_nu_se_numara():
    f, x = [100, 50, 40, 50, 50], [50, 50, 40, 50, 50]        # FAVORABIL 65,00 / MIXT 48,33
    r4 = ms.stability(ms.score_table(_pillars([f, x, x, x, x, f]), BASE), pd.Series(dtype=float))
    r3 = ms.stability(ms.score_table(_pillars([f, x, x, x, f, f]), BASE), pd.Series(dtype=float))
    assert (r4["label_changes"], r4["label_reversed"]) == (2, 0)
    assert (r3["label_changes"], r3["label_reversed"]) == (2, 1)


def test_zile_cu_eticheta_diferita():
    a = ms.score_table(_pillars([[100, 50, 40, 50, 50], [50, 50, 40, 50, 50]]), BASE)
    b = ms.score_table(_pillars([[50, 50, 40, 50, 50], [50, 50, 40, 50, 50]]), BASE)
    assert ms.label_differences(a, b) == (1, 2)


def test_variantele_schimba_doar_pilonii_anuntati():
    v = ms.variants((0.02, 0.03))
    assert v["acum"] == BASE
    assert v["credit"] == {**BASE, "credit": "credit_t"}
    assert v["curba"] == {**BASE, "curba": "curba_t"}
    assert v["sectoare_3pp"] == {**BASE, "sectoare": "sectoare_3pp"}
    assert v["toate_2pp"] == {**BASE, "credit": "credit_t", "curba": "curba_t", "sectoare": "sectoare_2pp"}
    assert len(v) == 7
