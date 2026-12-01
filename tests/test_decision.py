"""Teste pentru analytics/decision.py (sinteza „Decizie Master AI” în trei pași). Valori sintetice."""
import math

import pytest

from analytics.decision import characterize, context_flags, count_alerts, moment_band


@pytest.mark.parametrize("score, band", [(80, "high"), (79.9, "mid"), (40, "mid"), (39.9, "low"),
                                         (None, None), (float("nan"), None), (True, None)])
def test_moment_band(score, band):
    assert moment_band(score) == band


def test_characterize_bvb_neutru_moment_favorabil():
    txt = characterize(is_bvb=True, fund_label="NEUTRU", fund_score=54, moment_score=100,
                       history_text="Istoric, combinația aceasta: +4,6% față de media BVB la 6 luni.")
    assert txt.startswith("Fundamental, compania e la mijloc față de celelalte companii BVB din fișierele tale (54/100)")  # BVB: întreg
    assert "trendul și momentumul sunt pozitive (100,0/100)" in txt
    assert "Tehnicul e mai bun decât fundamentalul." in txt
    assert txt.endswith("+4,6% față de media BVB la 6 luni.")
    assert "netestat" not in txt


def test_characterize_global_pillars_and_untested():
    pillars = [("Evaluare", 12), ("Calitate", 89), ("Sănătate", 100), ("Rentabilitate", None)]
    txt = characterize(is_bvb=False, fund_label="PROFIL MEDIU", fund_score=66.8, moment_score=30,
                       pillars=pillars, n_alerts=2)
    assert "pe pilonii cu date (66,8/100)" in txt
    assert "; trendul e negativ (30,0/100)." in txt
    assert "Punct tare: Sănătate 100/100; punct slab: Evaluare 12/100." in txt
    assert "2 alerte de context" in txt
    assert "Fundamental, compania e la mijloc pe pilonii cu date (66,8/100)" in txt
    assert txt.endswith("nici momentul n-au prezis randamentul; UE netestat.")


@pytest.mark.parametrize("label, score, conn, cons", [
    ("FAVORABIL", 90, ", iar ", "Ambii pași sunt aliniați."),
    ("FAVORABIL", 20, ", dar ", "prețul e încă în scădere"),
    ("NEFAVORABIL", 85, ", dar ", "Creșterea prețului nu e susținută de fundamental."),
    ("NEFAVORABIL", 10, ", iar ", "Niciun pas nu susține compania acum."),
])
def test_characterize_connectors(label, score, conn, cons):
    txt = characterize(is_bvb=False, fund_label=label, fund_score=50, moment_score=score)
    assert conn in txt and cons in txt


def test_characterize_missing_data():
    txt = characterize(is_bvb=False, fund_label="DATE INSUFICIENTE", moment_score=None)
    assert txt.startswith("Fundamentalul nu se poate evalua (date insuficiente); momentul nu se poate calcula")
    # pilonii fără date nu dau „punct tare/slab"; o singură notă nu face comparație
    txt2 = characterize(is_bvb=False, fund_label="FAVORABIL", fund_score=80, moment_score=50,
                        pillars=[("Evaluare", 90), ("Calitate", None)])
    assert "Punct tare" not in txt2


def test_characterize_has_no_buy_sell_words():
    for label in ("FAVORABIL", "NEUTRU", "NEFAVORABIL"):
        for m in (10, 60, 95):
            txt = characterize(is_bvb=True, fund_label=label, fund_score=50, moment_score=m).upper()
            for word in ("CUMPĂRĂ", "VINDE", "EVITĂ", "BUY", "SELL", "ACUMULEAZĂ"):
                assert word not in txt


def _levels(flags):
    return {f["title"]: f["level"] for f in flags}


def test_context_flags_order_and_levels():
    flags = context_flags(is_bvb=False, altman_zone="distress", spread=-0.35, spread_label="SUA",
                          regime_msg="🚨 REGIM PANICĂ (Volatilitate Extremă)", opt_pc=1.3, opt_iv=55.0,
                          iv_rank=None, iv_days=3, sentiment=0.4, n_news=8, inst_pct=72, q_ratio=0.5, rsi=78, rvol=2.0)
    lv = _levels(flags)
    assert lv["Altman Z"] == "alerta" and lv["Curba randamentelor"] == "alerta"
    assert lv["Regim K-Means"] == "atentie"   # model netestat: cel mult galben
    assert lv["Opțiuni P/C"] == "atentie" and lv["Calitatea profitului"] == "atentie"
    assert lv["Știri"] == "pozitiv"
    assert lv["IV la bani"] == "info" and "IV Rank N/A (3 din 20 zile" in [f for f in flags if f["title"] == "IV la bani"][0]["text"]
    order = [f["level"] for f in flags]
    assert order == sorted(order, key=["alerta", "atentie", "pozitiv", "info"].index)
    assert count_alerts(flags) == 5


def test_context_flags_bvb_and_financial_rules():
    flags = context_flags(is_bvb=True, is_financial=True, altman_zone="distress", spread=0.8,
                          inst_pct=7, q_ratio=0.2)
    titles = {f["title"] for f in flags}
    assert "Instituționali" not in titles       # fără sens la BVB
    assert "Altman Z" not in titles              # nu se aplică financiarelor
    assert "Calitatea profitului" not in titles  # nici CFO/profit la financiare
    assert count_alerts(flags) == 0


def test_context_flags_missing_values_give_no_signal():
    flags = context_flags(is_bvb=False, spread=None, spread_label="curba SUA indisponibilă",
                          opt_pc=None, opt_iv=float("nan"), sentiment=None, n_news=0,
                          inst_pct=None, q_ratio=None, rsi=None, rvol=None)
    lv = _levels(flags)
    assert lv == {"Curba randamentelor": "info", "Știri": "info"}
    assert count_alerts(flags) == 0


def test_context_flags_iv_rank_and_news_caveat():
    flags = context_flags(is_bvb=False, spread=0.5, opt_pc=0.9, opt_iv=30.0, iv_rank=85, iv_days=25,
                          sentiment=-0.3, n_news=5)
    by = {f["title"]: f for f in flags}
    assert by["IV Rank"]["level"] == "atentie" and "85%" in by["IV Rank"]["text"]
    assert by["Opțiuni P/C"]["level"] == "info"
    assert by["Știri"]["level"] == "atentie" and "nesigură" in by["Știri"]["text"]


def test_flags_do_not_return_scores():
    flags = context_flags(is_bvb=False, spread=1.0)
    for f in flags:
        assert set(f) == {"level", "title", "text"}
        assert not any(isinstance(v, (int, float)) and not math.isnan(v) for v in f.values() if not isinstance(v, str))


def test_final_verdict_tabelul_aprobat():
    from analytics.decision import final_verdict
    assert final_verdict("FAVORABIL", 85) == ("CANDIDAT DE CUMPĂRARE", "up")
    assert final_verdict("FAVORABIL", 79.9)[0] == "DE URMĂRIT, AȘTEAPTĂ MOMENTUL"
    assert final_verdict("FAVORABIL", None)[0] == "DE URMĂRIT, AȘTEAPTĂ MOMENTUL"
    assert final_verdict("NEUTRU", 100) == ("NEUTRU", "muted")
    assert final_verdict("NEFAVORABIL", 100) == ("EVITĂ", "down")
    assert final_verdict(None, 90) == ("FĂRĂ VERDICT", "muted")
    assert final_verdict("DATE INSUFICIENTE", 90)[0] == "FĂRĂ VERDICT"


def test_criteriile_lui_daniel():
    from analytics.decision import my_criteria, growth, upside
    vals = {"margin": 0.12, "rev_growth": 0.05, "ni_growth": -0.02, "debt": 0.45, "pe": 12.0, "pbv": 1.6,
            "gn": 19.2, "roa": 0.05, "roe": None, "cap_ron": 2.5e9}
    rows, ok, n = my_criteria(vals)
    assert (ok, n) == (7, 9) and len(rows) == 10
    by = {r["key"]: r for r in rows}
    assert by["ni_growth"]["ok"] is False and by["pbv"]["ok"] is False and by["roe"]["ok"] is None
    assert by["roa"]["ok"] is True                                    # pragul e inclusiv (≥ 5%)
    assert by["margin"]["value"] == "12,0%" and by["cap_ron"]["value"] == "2,50 mld. lei"
    assert my_criteria({"pe": -8.0})[0][4]["ok"] is False             # P/E negativ (pierdere) nu trece
    assert growth(110, 100) == pytest.approx(0.10) and growth(5, -2) is None and growth(None, 1) is None
    assert upside(120, 100) == pytest.approx(0.20) and upside(120, 0) is None


def test_verdict_note_bvb_testat_sua_descriptiv():
    from analytics.decision import verdict_note
    from analytics.bvb_fundamental import final_verdict as bvb_two_step
    _, _, hist = bvb_two_step(2, 85)                                  # FAVORABIL + moment ≥ 80
    note = verdict_note(True, hist)
    assert "testată pe BVB" in note and "+9,2%" in note and "N = 386" in note
    assert "n-au prezis randamentul" in verdict_note(False) and "UE netestat" in verdict_note(False)


def test_indatorarea_datorii_pe_active_cu_levierul_echivalent():
    from analytics.decision import my_criteria
    row = lambda v: next(r for r in my_criteria({"debt": v})[0] if r["key"] == "debt")
    assert row(0.70)["ok"] is True and row(0.7001)["ok"] is False
    assert row(0.70)["value"] == "70,0% (levier 2,33)" and row(0.50)["value"] == "50,0% (levier 1,00)"
    assert row(1.2)["value"] == "120,0% (capital propriu negativ)" and row(1.2)["ok"] is False
    assert "2,33" in row(0.5)["threshold"]


# --- Sentiment: praguri comune și fereastra știrilor (14.11) ---

def test_sentiment_band_praguri():
    from analytics.decision import sentiment_band
    assert sentiment_band(-0.08) == ("Neutru", "muted")       # AAPL 13.11: cardul spunea „Pesimism”
    assert sentiment_band(0.15) == ("Neutru", "muted")        # pragul exact rămâne neutru (ca în Context: s > 0,15)
    assert sentiment_band(0.16) == ("Optimism", "up")
    assert sentiment_band(0.25) == ("Euforie media", "up")
    assert sentiment_band(-0.16) == ("Pesimism", "down")
    assert sentiment_band(-0.25) == ("Panică", "down")
    assert sentiment_band(None) == ("N/A", "muted")
    assert sentiment_band(float("nan")) == ("N/A", "muted")


def test_news_window():
    from analytics.decision import news_window
    items = [{"date_str": "2026-11-13 18:00"}, {"date_str": "2026-11-10 09:30"}, {"title": "fără dată"}]
    assert news_window(items) == "3 titluri, 10.11–13.11"
    assert news_window([{"date_str": "2026-11-13 18:00"}]) == "1 titlu, 13.11"
    assert news_window([]) == "0 titluri"


def test_final_verdict_sua_ue_profil_si_trend_fara_indemn():
    # Decizia din 01.12.2026: la SUA/UE cardul de verdict arată profilul și trendul; culoarea e a profilului.
    from analytics.decision import final_verdict
    assert final_verdict("PROFIL SOLID", 85) == ("PROFIL SOLID · TREND POZITIV", "up")
    assert final_verdict("PROFIL SOLID", 79.9) == ("PROFIL SOLID · TREND NECLAR", "up")
    assert final_verdict("PROFIL MEDIU", 40) == ("PROFIL MEDIU · TREND NECLAR", "warn")
    assert final_verdict("PROFIL SLAB", 39.9) == ("PROFIL SLAB · TREND NEGATIV", "down")
    assert final_verdict("PROFIL SLAB", 95) == ("PROFIL SLAB · TREND POZITIV", "down")
    assert final_verdict("PROFIL INCOMPLET", None) == ("PROFIL INCOMPLET · TREND N/A", "muted")
    for prof in ("PROFIL SOLID", "PROFIL MEDIU", "PROFIL SLAB", "PROFIL INCOMPLET"):
        for m in (None, 10, 60, 95):
            label = final_verdict(prof, m)[0]
            assert "CUMPĂR" not in label and "EVITĂ" not in label and "URMĂRIT" not in label
    # BVB neschimbat
    assert final_verdict("FAVORABIL", 85) == ("CANDIDAT DE CUMPĂRARE", "up")


def test_characterize_profil_sua_fara_candidat_si_incomplet():
    txt = characterize(is_bvb=False, fund_label="PROFIL SOLID", fund_score=75, moment_score=20)
    assert "compania arată bine" in txt and ", dar " in txt
    assert "Profilul e solid, dar prețul e încă în scădere." in txt and "candidat" not in txt
    txt2 = characterize(is_bvb=False, fund_label="PROFIL SOLID", fund_score=75, moment_score=60)
    assert "Profilul e solid; tehnicul nu confirmă o direcție." in txt2
    inc = characterize(is_bvb=False, fund_label="PROFIL INCOMPLET", fund_score=61.5, moment_score=90)
    assert inc.startswith("Fundamental, profil incomplet: un pilon nu are date, iar scorul pe ceilalți e 61,5/100; "
                          "trendul și momentumul sunt pozitive (90,0/100).")
    # BVB: textul „candidat” rămâne
    bvb = characterize(is_bvb=True, fund_label="FAVORABIL", fund_score=80, moment_score=60)
    assert "Compania e candidat; momentul intrării nu e confirmat de tehnic." in bvb


# --- Contribuția fiecărui titlu la scorul de sentiment (01.12) ---

def test_finbert_contributie_pe_titlu():
    from analytics.decision import finbert_contribution
    assert finbert_contribution("positive", 0.92) == 0.92
    assert finbert_contribution("negative", 0.81) == -0.81
    assert finbert_contribution("neutral", 0.77) == 0.0
    assert finbert_contribution("neutral", None) == 0.0          # la neutru încrederea nu contează
    assert finbert_contribution("positive", None) is None         # lipsă, nu 0
    assert finbert_contribution("LABEL_7", 0.9) is None


def test_media_contributiilor_reface_scorul():
    from analytics.decision import contributions_mean
    # 7 titluri: (0,90 − 0,95 − 0,88 + 0 + 0 + 0 + 0) / 7 = −0,93 / 7 = −0,1329
    m, n = contributions_mean([0.90, -0.95, -0.88, 0.0, 0.0, 0.0, 0.0])
    assert n == 7 and abs(m - (-0.93 / 7)) < 1e-12
    m, n = contributions_mean([0.5, None, -0.1])                  # titlul fără etichetă e exclus
    assert n == 2 and abs(m - 0.2) < 1e-12
    assert contributions_mean([None]) == (None, 0)
    assert contributions_mean([]) == (None, 0)


# --- Fraza despre știri din „Prezentare generală” și steagul din Context: aceleași 5 trepte, exemplul potrivit (01.12) ---

def test_fraza_stiri_neutru_arata_ambele_extreme():
    from analytics.decision import news_sentiment_sentence
    # AAPL 01.12: −0,95 + 0,90 − 0,94 + 4 × 0 = −0,99 / 7 = −0,14 → Neutru
    items = [("Apple Stocks Move Lower", -0.95), ("AI Adoption Drives Growth", 0.90), ("What Could Derail", -0.94),
             ("Burry 1", 0.0), ("Burry 2", 0.0), ("Tariffs", 0.0), ("Burry 3", 0.0)]
    lvl, txt = news_sentiment_sentence(-0.99 / 7, items)
    assert lvl == "muted"
    assert txt.startswith("Sentimentul știrilor recente: neutru (−0,14, media pe 7 titluri).") or \
        txt.startswith("Sentimentul știrilor recente: neutru (-0,14, media pe 7 titluri).")
    assert "cel mai pozitiv «AI Adoption Drives Growth» (+0,90)" in txt
    assert "cel mai negativ «Apple Stocks Move Lower»" in txt and "0,95" in txt


def test_fraza_stiri_exemplul_are_semnul_etichetei():
    from analytics.decision import news_sentiment_sentence
    items = [("primul, negativ", -0.60), ("pozitiv mic", 0.50), ("pozitiv mare", 0.95), ("neutru", 0.0)]
    lvl, txt = news_sentiment_sentence(0.2125, items)       # (−0,60 + 0,50 + 0,95) / 4 = 0,2125 → Optimism
    assert lvl == "up" and "optimism" in txt and "«pozitiv mare» (+0,95)" in txt and "primul" not in txt
    lvl, txt = news_sentiment_sentence(-0.30, [("bun", 0.2), ("rău", -0.8)])
    assert lvl == "down" and "panică" in txt and "«rău»" in txt and "«bun»" not in txt
    lvl, txt = news_sentiment_sentence(0.0, [("a", 0.0), ("b", None)])
    assert lvl == "muted" and txt.endswith("Toate titlurile sunt neutre.")
    assert news_sentiment_sentence(None, items) == (None, None)


def test_steag_stiri_cinci_trepte():
    from analytics.decision import context_flags
    by = lambda s: {f["title"]: f for f in context_flags(is_bvb=False, sentiment=s, n_news=7)}["Știri"]
    assert by(0.30)["level"] == "pozitiv" and "euforie media" in by(0.30)["text"]
    assert by(0.20)["level"] == "pozitiv" and "sentiment optimism" in by(0.20)["text"]
    assert by(-0.14)["level"] == "info" and "sentiment neutru" in by(-0.14)["text"]
    assert by(-0.20)["level"] == "atentie" and "sentiment pesimism" in by(-0.20)["text"]
    assert by(-0.30)["level"] == "atentie" and "sentiment panică" in by(-0.30)["text"]
