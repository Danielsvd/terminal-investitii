"""Analiza din pagina Piață globală: datele în plus (analytics/llm_extra.py), generarea, corectura limbii și reluarea
(data/llm_job.py), HTML-ul (ui/llm_box.py). Fără rețea, valori sintetice."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from analytics import diversification as dv
from analytics import llm_extra
from analytics.market_snapshot import PageSnapshot
from data.llm_client import LlmConfig, LlmError, LlmResult, PingResult
from data.llm_job import JobBox, analyze_market, load_last_analysis, polish, same_meaning_marks
from tests.test_llm_analysis import good
from ui.llm_box import _same_data, detail_sections, verdict_html

CFG = LlmConfig("http://x", "m:1")


def holdings():
    """100.000 lei: 40% acțiune SUA, 20% acțiune RO, 10% ETF, 20% titluri RO în EUR, 10% numerar în lei."""
    cols = ["Symbol", "Class", "Currency", "Value", "ValueRON", "Issuer", "Broker", "Country", "Sector"]
    return pd.DataFrame([
        ("AAA", dv.CLASS_STOCK, "USD", 1.0, 40000.0, "AAA", "IBKR", "United States", "Technology"),
        ("BBB.RO", dv.CLASS_STOCK, "RON", 1.0, 20000.0, "BBB.RO", "Tradeville", "Romania", "Energy"),
        ("ETF.DE", dv.CLASS_ETF, "EUR", 1.0, 10000.0, "ETF.DE", "XTB", None, None),
        ("R1AE", dv.CLASS_BOND, "EUR", 1.0, 20000.0, "Romania", "Tradeville", "Romania", None),
        ("Numerar", dv.CLASS_CASH, "RON", 1.0, 10000.0, "Numerar", "Tradeville", None, None)], columns=cols)


def test_portofoliul_doar_ponderi():
    lt = {"ETF.DE": {"Valuta": {"USD": 0.5, "EUR": 0.5}, "Regiune": {"SUA": 1.0}, "Sector": {"Technology": 1.0}}}
    f = llm_extra.portfolio_facts(holdings(), lt)
    assert "40,0%" in f["Cele mai mari 4 poziții"] and "Numerar" not in f["Cele mai mari 4 poziții"]
    # USD: 40% + jumătate din ETF = 45% → 4,5%; acțiuni + ETF: 70% → 7,0%; România: 20 + 20 + 10 = 50%
    assert "4,5%" in f["Dacă dolarul scade cu 10% față de leu"]
    assert "7,0%" in f["Dacă toate acțiunile și ETF-urile scad cu 10%"]
    assert f["Expunerea totală la România"].startswith("50,0% = Acțiuni românești 20,0% · Titluri de stat RO 20,0% · Numerar în lei 10,0%")
    assert not any(".000" in v or "0000" in v for v in f.values())            # nicio sumă în lei
    assert llm_extra.portfolio_facts(None) == {} and llm_extra.portfolio_facts(holdings().iloc[0:0]) == {}


def test_titlurile_in_euro_numerarul_si_stresul():
    bonds = pd.DataFrame([{"Symbol": "R1AE", "Price": 100.0, "Coupon": 6.0, "Maturity": pd.Timestamp("2031-12-30"), "Currency": "EUR"}])
    f = llm_extra.portfolio_facts(holdings(), {}, bonds, pd.Timestamp("2026-12-30"))
    # la paritate randamentul = cuponul; durata modificată la 5 ani și 6% = (1 − 1,06⁻⁵) / 0,06 = 4,21
    assert f["Titlul R1AE"] == ("20,0% din portofoliu, titlu de stat RO în EUR, scadent la 30.12.2031, randament la scadență "
                                "6,00%, la +1 pp dobândă prețul scade cu circa 4,2%")
    assert f["Numerarul pe valute (din total portofoliu)"] == "RON 10,0%"
    # „Leu mai puternic”: USD 40% · −8% = −3,2; EUR (ETF 10% + titlu 20%) · −5% = −1,5 → −4,7%
    assert f["Test ipotetic: Leu mai puternic"].startswith("portofoliul -4,7% în lei, +0,3% în euro")   # 0,953 / 0,95
    assert "Cel mai sever test ipotetic, în euro" in f and f["Cel mai sever test ipotetic, în euro"].endswith("din 5 teste")
    assert "Fără efectul dobânzii" not in f["Test ipotetic: Criză în România"]
    bonds["Maturity"] = None
    f = llm_extra.portfolio_facts(holdings(), {}, bonds, pd.Timestamp("2026-12-30"))
    assert f["Titlul R1AE"].endswith("în EUR") and "Fără efectul dobânzii la: R1AE" in f["Test ipotetic: Criză în România"]
    assert "Cel mai sever test ipotetic, în euro" not in f


def test_legaturile():
    idx = pd.date_range("2005-01-03", "2026-12-25", freq="W-FRI")
    rng = np.random.default_rng(1)
    x = pd.Series(2.0 + np.cumsum(rng.normal(0, 0.05, len(idx))), index=idx)
    series = {"DFII10": x, "GC=F": np.exp(8 - 0.5 * x), "^GSPC": None}         # aurul: exact invers dobânzii reale
    rows = llm_extra.links_rows(series)
    assert [r["Legătura"] for r in rows] == ["Dobânda reală SUA și aurul"]      # seriile lipsă nu dau rânduri
    assert rows[0]["recent"].startswith("-1,00 (2022–azi, ") and "Tot eșantionul" in rows[0]["pe tot istoricul"]
    assert "20 ferestre)" in rows[0]["recent"]                                  # 5 ani × 4 ferestre; „mic” e sub 20
    assert set(llm_extra.moves_facts(series)) == {"Aur (futures)", "Dobânda reală 10 ani (TIPS)"}


@pytest.fixture
def snap():
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("azi", "Azi", {"VIX": "15,20"})
    s.add_metrics("stres", "Stres", {"Spread high yield": "3,50 pp", "Spread high yield percentila în ~3 ani": "91%"})
    s.add_calendar([{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}])
    s.add_headlines(["Oil slides 5% for third week"])
    return s


def answer():
    a = good()
    a["contradictii"][0]["text"] = "Credit scump, VIX normal."
    a["portofoliu"] = "Portofoliul depinde de dolar."
    return a


@pytest.mark.parametrize("before, after, ok", [
    ("Creditul scade cu 0,17 pp, dar nu e liniștit.", "Creditul scade cu 0,17 pp, dar nu este liniștit.", True),
    ("Scade cu 0,17 pp.", "Scade cu 0,18 pp.", False), ("Nu crește.", "Crește.", False),
    ("RSP e sub SPY pe 3 luni.", "RSP e peste SPY pe 3 luni.", False), ("Riscul crește.", "Riscul crește. " * 4, False)])
def test_corectura_nu_poate_schimba_sensul(before, after, ok):
    assert same_meaning_marks(before, after) is ok


def test_polish_inlocuieste_doar_ce_e_sigur():
    def chat(cfg, system, user, **k):
        texts = json.loads(user)["texte"]
        texts[0] = "Corecție ordonată, corectată."[:len(texts[0]) + 4]
        texts[1] = texts[1].replace("15,20", "51,20")
        return LlmResult(text="", data={"texte": texts}, model="m")
    a = answer()
    out, changed, rejected = polish(CFG, a, chat)
    assert (changed, rejected) == (1, 1) and out["regim"] == a["regim"] and out["pe_scurt"] != a["pe_scurt"]
    assert a["pe_scurt"] == "Corecție ordonată."                                # răspunsul primit nu se modifică

    def fail(*x, **k):
        raise LlmError("timeout")
    assert polish(CFG, a, fail) == (a, 0, 0)
    assert polish(CFG, a, lambda *x, **k: LlmResult(text="", data={"texte": ["unul"]}, model="m"))[0] == a
    assert polish(CFG, {"teme": "text", "verdict": None}, fail)[0] == {"teme": "text", "verdict": None}


def fake_chat(calls, tokens=100):
    def chat(cfg, system, user, schema, num_ctx, timeout, think=False):
        calls.append((num_ctx, think))
        data = answer() if think else {"texte": json.loads(user)["texte"]}
        return LlmResult(text="", data=data, model=cfg.model, prompt_tokens=tokens, output_tokens=5)
    return chat


def run(snap, folder, calls, **k):
    return analyze_market(CFG, snap, folder, ping_fn=lambda c: PingResult(ok=True), chat_fn=fake_chat(calls, **k),
                          now_fn=lambda: datetime(2026, 12, 30, 21, 30))


def test_generare_salvare_si_reluare(snap, tmp_path):
    llm_extra.add_extra(snap, llm_extra.portfolio_facts(holdings()))
    calls = []
    it = run(snap, tmp_path, calls)
    assert calls == [(65536, True), (65536, False)] and it.verification.ok, it.verification.issues
    files = list(tmp_path.glob("*.json"))
    assert [f.name for f in files] == ["analiza_piata_2026-12-30_213000_m-1.json"]
    assert json.loads(files[0].read_text(encoding="utf-8"))["verdict"]["postura"] == "echilibrat"
    back = JobBox(load_last_analysis(tmp_path)).last
    assert back.verification.answer == it.verification.answer and back.generated == it.generated
    files[0].write_text("{", encoding="utf-8")
    assert load_last_analysis(tmp_path) is None and load_last_analysis(None) is None
    assert load_last_analysis(tmp_path / "nu") is None


def test_contextul_depasit_nu_da_analiza(snap):
    with pytest.raises(LlmError, match="contextul"):
        run(snap, None, [], tokens=65536)


def test_html(snap):
    llm_extra.add_extra(snap, {"Clase de active": "ETF 100,0%"})
    c = run(snap, None, []).verification
    c.answer["pe_scurt"] = "<script>x</script> $5"
    top = verdict_html(c)
    assert "<script>" not in top and "&#36;5" in top and "ECHILIBRAT" in top and "SCUMP" in top and "Contra:" in top
    titles = [t for t, _, _ in detail_sections(c)]
    assert titles == ["🔍 Analiza pe teme", "💼 Portofoliul tău în mediul de azi", "🧩 Consecințe pe active", "🧭 Scenarii",
                      "📰 Contradicții, știri și calendar"]
    assert "\n" not in top                                                       # Markdown nu poate rupe blocul
    assert c.sections_used() == {"stres", "azi"}


def test_sansele_apar_la_scenarii(snap):
    from analytics import scenario_history as sh
    own = PageSnapshot.from_dict(snap.to_dict())
    f = sh.chance_facts({"data": pd.Timestamp("2026-12-30"), "grupa": "2–3 semne", "aprinse": ["trend slab"]})
    llm_extra.add_extra(snap, chances=f)
    it = run(snap, None, [])
    html = dict((t, b) for t, b, _ in detail_sections(it.verification, it.snapshot.sections["sanse"]["valori"]))["🧭 Scenarii"]
    assert html.count("📊") == 3 and "28% din cazuri" in html and "nu cât de probabil" in html
    assert "📊" not in "".join(b for _, b, _ in detail_sections(it.verification))
    assert _same_data(it.snapshot, own)


def test_portofoliul_cerut_doar_cand_exista(snap):
    from analytics.llm_analysis import prepare, validate_analysis
    a = answer()
    a["portofoliu"] = ""
    assert validate_analysis(a, prepare(snap)).ok
    llm_extra.add_extra(snap, {"Clase de active": "ETF 100,0%"})
    assert [i.where for i in validate_analysis(a, prepare(snap)).issues] == ["portofoliu"]


def test_datele_cerute_la_analiza_nu_inseamna_pagina_schimbata(snap):
    from analytics.llm_analysis import prepare
    full = PageSnapshot.from_dict(snap.to_dict())
    llm_extra.add_extra(full, {"Clase de active": "ETF 100,0%"})
    assert _same_data(prepare(full), snap)
    snap.sections["azi"]["valori"]["vix"] = "16,00"
    assert not _same_data(prepare(full), snap)
