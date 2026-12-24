"""analytics/llm_market.py: verificarea răspunsului (numere, chei, cauze, calendar, format), insigna, evidențierea.
Plus exemplul sintetic din tools/llm_market_run.py. Valori sintetice."""
import json

import pytest

from analytics.llm_guard import extract_numbers
from analytics.llm_market import (
    PROMPT_VERSION, SCHEMA, SYSTEM_PROMPT, build_record, build_user_prompt, highlight_uncovered, snapshot_from_json,
    validate_answer,
)
from analytics.market_snapshot import PageSnapshot
from tools.llm_market_run import example_snapshot


@pytest.fixture
def snap():
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("macro", "Scor", {"Scor": "62,4", "Eticheta": "FAVORABIL"})
    s.add_metrics("azi", "Azi", {"VIX": "15,20", "Fear & Greed": None})
    s.add_table("latime", "Lățime", [{"Pereche": "RSP / SPY", "Diferență 12 luni": "−6,8 pp"}],
                ["Pereche"], ["Diferență 12 luni"])
    s.add_calendar([{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}])
    s.add_headlines(["Fed officials signal patience on further rate cuts",
                     "Oil slides 5% for third week on supply glut worries"])
    return s


def good_answer():
    return {
        "rezumat": "Scorul macro e 62,4, FAVORABIL, cu VIX la 15,20.",
        "puncte": [{"tema": "Lățime", "text": "RSP/SPY la −6,8 pp pe 12 luni: piață îngustă.",
                    "fapte": ["latime.rsp_spy_diferenta_12_luni"]}],
        "contradictii": [{"text": "Scor FAVORABIL, dar piață îngustă.",
                          "fapte": ["macro.eticheta", "latime.rsp_spy_diferenta_12_luni"]}],
        "de_urmarit": [{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}],
        "cauze": [{"text": "Petrolul a scăzut cu 5%.", "titlu": "Oil slides 5% for third week"}],
    }


def test_raspuns_corect_ok(snap):
    v = validate_answer(good_answer(), snap)
    assert v.ok, v.badge()
    assert v.badge().startswith("✅")
    assert v.answer["cauze"] == [{"text": "Petrolul a scăzut cu 5%.", "titlu": "Oil slides 5% for third week"}]
    assert v.answer["de_urmarit"][0]["in_calendar"] is True


def test_numar_inventat(snap):
    a = good_answer()
    a["rezumat"] = "Scorul macro e 64,1."
    v = validate_answer(a, snap)
    assert [(i.where, [t.text for t in i.tokens]) for i in v.number_issues] == [("rezumat", ["64,1"])]
    assert v.badge() == "⚠️ 1 numere fără acoperire"


def test_na_nu_se_completeaza(snap):
    a = good_answer()
    a["puncte"][0]["text"] = "Fear & Greed e 58."
    v = validate_answer(a, snap)
    assert [t.text for t in v.number_issues[0].tokens] == ["58"]


def test_chei_inexistente_si_punct_fara_fapte(snap):
    a = good_answer()
    a["puncte"].append({"tema": "VIX", "text": "VIX 15,20.", "fapte": ["azi.vixx"]})
    a["contradictii"][0]["fapte"].append("nu.exista")
    v = validate_answer(a, snap)
    assert v.bad_fact_keys == [("puncte[1]", "azi.vixx"), ("contradictii[0]", "nu.exista")]
    assert v.points_without_facts == [1]


def test_cauza_fara_titlu_literal_e_ascunsa(snap):
    a = good_answer()
    a["cauze"] = [{"text": "Piața a scăzut din cauza Fed.", "titlu": "Fed signals patience"},   # parafrazat
                  {"text": "Fed rămâne prudent.", "titlu": "Fed officials signal patience"}]  # literal
    v = validate_answer(a, snap)
    assert v.answer["cauze"] == [{"text": "Fed rămâne prudent.", "titlu": "Fed officials signal patience"}]
    assert v.causes_dropped == [{"text": "Piața a scăzut din cauza Fed.", "titlu": "Fed signals patience"}]
    assert "1 cauze fără titlu verificat (ascunse)" in v.badge()


def test_eticheta_din_prompt_nu_ascunde_cauza(snap):
    title = snap.headlines[0]
    a = good_answer()
    a["cauze"] = [{"text": "Un motiv.", "titlu": f"T1 = {title}"}, {"text": "Alt motiv.", "titlu": "T2 = Titlu inventat"},
                  {"text": "Fără titlu.", "titlu": "T1 = "}]
    v = validate_answer(a, snap)
    assert v.answer["cauze"] == [{"text": "Un motiv.", "titlu": title}]        # afișat fără etichetă
    assert [c["titlu"] for c in v.causes_dropped] == ["Titlu inventat", ""]    # protecția rămâne


def test_numerele_din_titlu_acopera_doar_cauza(snap):
    a = good_answer()
    a["rezumat"] = "Petrolul a scăzut 5%."            # 5 nu e în date: acoperit doar în cauză
    v = validate_answer(a, snap)
    assert [t.text for t in v.number_issues[0].tokens] == ["5%"]


def test_fara_titluri_nicio_cauza():
    s = PageSnapshot()
    s.add_metrics("a", "A", {"X": "1,5"})
    v = validate_answer({"rezumat": "", "puncte": [], "contradictii": [], "de_urmarit": [],
                         "cauze": [{"text": "t", "titlu": ""}]}, s)
    assert v.answer["cauze"] == [] and len(v.causes_dropped) == 1


def test_de_urmarit_in_afara_calendarului(snap):
    a = good_answer()
    a["de_urmarit"].append({"data": "24.12.2026", "eveniment": "Decizia BCE"})
    a["de_urmarit"].append({"data": "22.12.2026", "eveniment": "Cereri inițiale de șomaj"})  # dată greșită
    v = validate_answer(a, snap)
    assert v.watch_flagged == [1, 2]
    assert [t.text for i in v.number_issues for t in i.tokens] == ["24.12.2026", "22.12.2026"]


def test_format_gresit_nu_crapa(snap):
    bad = {"rezumat": 5, "puncte": "text", "contradictii": [3], "de_urmarit": None, "cauze": [{"text": 1, "titlu": 2}]}
    v = validate_answer(bad, snap)
    assert set(v.shape_errors) >= {"rezumat", "puncte", "contradictii[0]", "cauze[0].text", "cauze[0].titlu"}
    assert not v.ok


def test_highlight_uncovered_scapa_html():
    text = "VIX <b>15,20</b> și 64,1%."
    toks = [t for t in extract_numbers(text) if t.text == "64,1%"]
    assert highlight_uncovered(text, toks) == "VIX &lt;b&gt;15,20&lt;/b&gt; și <mark>64,1%</mark>."
    assert highlight_uncovered("a & b", []) == "a &amp; b"


def test_schema_si_prompt():
    assert SCHEMA["required"] == ["rezumat", "puncte", "contradictii", "de_urmarit", "cauze"]
    assert PROMPT_VERSION == "piata_globala-6"
    for rule in ("format românesc", "cumpărare sau vânzare", "delta", "„5 din 8”", "Cel mult 4 chei pe punct",
                 "DOAR în „cauze”", 'FĂRĂ „=”', '"fapte": ["macro.scor", "azi.vix"]',
                 "„Diferență N luni”", "BET (prin ETF TVBETETF)", "fără să adauge",
                 "Randamentul și prețul unei obligațiuni merg invers"):
        assert rule in SYSTEM_PROMPT


def test_exemplul_sintetic():
    s = example_snapshot()
    facts = s.facts()
    assert len(s.sections) == 19 and len(facts) > 200 and len(s.headlines) == 10
    assert "directia.cereri_initiale_de_somaj_media_pe_4_saptamani_mii_delta_3_luni" in facts
    d = {k.split(".")[1]: int(v) for k, v in facts.items() if k.startswith("directia_sumar.")}
    assert d["se_imbunatatesc"] + d["se_deterioreaza"] + d["stabile"] == d["randuri_colorate_cu_date"]
    assert all(v is None or isinstance(v, str) for v in facts.values())
    user = build_user_prompt(s)
    # Mărimea promptului. Măsurat pe Mac (22.12, v3): 15.887 caractere = 6.674 tokeni (~2,38 caractere/token).
    # 20.000 de caractere ≈ 8.400 tokeni + ~2.000 la ieșire ≈ 10.400 < num_ctx 16.384.
    assert len(SYSTEM_PROMPT) + len(user) < 20000
    # Exemplul trece prin JSON fără pierderi
    assert PageSnapshot.from_json(json.dumps(s.to_dict())).to_dict() == s.to_dict()
    # Valorile din exemplu se acoperă singure (ex. scorul și o dobândă)
    v = validate_answer({"rezumat": "Scor 62,4; DGS10 4,99; spread HY 2,98 pp; S&P 500 6.812,40.",
                         "puncte": [{"tema": "x", "text": "y", "fapte": ["macro.scor"]}],
                         "contradictii": [], "de_urmarit": [], "cauze": []}, s)
    assert v.ok, v.badge()


def test_peste_patru_chei_in_fapte(snap):
    a = good_answer()
    keys = ["macro.scor", "macro.eticheta", "azi.vix", "latime.rsp_spy_diferenta_12_luni"]
    a["puncte"][0]["fapte"] = keys                      # exact 4: în regulă
    assert validate_answer(a, snap).ok
    a["puncte"][0]["fapte"] = keys + ["calendar.1"]     # 5: semnalat
    a["contradictii"][0]["fapte"] = keys + ["azi.fear_greed"]
    v = validate_answer(a, snap)
    assert v.too_many_facts == [("puncte[0]", 5), ("contradictii[0]", 5)]
    assert v.badge() == "⚠️ 2 puncte cu peste 4 chei"


# ---------- J4 (22.12.2026): verificarea față de secțiunile citate la fiecare punct ----------

def test_numar_de_pe_pagina_dar_nu_din_sectiunile_citate(snap):
    a = good_answer()
    a["puncte"][0]["text"] = "RSP/SPY la −6,8 pp pe 12 luni, cu VIX la 15,20."   # 15,20 există, dar secțiunea azi nu e citată
    v = validate_answer(a, snap)
    assert v.ok and v.badge().startswith("✅")                                   # nu schimbă insigna
    assert [(i.where, [t.text for t in i.tokens]) for i in v.uncited_issues] == [("puncte[0].text", ["15,20"])]
    assert v.uncited_note() == "1 numere există pe pagină, dar nu în secțiunile citate la punctul lor"


def test_cheia_citata_acopera(snap):
    a = good_answer()
    a["puncte"][0]["text"] = "RSP/SPY la −6,8 pp pe 12 luni, cu VIX la 15,20."
    a["puncte"][0]["fapte"].append("azi.vix")
    v = validate_answer(a, snap)
    assert v.uncited_issues == [] and v.uncited_note() is None


def test_alt_rand_din_sectiunea_citata_acopera_si_cu_cheie_gresita(snap):
    snap.add_metrics("azi", "Azi", {"VIX ieri": "16,45"})
    a = good_answer()
    a["puncte"][0] = {"tema": "VIX", "text": "VIX la 15,20, față de 16,45.", "fapte": ["azi.vixx", "azi.vix"]}
    v = validate_answer(a, snap)
    assert v.uncited_issues == [] and v.bad_fact_keys == [("puncte[0]", "azi.vixx")]


def test_sufixul_valoare_se_citeste_drept_cheia_de_baza(snap):
    a = good_answer()
    a["puncte"][0] = {"tema": "VIX", "text": "VIX la 15,20.", "fapte": ["azi.vix_valoare"]}
    a["contradictii"] = [{"text": "Scor 62,4.", "fapte": ["macro.scor_valoare"]}]
    v = validate_answer(a, snap)
    assert v.bad_fact_keys == [] and v.points_without_facts == []
    assert v.answer["puncte"][0]["fapte"] == ["azi.vix"] and v.answer["contradictii"][0]["fapte"] == ["macro.scor"]


def test_sufixul_valoare_fara_cheie_de_baza_ramane_gresit(snap):
    a = good_answer()
    a["puncte"][0]["fapte"] = ["azi.vixx_valoare", "azi.vix_delta", "macro.scor"]
    assert validate_answer(a, snap).bad_fact_keys == [("puncte[0]", "azi.vixx_valoare"), ("puncte[0]", "azi.vix_delta")]


def test_cheia_reala_cu_sufix_nu_se_schimba(snap):
    snap.add_metrics("azi", "Azi", {"VIX valoare": "15,20"})
    a = good_answer()
    a["puncte"][0] = {"tema": "VIX", "text": "VIX la 15,20.", "fapte": ["azi.vix_valoare"]}
    assert validate_answer(a, snap).answer["puncte"][0]["fapte"] == ["azi.vix_valoare"]


def test_numarul_inventat_nu_se_numara_de_doua_ori(snap):
    a = good_answer()
    a["contradictii"][0]["text"] = "Scor 77,7 și VIX 15,20."
    v = validate_answer(a, snap)
    assert [t.text for i in v.number_issues for t in i.tokens] == ["77,7"]
    assert [(i.where, [t.text for t in i.tokens]) for i in v.uncited_issues] == [("contradictii[0].text", ["15,20"])]


# ---------- înregistrarea salvată (H5) și recitirea ei ----------

def test_inregistrarea_se_reciteste(snap):
    a = good_answer()
    v = validate_answer(a, snap)
    rec = build_record(snap, a, v, model="m", wall_s=1.234, total_s=1.1, prompt_tokens=10, output_tokens=5,
                       tokens_per_s=50.0, generated="2026-12-22T17:30:00+02:00")
    back = snapshot_from_json(json.dumps(rec, ensure_ascii=False))
    assert back.to_dict() == snap.to_dict()
    assert (rec["prompt_version"], rec["model"], rec["ceas_s"], rec["generat"]) == (
        PROMPT_VERSION, "m", 1.23, "2026-12-22T17:30:00+02:00")
    assert rec["verificare"] == {"ok": True, "fara_acoperire": [], "necitate": [], "sens_contrazis": []}
    assert snapshot_from_json(snap.to_json()).to_dict() == snap.to_dict()        # și instantaneul simplu


def test_inregistrare_fara_instantaneu_e_respinsa():
    with pytest.raises(ValueError):
        snapshot_from_json('{"model": "m"}')
    with pytest.raises(ValueError):
        snapshot_from_json("[1, 2]")
