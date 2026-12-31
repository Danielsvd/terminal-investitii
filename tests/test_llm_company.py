"""analytics/llm_company.py și analyze_company: schema, verificarea, salvarea. Fără rețea, valori sintetice."""
import copy
import json
from datetime import datetime

import pytest

from analytics import company_page as cp
from analytics import llm_company as lc
from data.llm_client import LlmConfig, LlmResult, PingResult
from data.llm_job import _company_slots, analyze_company, company_prefix, load_last_analysis, load_last_company

CFG = LlmConfig(url="http://x", model="m:1")


def snapshot(owned=None, sense="neutru"):
    snap = cp.build_company_snapshot({
        "companie": {"Nume": "Exemplu SA", "Preț": "100,00 USD"}, "indicatori": {"P/E": "25,00", "ROE": "18,00%"},
        "reguli": {"Verdict": "NEUTRU", "Sensul": sense}, "brut": {"pe": 25.0, "rf": 0.05},
        "titluri": ["Exemplu beats estimates by 7%"]}, "31.12.2026")
    return snap if owned is None else cp.with_position(snap, {cp.OWNED: owned, "Ponderea în portofoliu": "6,0%"})


def answer(label="de urmărit"):
    return {"pe_scurt": "Companie rentabilă, la un preț care cere creștere.",
            "teme": [{"tema": "Evaluarea", "ce_vedem": "P/E e 25,00.", "ce_inseamna": "Profitul aduce 4,00%, sub titluri.",
                      "ce_ar_infirma": "Profitul crește și în anul următor.", "fapte": ["indicatori.p_e"]}],
            "contradictii": [{"text": "ROE bun, preț mare.", "explicatie": "Prețul cântărește.", "fapte": ["indicatori.roe"]}],
            "scenarii": [{"nume": n, "conditii": "Marja rămâne stabilă.", "consecinte": "Profitul crește lent."}
                         for n in ("de bază", "favorabil", "nefavorabil")],
            "pozitia": "Compania nu dublează nimic.", "cauze": [{"text": "Profit peste estimări cu 7%.",
                                                                 "titlu": "Exemplu beats estimates by 7%"}],
            "de_urmarit": ["Marja netă din raportul următor."],
            "verdict": {"argumente_pro": ["ROE 18,00%."], "argument_contra": "Prețul cere creștere.",
                        "ce_ar_schimba": "O scădere a marjei.", "eticheta": label, "incredere": "medie",
                        "motivare": "Calitatea susține, evaluarea apasă.", "pret": "scump",
                        "moment_intrare": "Trendul nu ajută.", "termen_lung": "Randamentul vine din profit."}}


def test_raspuns_corect():
    c = lc.validate_company(answer(), snapshot("nu"))
    assert c.ok, c.issues
    assert c.answer["verdict"]["eticheta"] == "de urmărit" and c.answer["cauze"] and c.answer["de_urmarit"]


def test_treptele_depind_de_pozitie():
    enum = lambda s: lc.schema_for(s)["properties"]["verdict"]["properties"]["eticheta"]["enum"]
    assert enum(snapshot("da")) == list(lc.OWNED_VERDICTS)
    assert enum(snapshot("nu")) == enum(snapshot()) == list(lc.NEW_VERDICTS)
    c = lc.validate_company(answer("candidat"), snapshot("da"))                 # deținută: „candidat” nu are sens
    assert c.answer["verdict"]["eticheta"] is None and [i.where for i in c.issues] == ["verdict.eticheta"]
    assert "Compania E în portofoliul" in lc.build_user_prompt(snapshot("da")) and "de redus" in lc.build_user_prompt(snapshot("da"))
    assert "Nu se știe" in lc.build_user_prompt(snapshot())


@pytest.mark.parametrize("path, value, kind", [
    (("teme", 0, "ce_inseamna"), "Prețul corect e 137,50.", "numar"), (("pozitia",), "", "lipsa"),
    (("teme", 0, "fapte"), ["indicatori.inventat"], "cheie"), (("cauze", 0, "titlu"), "Alt titlu", "cauza"),
    (("de_urmarit",), "text", "format"), (("verdict", "argument_contra"), "", "lipsa"),
    (("verdict", "ce_ar_schimba"), "P/E sub 25,00.", "prag"), (("verdict",), None, "lipsa"), (("scenarii",), [], "lipsa")])
def test_greselile_sunt_prinse(path, value, kind):
    a = copy.deepcopy(answer())
    obj = a
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = value
    assert kind in {i.kind for i in lc.validate_company(a, snapshot("nu")).issues}


@pytest.mark.parametrize("label, sense, text", [("candidat", "neutru", "mai optimist"), ("de evitat", "pozitiv", "mai prudent"),
                                                ("de urmărit", "neutru", None), ("candidat", None, None)])
def test_diferenta_fata_de_reguli(label, sense, text):
    snap = snapshot("nu", sense)
    gap = lc.rule_gap(lc.validate_company(answer(label), snap), snap)
    assert (gap is None) if text is None else text in gap


def run(snap, folder, symbol="AA"):
    def chat(cfg, system, user, schema, num_ctx, timeout, think=False):
        data = answer("de păstrat") if think else {"texte": json.loads(user)["texte"]}
        return LlmResult(text="", data=data, model=cfg.model, prompt_tokens=10, output_tokens=5)
    return analyze_company(CFG, snap, symbol, folder, ping_fn=lambda c: PingResult(ok=True), chat_fn=chat,
                           now_fn=lambda: datetime(2026, 12, 31, 17, 0))


def test_salvare_si_reluare_pe_simbol(tmp_path):
    it = run(snapshot("da"), tmp_path)
    assert it.verification.ok, it.verification.issues
    files = [f.name for f in tmp_path.glob("*.json")]
    assert files == ["analiza_companie_AA_2026-12-31_170000_m-1.json"]
    rec = json.loads((tmp_path / files[0]).read_text(encoding="utf-8"))
    assert rec["simbol"] == "AA" and rec["verdict"]["eticheta"] == "de păstrat" and rec["prompt_version"] == lc.COMPANY_VERSION
    back = load_last_company(tmp_path, "aa")
    assert back.verification.answer == it.verification.answer and cp.is_owned(back.snapshot) is True
    assert load_last_company(tmp_path, "A") is None and load_last_company(tmp_path, "AAPL") is None
    assert load_last_analysis(tmp_path) is None                                 # analiza pieței nu citește fișierele companiilor


def test_simbolul_in_numele_fisierului():
    assert company_prefix("brk-b") == "analiza_companie_BRK-B" and company_prefix("SNP.RO") == "analiza_companie_SNP.RO"
    assert company_prefix("../x_y") == "analiza_companie_X-Y" and company_prefix("*") == "analiza_companie_X"


def test_textul_rupt_de_ghilimele_se_taie_si_se_semnaleaza():
    rupt = "Calitatea e reală. Marja a crescut. Argumentul „marjă de top față de sector"
    assert lc.whole_sentences(rupt) == "Calitatea e reală. Marja a crescut."
    for bun in ("Un „citat” închis. Gata.", "Fără punct la final", "O singură „propoziție ruptă", 'Mixt „așa" merge.'):
        assert lc.whole_sentences(bun) == bun
    a = answer()
    a["teme"][0]["ce_inseamna"] = rupt
    c = lc.validate_company(a, snapshot("nu"))
    assert [(i.where, i.kind) for i in c.issues] == [("teme[0].ce_inseamna", "trunchiat")] and "întrerupte" in c.badge()
    assert c.answer["teme"][0]["ce_inseamna"].endswith("a crescut.") and a["teme"][0]["ce_inseamna"] == rupt


@pytest.mark.parametrize("text, n", [("Prețul câștigului e 25,00.", 1), ("Prețul/câștig anticipat e mare.", 1), ("Prețul cere creșterea câștigului.", 0), ("Revenirea multiplicatorului.", 1),
                                     ("P/E e 25,00.", 0)])
def test_termenii_inventati(text, n):
    a = answer()
    a["pozitia"] = text
    assert lc.validate_company(a, snapshot("nu")).count("limba") == n


def test_criteriile_se_cer_doar_cand_exista():
    snap = cp.build_company_snapshot({"companie": {"Nume": "X"}, "criterii": [{"Criteriu": "P/E", "Prag": "≤ 15", "Valoare": "25,0",
                                                                                "Îndeplinit": "nu"}]}, "31.12.2026")
    assert "criterii" in [i.where for i in lc.validate_company(answer(), snap).issues if i.kind == "lipsa"]


def test_corectura_atinge_toate_textele():
    a = answer()
    texts = [o[k] for o, k in _company_slots(a)]
    assert "Marja netă din raportul următor." in texts and "Trendul nu ajută." in texts and "ROE 18,00%." in texts
    assert "Exemplu beats estimates by 7%" not in texts and "de urmărit" not in texts
    assert _company_slots({"teme": "x", "verdict": None, "de_urmarit": "y"}) == []


def test_o_singura_analiza_odata(tmp_path):
    from data import llm_job
    from data.llm_client import LlmError
    with llm_job._MODEL_BUSY:
        with pytest.raises(LlmError, match="altă analiză"):
            run(snapshot("nu"), tmp_path)
    assert run(snapshot("da"), tmp_path).verification.ok                         # după eliberare merge din nou
    assert not llm_job._MODEL_BUSY.locked()
