"""analytics/llm_analysis.py (schema, verificarea analizei și a verdictului) și tools/llm_compara.py. Valori sintetice."""
import copy
import json

import pytest

import tools.llm_compara as tool
from analytics.llm_analysis import SCHEMA, SYSTEM_PROMPT, build_user_prompt, prepare, to_markdown, validate_analysis
from analytics.market_snapshot import PageSnapshot
from data.llm_client import LlmError, LlmResult, PingResult, build_payload, LlmConfig
from tools.llm_market_run import example_snapshot


@pytest.fixture
def snap():
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("azi", "Azi", {"VIX": "15,20", "VIX stare": "normal"})
    s.add_metrics("stres", "Stres", {"Spread high yield": "3,50 pp", "Spread high yield percentila în ~3 ani": "91%"})
    s.add_table("piete", "Piețe", [{"Piață": "S&P 500", "Trend": "0/3", "Data": "18.12.2026"}], ["Piață"], ["Trend", "Data"])
    s.add_calendar([{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}])
    s.add_headlines(["Oil slides 5% for third week"])
    return prepare(s)


def good():
    return {
        "pe_scurt": "Corecție ordonată.", "regim": "VIX la 15,20 nu arată panică.",
        "teme": [{"tema": "Credit", "ce_vedem": "Spread-ul e 3,50 pp, percentila 91% în ultimii ~3 ani.",
                  "ce_inseamna": "Prudență, nu stres.", "ce_ar_infirma": "O lărgire rapidă.", "fapte": ["stres.spread_high_yield"]}],
        "contradictii": [{"text": "Trend 0/3, VIX normal.", "explicatie": "Vânzări fără panică.", "fapte": ["azi.vix"]}],
        "scenarii": [{"nume": n, "conditii": "c", "consecinte": "d"} for n in ("de bază", "favorabil", "nefavorabil")],
        "consecinte": [{"activ": "Acțiuni SUA", "text": "Sub presiune."}],
        "cauze": [{"text": "Petrolul a scăzut cu 5%.", "titlu": "T1 = Oil slides 5% for third week"}],
        "de_urmarit": [{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}],
        "verdict": {"argumente_pro": ["VIX normal."], "argument_contra": "Trend slab.", "ce_ar_schimba": "Trend peste 200.",
                    "postura": "Echilibrat", "incredere": "medie", "motivare": "Semnale amestecate.",
                    "pret": "scump", "termen_lung": "Banii noi intră treptat."},
    }


def kinds(data, snap):
    return [(i.where, i.kind) for i in validate_analysis(data, snap).issues]


def test_raspuns_corect(snap):
    c = validate_analysis(good(), snap)
    assert c.ok, c.issues
    assert c.badge().startswith("✅") and c.answer["verdict"]["postura"] == "echilibrat"
    assert c.answer["cauze"][0]["titlu"] == "Oil slides 5% for third week"
    md = to_markdown(c)
    assert "Verdict: ECHILIBRAT, încredere medie" in md and "descriptiv, netestat" in md


@pytest.mark.parametrize("path, value, expected", [
    (("teme", 0, "ce_inseamna"), "Va urca la 7.900.", ("teme[0].ce_inseamna", "numar")),
    (("verdict", "motivare"), "Probabilitate 65%.", ("verdict.motivare", "numar")),
    (("verdict", "argumente_pro"), ["VIX 17,1."], ("verdict.argumente_pro[0]", "numar")),
    (("scenarii", 1, "consecinte"), "Indicele la 8.000.", ("scenarii[1].consecinte", "numar")),
    (("teme", 0, "ce_vedem"), "Spread-ul e la percentila 91%, deci stres.", ("teme[0].ce_vedem", "percentila")),
    (("teme", 0, "ce_ar_infirma"), "stres.spread_high_yield crește.", ("teme[0].ce_ar_infirma", "cheie_text")),
    (("teme", 0, "ce_ar_infirma"), "", ("teme[0].ce_ar_infirma", "lipsa")),
    (("verdict", "argument_contra"), " ", ("verdict.argument_contra", "lipsa")),
    (("teme", 0, "ce_inseamna"), "Nu folosesc这部分 ca dovadă.", ("teme[0].ce_inseamna", "limba")),
    (("verdict", "termen_lung"), "Material de judgment.", ("verdict.termen_lung", "limba")),
    (("verdict", "pret"), "mic", ("verdict.pret", "format")),
    (("verdict", "postura"), "cumpără", ("verdict.postura", "format")),
    (("de_urmarit", 0, "data"), "24.12.2026", ("de_urmarit[0]", "calendar")),
    (("cauze", 0, "titlu"), "Oil falls", ("cauze[0]", "cauza")),
    (("teme",), "text", ("teme", "format")),
    (("verdict",), None, ("verdict", "lipsa")),
])
def test_problemele_sunt_semnalate(snap, path, value, expected):
    data = copy.deepcopy(good())
    obj = data
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value
    assert expected in kinds(data, snap)


def test_cheile(snap):
    data = good()
    data["teme"][0]["fapte"] = ["stres.nu_exista"]
    assert kinds(data, snap) == [("teme[0]", "cheie"), ("teme[0]", "fara_fapte")]
    data["teme"][0]["fapte"] = ["stres.spread_high_yield_valoare"]                # sufixul în plus, ca la textul scurt
    assert kinds(data, snap) == []
    data["teme"][0]["fapte"] = ["azi.vix"] * 7
    assert kinds(data, snap) == [("teme[0]", "prea_multe")]


@pytest.fixture
def broad():
    """RSP înaintea SPY, IWM în urmă: situația din 30.12.2026, cu valori sintetice."""
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("azi", "Azi", {"VIX": "15,20"})
    s.add_metrics("stres", "Stres", {"Spread high yield": "3,50 pp", "Spread high yield percentila în ~3 ani": "91%"})
    s.add_table("latime", "Lățime", [{"Pereche": "RSP / SPY", "Diferență 3 luni": "+7,0 pp", "Diferență 12 luni": "+5,0 pp"},
                                     {"Pereche": "IWM / SPY", "Diferență 3 luni": "-1,0 pp", "Diferență 12 luni": "-0,5 pp"}],
                ["Pereche"], ["Diferență 3 luni", "Diferență 12 luni"])
    s.add_calendar([{"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}])
    s.add_headlines(["Oil slides 5% for third week"])
    return prepare(s)


def test_ipotezele_nu_sunt_contradictii(broad):
    data = good()
    data["teme"][0]["ce_ar_infirma"] = "Dacă RSP ar rămâne în urma SPY."
    data["scenarii"][1]["conditii"] = "IWM depășește SPY pe 3 luni."
    data["contradictii"][0]["text"] = "VIX normal."
    assert kinds(data, broad) == []
    data["teme"][0]["ce_inseamna"] = "RSP a rămas în urma SPY."                    # afirmație despre azi: se verifică
    assert ("teme[0].ce_inseamna", "sens") in kinds(data, broad)


@pytest.mark.parametrize("text, wrong", [
    ("Participarea e îngustă.", True), ("Trend slab și participare îngustă.", True), ("Participarea nu e îngustă.", False),
    ("Nu e o piață îngustă.", False), ("Spread-ul s-a îngustat.", False)])
def test_participare_ingusta_cand_rsp_e_inainte(broad, text, wrong):
    data = good()
    data["contradictii"][0]["text"] = "VIX normal."
    data["teme"][0]["ce_inseamna"] = text
    assert (("teme[0].ce_inseamna", "sens") in kinds(data, broad)) is wrong


@pytest.mark.parametrize("tail", ["Ce ar infirma: RSP care trece în urma SPY.", "Ceea ar infirma citirea: RSP în urma SPY.",
                                  "Ar infirma: RSP care trece în urma SPY.", "Ar infirma concluzia o cădere a RSP sub SPY."])
def test_infirmarea_repetata_se_scoate(broad, tail):
    data = good()
    data["contradictii"][0]["text"] = "VIX normal."
    data["teme"][0]["ce_inseamna"] = f"Prudență, nu stres. {tail}"                 # cazul din proba 30.12: alarmă falsă
    c = validate_analysis(data, broad)
    assert c.ok and c.answer["teme"][0]["ce_inseamna"] == "Prudență, nu stres."


def test_infirmarea_din_mijlocul_frazei_ramane_si_plusul_lipit_dispare(broad):
    data = good()
    data["contradictii"][0]["text"] = "VIX normal."
    data["teme"][0]["ce_inseamna"] = "Nimic nu ar infirma direcția. RSP a+bătut SPY cu +7,0 pp."
    c = validate_analysis(data, broad)
    assert c.ok and c.answer["teme"][0]["ce_inseamna"] == "Nimic nu ar infirma direcția. RSP a bătut SPY cu +7,0 pp."


@pytest.mark.parametrize("text, wrong", [
    ("Spread-ul coboară sub 3,50 pp.", True), ("VIX trece peste 15,20.", True), ("VIX peste 20 sau VIX/VIX3M peste 1.", False),
    ("Regula Sahm peste pragul de 0,50 pp.", False), ("Spread-ul, azi 3,50 pp, se lărgește pe 3 luni.", False)])
def test_valoarea_de_azi_nu_e_prag(snap, text, wrong):
    data = good()
    data["verdict"]["ce_ar_schimba"] = text
    assert (("verdict.ce_ar_schimba", "prag") in kinds(data, snap)) is wrong, kinds(data, snap)


def test_percentila_perioada_o_data_in_camp(snap):
    data = good()
    data["teme"][0]["ce_vedem"] = "Percentila 91% în ultimii ~3 ani. Percentila 91% rămâne sus."
    data["verdict"]["motivare"] = "Creditul e scump în percentile."                # fără cifră: nimic de datat
    assert kinds(data, snap) == []


def test_scenariu_lipsa_si_raspuns_gol(snap):
    data = good()
    data["scenarii"].pop()
    assert ("scenarii", "lipsa") in kinds(data, snap)
    c = validate_analysis({}, snap)                                               # nu crapă
    assert not c.ok and c.answer["verdict"] is None and to_markdown(c)


def test_promptul(snap):
    user = build_user_prompt(snap)
    assert "relatii." in user or "Titluri de știri" in user
    assert list(SCHEMA["properties"])[-1] == "verdict"                            # verdictul se scrie ultimul
    for part in ("CADRU DE INTERPRETARE", "ținte de preț", "„Relații calculate”", "argument contra", "NU îi repeți tabelele"):
        assert part in SYSTEM_PROMPT
    # ~2,38 caractere / token (măsurat 22.12): 30.000 de caractere ≈ 12.600 tokeni; rămân ~20.000 din num_ctx
    assert len(SYSTEM_PROMPT) + len(build_user_prompt(prepare(example_snapshot()))) < 30000


def test_think_in_payload():
    cfg = LlmConfig("http://x", "m")
    assert build_payload(cfg, "", "u")["think"] is False and build_payload(cfg, "", "u", think=True)["think"] is True


# ---------- unealta de comparație ----------

@pytest.fixture
def folder(tmp_path, monkeypatch, snap):
    monkeypatch.setenv("LLM_URL", "http://x")
    monkeypatch.setenv("LLM_MODEL", "m:1")
    monkeypatch.setenv("LLM_SNAPSHOT_DIR", str(tmp_path))
    for stamp, day in (("2026-12-17_100000", "17"), ("2026-12-18_100000", "18"), ("2026-12-18_170000", "18")):
        d = snap.to_dict()
        d["sectiuni"] = {**d["sectiuni"], "piete": {"titlu": "P", "valori": {"s_p_500_data": f"{day}.12.2026"}}}
        (tmp_path / f"piata_globala_{stamp}_m.json").write_text(json.dumps({"instantaneu": d}), encoding="utf-8")
    monkeypatch.setattr(tool, "ping", lambda cfg: PingResult(ok=True))
    monkeypatch.setattr(tool, "unload", lambda *a: None)
    monkeypatch.setattr(tool, "loaded_gb", lambda *a: 24.0)
    return tmp_path


def fake_chat(calls, fail=None):
    def chat(cfg, system, user, schema, num_ctx, timeout, think):
        calls.append((num_ctx, think))
        if fail:
            raise LlmError(fail)
        data = good() if "verdict" in schema["properties"] else {
            "rezumat": "VIX 15,20.", "puncte": [], "contradictii": [], "de_urmarit": [], "cauze": []}
        return LlmResult(text="", data=data, model=cfg.model, raw={"message": {"thinking": "abc" if think else ""}})
    return chat


def test_compara_variante_reluare_si_raport(folder, monkeypatch, capsys):
    calls, before = [], {p.name: p.read_bytes() for p in folder.glob("*.json")}
    monkeypatch.setattr(tool, "chat", fake_chat(calls))
    args = ["--secrets", "/nu/exista"]
    assert tool.main(args) == 0
    assert calls == [(16384, False), (65536, False), (65536, True)] * 2           # 2 ședințe distincte × 3 variante
    names = sorted(p.name for p in (folder / "evaluare" / "comparatie").glob("*.json"))
    assert len(names) == 6 and not any("2026-12-18_100000" in n for n in names)   # doar ultimul fișier al ședinței
    text = (folder / "evaluare" / "comparatie" / "raport.md").read_text(encoding="utf-8")
    assert "Verdict: ECHILIBRAT" in text and "nou-gandire" in capsys.readouterr().out
    assert tool.main(args) == 0 and len(calls) == 6                               # reluare: nimic de făcut
    assert {p.name: p.read_bytes() for p in folder.glob("*.json")} == before


def test_compara_esecuri(folder, monkeypatch, capsys):
    monkeypatch.setattr(tool, "chat", fake_chat([], fail="răspuns gol"))          # vina modelului: se notează
    assert tool.main(["--secrets", "/nu/exista", "--sedinte", "1"]) == 0
    assert "fără răspuns valid: răspuns gol" in capsys.readouterr().out
    monkeypatch.setattr(tool, "chat", fake_chat([], fail="conexiune (ConnectionError)"))
    assert tool.main(["--secrets", "/nu/exista", "--refa"]) == 3


def test_proba_verdictului(folder, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(tool, "chat", fake_chat(calls))
    assert tool.main(["--secrets", "/nu/exista", "--proba-verdict"]) == 0
    assert calls == [(65536, True)] * 2
    assert (folder / "evaluare" / "comparatie" / "raport_verdict.md").exists()
    crisis, boom = (prepare(s).facts() for _, s in tool.probe_sources())
    assert crisis["relatii.semne_de_stres_financiar"].startswith("4 din 4")
    assert boom["relatii.semne_de_stres_financiar"].startswith("0 din 4")
    assert "mai ieftine" in crisis["relatii.s_p_500_fata_de_titlurile_de_stat"]
    assert "mai scumpe" in boom["relatii.s_p_500_fata_de_titlurile_de_stat"]


def test_variante_si_contextul_depasit(folder, monkeypatch):
    calls = []
    monkeypatch.setattr(tool, "chat", fake_chat(calls))
    assert tool.main(["--secrets", "/nu/exista", "--variante", "nou-gandire", "--sedinte", "1"]) == 0
    assert calls == [(65536, True)]
    with pytest.raises(SystemExit):
        tool.main(["--variante", "altceva"])
    # cazul real din 30.12.2026: 11.527 + 25.103 = 36.630 > 32.768
    assert "36630 din 32768" in tool.context_note({"tokeni_intrare": 11527, "tokeni_iesire": 25103, "num_ctx": 32768})
    assert tool.context_note({"tokeni_intrare": 11527, "tokeni_iesire": 25103, "num_ctx": 65536}) == ""
