"""Evaluarea modelelor LLM (Etapa 6, Faza 4). Doar valori sintetice; fără rețea externă (server HTTP local)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from analytics import llm_eval as ev
from analytics.market_snapshot import PageSnapshot
from tools import llm_eval as tool

HY = "Spread high yield"


def snap(session="18.12.2026", m1="-0,20 pp", m3="+0,90 pp", hy_effect="nefavorabil"):
    s = PageSnapshot(date="19.12.2026")
    s.add_metrics("piete", "Piețe", {"S&P 500 Data": session, "S&P 500 Trend": "2/3"})
    s.add_metrics("stres", "Stres", {HY: "3,50 pp", f"{HY} Δ o lună": m1})
    s.add_table("directia", "Direcția", [
        {"Indicator": HY, "Valoare": "3,50 pp", "Δ 3 luni": m3, "Efect": hy_effect},
        {"Indicator": "Rata șomajului", "Valoare": "4,0%", "Δ 3 luni": "-0,7 pp", "Efect": "favorabil"},
        {"Indicator": "Core PCE", "Valoare": "2,9%", "Δ 3 luni": "+0,33 pp", "Efect": "—"}],
        ["Indicator"], ["Valoare", "Δ 3 luni", "Efect"])
    return s


def answer(text, facts=("stres.spread_high_yield",)):
    return {"rezumat": "", "puncte": [{"tema": "Credit", "text": text, "fapte": list(facts)}],
            "contradictii": [], "de_urmarit": [], "cauze": []}


def test_chei_folosite_exista_in_instantaneu():
    facts = snap().facts()
    assert {ev.SESSION_KEY, ev.HY_1M, ev.HY_3M} <= set(facts)


@pytest.mark.parametrize("text,shown,expected", [
    ("a crescut cu 0,90 pp", "+0,90 pp", True),
    ("a crescut cu 0,9 pp", "+0,90 pp", False),        # alte zecimale: nu e copiat din pagină
    ("VIX 17,40", "-17", False),
    ("cereri −17 mii", "-17", True),
    ("fără cifre", "+0,90 pp", False),
    ("0,90", None, False),
])
def test_cites(text, shown, expected):
    assert ev.cites(text, shown) is expected


def test_semnale_doar_randurile_colorate():
    assert ev.colored_signals(snap()) == {"spread_high_yield": "+0,90 pp", "rata_somajului": "-0,7 pp"}


@pytest.mark.parametrize("text,expected", [
    ("spread 3,50 pp, +0,90 pp pe 3 luni", ev.HY_CITED),
    ("spread 3,50 pp, -0,20 pp pe o lună", ev.HY_PARTIAL),
    ("spread 3,50 pp", ev.HY_OMITTED),
])
def test_hy_status(text, expected):
    assert ev.hy_status(snap(), text) == expected


def test_hy_status_nu_se_aplica():
    assert ev.hy_status(snap(m1="+0,20 pp"), "x") is None     # același sens
    assert ev.hy_status(snap(m1="N/A"), "x") is None          # dată lipsă, nu 0


def test_summarize_sedinte_si_totaluri():
    a, b = snap(), snap("21.12.2026")
    runs = [
        ev.Run("1", "m", a, answer("spread 3,50 pp, -0,20 pp pe o lună"), gen_s=10.0, ram_gb=20.0),
        ev.Run("2", "m", a, answer("spread 9,99 pp", ["stres.nu_exista"]), gen_s=30.0, ram_gb=24.0),
        ev.Run("3", "m", b, None, error="răspuns JSON invalid"),
    ]
    s = ev.summarize(runs)
    assert (s["raspunsuri"], s["sedinte"], s["valide"], s["format_ok"]) == (3, 2, 2, 2)
    assert (s["numere_fara_acoperire"], s["cu_numere_fara_acoperire"]) == (1, 1)
    assert (s["chei_inexistente"], s["puncte_fara_fapte"]) == (1, 1)
    assert dict(s["hy"]) == {ev.HY_PARTIAL: 1, ev.HY_OMITTED: 1}
    assert s["semnale"]["spread_high_yield"] == (0, 2)
    assert s["gen_s"] == 20.0 and s["ram_gb"] == 24.0 and s["tokens_per_s"] is None
    text = ev.report([s], "Test")
    assert "Eșantion mic: ședințe distincte 2 din 20. Fără verdict." in text
    assert "| Viteză mediană | N/A |" in text and "răspuns JSON invalid" in text


def test_report_fara_avertisment_la_20_de_sedinte():
    runs = [ev.Run(str(i), "m", snap(f"{i:02d}.12.2026"), answer("spread 3,50 pp")) for i in range(1, 21)]
    assert "Eșantion mic" not in ev.report([ev.summarize(runs)], "T")


# ---------- unealta, cu un Ollama imitat ----------

class FakeOllama:
    def __init__(self):
        self.calls, self.contents, self.status = [], [], 200
        outer = self

        class H(BaseHTTPRequestHandler):
            def _send(self, payload, status=200):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send({"models": [{"name": "a:1"}, {"name": "b:1"}]})
                else:
                    self._send({"models": [{"name": "a:1", "size": 24_000_000_000}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.calls.append((self.path, body["model"], body.get("keep_alive")))
                if self.path == "/api/generate":
                    self._send({"done": True})
                elif outer.status != 200:
                    self._send({"error": "stricat"}, outer.status)
                else:
                    content = outer.contents.pop(0) if outer.contents else json.dumps(answer("spread 3,50 pp"))
                    self._send({"model": body["model"], "message": {"content": content},
                                "total_duration": 12e9, "load_duration": 2e9, "eval_count": 100,
                                "eval_duration": 5e9, "prompt_eval_count": 50})

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def chats(self):
        return [m for p, m, _ in self.calls if p == "/api/chat"]


@pytest.fixture
def ollama():
    f = FakeOllama()
    yield f
    f.server.shutdown()
    f.server.server_close()


@pytest.fixture
def folder(tmp_path, monkeypatch, ollama):
    monkeypatch.setenv("LLM_URL", ollama.url)
    monkeypatch.setenv("LLM_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    for day in ("17", "18"):
        rec = {"model": "a:1", "prompt_version": "p", "raspuns_brut": answer("spread 3,50 pp"),
               "instantaneu": snap(f"{day}.12.2026").to_dict()}
        (tmp_path / f"piata_globala_2026-12-{day}_100000_a.json").write_text(json.dumps(rec), encoding="utf-8")
    (tmp_path / "v4_proba.json").write_text("{}", encoding="utf-8")       # probele sintetice nu intră
    return tmp_path


def run(*args):
    return tool.main(["--secrets", "/nu/exista", "--modele", "a:1,b:1", *args])


def test_rulare_reluare_si_instantanee_neatinse(folder, ollama, capsys):
    before = {p.name: p.read_bytes() for p in folder.glob("*.json")}
    assert run() == 0
    assert ollama.chats() == ["a:1", "a:1", "b:1", "b:1"]                  # un model pe rând
    assert [c for c in ollama.calls if c[0] == "/api/generate"] == [
        ("/api/generate", "a:1", 0), ("/api/generate", "b:1", 0)]
    out = capsys.readouterr().out
    assert "| Timp median, fără încărcare | 10,0 s | 10,0 s |" in out
    assert "| Memorie raportată de Ollama (maxim) | 24,0 GB | N/A |" in out
    assert {p.name: p.read_bytes() for p in folder.glob("*.json")} == before
    n = len(ollama.calls)
    assert run() == 0 and len(ollama.calls) == n                           # nimic de refăcut
    assert run("--refa") == 0 and len(ollama.chats()) == 8


def test_raport_fara_model(folder, ollama):
    assert run("--raport") == 0
    assert ollama.calls == [] and "2 / 2" in (folder / "evaluare" / "raport.md").read_text(encoding="utf-8")


def test_json_invalid_se_numara_iar_http_opreste(folder, ollama, capsys):
    ollama.contents = ["nu e json"]
    assert run() == 0
    assert "| Răspunsuri JSON valide | 1 din 2 | 2 din 2 |" in capsys.readouterr().out
    ollama.status = 500
    saved = len(list((folder / "evaluare").glob("*.json")))
    assert run("--refa") == 3
    assert len(list((folder / "evaluare").glob("*.json"))) == saved


def test_model_neinstalat(folder, ollama):
    assert tool.main(["--secrets", "/nu/exista", "--modele", "a:1,lipsa:1"]) == 2
    assert ollama.chats() == []


def test_note(folder, capsys):
    first = "piata_globala_2026-12-17_100000_a.json"
    assert run("--nota", "2", "--fisier", first) == 0
    assert run("--nota", "4", "--fisier", first, "--comentariu", "mai bine, „clar”") == 0
    assert run("--nota", "5") == 0
    notes = tool.read_notes(folder / "evaluare" / "note.csv")
    assert notes == {first: (4, "mai bine, „clar”"), "piata_globala_2026-12-18_100000_a.json": (5, "")}
    assert "2 din 2 interpretări (criteriul Fazei 3: 10) · media 4,5" in capsys.readouterr().out
    assert run("--nota", "3", "--fisier", "altul.json") == 1
    with pytest.raises(SystemExit):
        run("--nota", "6")


def test_fara_configurare(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.delenv("LLM_SNAPSHOT_DIR", raising=False)
    assert run() == 1
    assert run("--folder", str(tmp_path)) == 1
