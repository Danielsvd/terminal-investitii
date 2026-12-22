"""data/llm_job.py (fir separat, ultima interpretare, salvare) și ui/llm_box.answer_html. Fără rețea, valori sintetice."""
import threading
from datetime import datetime

import pytest

from analytics.llm_market import snapshot_from_json
from analytics.market_snapshot import PageSnapshot
from data.llm_client import LlmConfig, LlmError, LlmResult, PingResult
from data.llm_job import Interpretation, JobBox, interpret_market
from ui.llm_box import answer_html, header_text

CFG = LlmConfig(url="http://x", model="qwen4:test")
NOW = datetime(2026, 12, 22, 17, 30, 5)


@pytest.fixture
def snap():
    s = PageSnapshot(date="22.12.2026")
    s.add_metrics("azi", "Azi", {"VIX": "15,20", "VIX data": "21.12.2026"})
    s.add_headlines(["Dollar weakens <b>again</b> to $5"])
    return s


def answer(rezumat="VIX e la 15,20."):
    return {"rezumat": rezumat, "puncte": [{"tema": "VIX", "text": "VIX 15,20.", "fapte": ["azi.vix"]}],
            "contradictii": [], "de_urmarit": [{"data": "24.12.2026", "eveniment": "PIB"}],
            "cauze": [{"text": "Dolarul se întărește.", "titlu": "Dollar weakens <b>again</b> to $5"}]}


def run(snap, save_dir=None, data=None, ping_ok=True):
    return interpret_market(
        CFG, snap, save_dir, now_fn=lambda: NOW,
        ping_fn=lambda cfg: PingResult(ok=ping_ok, reason=None if ping_ok else "timeout"),
        chat_fn=lambda cfg, system, user, schema, num_ctx: LlmResult(text="", data=data or answer(), model=cfg.model))


def test_interpretare_salvata_si_recitita(snap, tmp_path):
    it = run(snap, tmp_path / "nou")
    files = list((tmp_path / "nou").iterdir())
    assert [f.name for f in files] == ["piata_globala_2026-12-22_173005_qwen4-test.json"]
    assert snapshot_from_json(files[0].read_text(encoding="utf-8")).to_dict() == snap.to_dict()
    assert it.save_error is None and it.generated == NOW


def test_salvarea_esuata_nu_pierde_raspunsul(snap, tmp_path):
    (tmp_path / "f").write_text("x")
    it = run(snap, tmp_path / "f")                  # calea e un fișier, nu un folder
    assert it.save_error and it.verification.answer["rezumat"]


def test_ping_esuat(snap):
    with pytest.raises(LlmError, match="timeout"):
        run(snap, ping_ok=False)


def test_jobbox_o_singura_generare_si_pastrarea_ultimei():
    box, gate = JobBox(), threading.Event()
    assert box.start(lambda: gate.wait(5) and "A") and box.running
    assert box.start(lambda: "B") is False            # a doua cerere în timpul generării nu pornește
    assert box.wait(0.01) is False
    gate.set()
    assert box.wait(5) and box.last == "A" and box.error is None

    def fail():
        raise LlmError("timeout după 180 s")
    box.start(fail)
    box.wait(5)
    assert (box.last, box.error) == ("A", "timeout după 180 s")

    box.start(lambda: 1 / 0)
    box.wait(5)
    assert box.error == "eroare internă (ZeroDivisionError)"
    box.start(lambda: "C")
    box.wait(5)
    assert (box.last, box.error) == ("C", None)


def test_html_titlul_sub_cauza_marcaj_si_escape(snap):
    h = answer_html(run(snap, data=answer("VIX e la 19,9.")))
    assert "<mark>19,9</mark>" in h
    assert "Dolarul se întărește.<br>" in h and "Titlul original: „Dollar weakens &lt;b&gt;again&lt;/b&gt; to &#36;5”" in h
    assert "⚠️ nu e în calendarul paginii" in h and "$" not in h and "\n" not in h


def test_antet(snap):
    it = run(snap)
    assert isinstance(it, Interpretation)
    assert header_text(it) == ("Interpretare LLM · qwen4:test · generat la 22.12 17:30 · date din 21.12 · "
                               "descriptiv, netestat")
