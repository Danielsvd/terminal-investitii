"""data/llm_client.py: configurarea (cheile lipsă → oprit), payload-ul, ping, chat și erorile pe tip.
Fără rețea: sesiunea HTTP e înlocuită cu una falsă. Valori sintetice."""
import json

import pytest
import requests

from data.llm_client import (
    LlmConfig, LlmError, build_payload, chat, config_from_mapping, load_config, model_matches,
    parse_json_answer, ping,
)

CFG = LlmConfig(url="http://127.0.0.1:11434", model="qwen-test:27b")
SCHEMA = {"type": "object", "properties": {"rezumat": {"type": "string"}}, "required": ["rezumat"]}


class FakeResp:
    def __init__(self, status=200, payload=None, is_json=True):
        self.status_code = status
        self._payload = payload
        self._json = is_json

    def json(self):
        if not self._json:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    def __init__(self, item):
        self.item = item
        self.calls = []

    def _answer(self):
        if isinstance(self.item, Exception):
            raise self.item
        return self.item

    def get(self, url, timeout=None):
        self.calls.append(("GET", url, None, timeout))
        return self._answer()

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json, timeout))
        return self._answer()


def ollama_body(content, **extra):
    body = {"model": "qwen-test:27b", "message": {"role": "assistant", "content": content}, "done": True,
            "total_duration": 12_500_000_000, "prompt_eval_count": 800, "eval_count": 100,
            "eval_duration": 4_000_000_000}
    body.update(extra)
    return body


# ---------- configurare ----------

def test_config_ambele_chei():
    cfg = config_from_mapping({"LLM_URL": " http://127.0.0.1:11434/ ", "LLM_MODEL": " m:1 "})
    assert cfg == LlmConfig(url="http://127.0.0.1:11434", model="m:1")


@pytest.mark.parametrize("mapping", [None, {}, {"LLM_URL": "http://x"}, {"LLM_MODEL": "m"},
                                     {"LLM_URL": "", "LLM_MODEL": "m"}, {"LLM_URL": "http://x", "LLM_MODEL": " "}])
def test_config_lipsa_inseamna_oprit(mapping):
    assert config_from_mapping(mapping) is None


def test_load_config_mediul_are_prioritate(tmp_path):
    p = tmp_path / "secrets.toml"
    p.write_text('LLM_URL = "http://din-fisier:11434"\nLLM_MODEL = "f"\n', encoding="utf-8")
    env = {"LLM_URL": "http://din-mediu:11434", "LLM_MODEL": "e"}
    assert load_config(p, environ=env) == LlmConfig("http://din-mediu:11434", "e")
    assert load_config(p, environ={}) == LlmConfig("http://din-fisier:11434", "f")
    # o singură cheie în mediu nu se amestecă cu fișierul: se folosește fișierul întreg
    assert load_config(p, environ={"LLM_MODEL": "e"}) == LlmConfig("http://din-fisier:11434", "f")


def test_load_config_fisier_lipsa_sau_invalid(tmp_path):
    assert load_config(tmp_path / "nu-exista.toml", environ={}) is None
    bad = tmp_path / "bad.toml"
    bad.write_text("LLM_URL = = ", encoding="utf-8")
    assert load_config(bad, environ={}) is None
    fara = tmp_path / "fara.toml"
    fara.write_text('FRED_API_KEY = "x"\n', encoding="utf-8")
    assert load_config(fara, environ={}) is None
    assert load_config(None, environ={}) is None


# ---------- payload ----------

def test_payload_think_si_optiuni():
    p = build_payload(CFG, "sistem", "utilizator", schema=SCHEMA, num_ctx=8192, temperature=0.2, keep_alive="5m")
    assert p["think"] is False and p["stream"] is False          # la rădăcină, nu în options
    assert "think" not in p["options"]
    assert p["options"] == {"temperature": 0.2, "repeat_penalty": 1.0, "num_ctx": 8192}
    assert p["format"] == SCHEMA
    assert p["keep_alive"] == "5m"
    assert p["messages"] == [{"role": "system", "content": "sistem"}, {"role": "user", "content": "utilizator"}]


def test_payload_fara_schema_si_fara_sistem():
    p = build_payload(CFG, "", "u")
    assert "format" not in p
    assert p["messages"] == [{"role": "user", "content": "u"}]


# ---------- ping ----------

def test_ping_model_instalat():
    s = FakeSession(FakeResp(payload={"models": [{"name": "bge-m3:latest"}, {"name": "qwen-test:27b"}]}))
    r = ping(CFG, session=s)
    assert r.ok and r.model_installed and r.reason is None
    assert r.models == ("bge-m3:latest", "qwen-test:27b")
    assert s.calls[0][1] == "http://127.0.0.1:11434/api/tags" and s.calls[0][3] == 2.0


def test_ping_model_lipsa():
    r = ping(CFG, session=FakeSession(FakeResp(payload={"models": [{"name": "altul:1"}]})))
    assert not r.ok and not r.model_installed and "nu e instalat" in r.reason


def test_model_matches_latest():
    assert model_matches("qwen:latest", "qwen")
    assert not model_matches("qwen:latest", "qwen:27b")
    assert model_matches("qwen:27b", "qwen:27b")


@pytest.mark.parametrize("item, reason", [
    (requests.Timeout(), "timeout"),
    (requests.ConnectionError(), "conexiune (ConnectionError)"),
    (FakeResp(status=500, payload={"error": "boom"}), "HTTP 500: boom"),
    (FakeResp(payload=None, is_json=False), "răspuns /api/tags invalid"),
])
def test_ping_erori_fara_exceptii(item, reason):
    r = ping(CFG, session=FakeSession(item))
    assert not r.ok and r.reason == reason


def test_ping_neconfigurat():
    assert ping(None).reason == "LLM neconfigurat"


# ---------- chat ----------

def test_chat_json_valid_si_timpi():
    s = FakeSession(FakeResp(payload=ollama_body(json.dumps({"rezumat": "VIX 15,2."}))))
    r = chat(CFG, "sist", "user", schema=SCHEMA, timeout=60, session=s)
    assert r.data == {"rezumat": "VIX 15,2."}
    assert r.total_s == pytest.approx(12.5)
    assert r.prompt_tokens == 800 and r.output_tokens == 100
    assert r.tokens_per_s == pytest.approx(25.0)
    method, url, payload, timeout = s.calls[0]
    assert method == "POST" and url == "http://127.0.0.1:11434/api/chat"
    assert timeout == (5.0, 60)
    assert payload["format"] == SCHEMA


def test_chat_fara_schema_text_liber():
    r = chat(CFG, "", "u", session=FakeSession(FakeResp(payload=ollama_body("Text liber"))))
    assert r.text == "Text liber" and r.data is None


def test_chat_timpi_lipsa_raman_none():
    body = {"model": "m", "message": {"content": "ok"}}
    r = chat(CFG, "", "u", session=FakeSession(FakeResp(payload=body)))
    assert r.total_s is None and r.output_tokens is None and r.tokens_per_s is None


@pytest.mark.parametrize("item, msg", [
    (requests.Timeout(), "timeout după 30 s"),
    (requests.ConnectionError(), "conexiune (ConnectionError)"),
    (FakeResp(status=404, payload={"error": "model 'x' not found"}), "HTTP 404: model 'x' not found"),
    (FakeResp(status=500, payload=None, is_json=False), "HTTP 500"),
    (FakeResp(payload=None, is_json=False), "răspuns Ollama invalid (nu e JSON)"),
    (FakeResp(payload=ollama_body("   ")), "răspuns gol"),
    (FakeResp(payload={"model": "m"}), "răspuns gol"),
    (FakeResp(payload=ollama_body("nu e json")), "răspuns JSON invalid"),
    (FakeResp(payload=ollama_body("```json\n{\"rezumat\": \"x\"}\n```")), "răspuns JSON invalid"),
    (FakeResp(payload=ollama_body("[1, 2]")), "răspuns JSON invalid (nu e obiect)"),
    (FakeResp(payload=ollama_body("{\"altceva\": 1}")), "răspuns JSON fără cheile: rezumat"),
])
def test_chat_erori_devin_llmerror(item, msg):
    with pytest.raises(LlmError) as exc:
        chat(CFG, "", "u", schema=SCHEMA, timeout=30, session=FakeSession(item))
    assert str(exc.value) == msg


def test_chat_neconfigurat():
    with pytest.raises(LlmError, match="neconfigurat"):
        chat(None, "", "u")


def test_parse_json_answer_fara_required():
    assert parse_json_answer('{"a": 1}', {"type": "object"}) == {"a": 1}
