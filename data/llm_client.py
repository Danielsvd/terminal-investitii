"""Clientul pentru modelul local (Ollama, `/api/tags` și `/api/chat`). Fără `st.*`. Etapa 6, Faza 2.

Planul: `claude/plan_etapa6_llm_2026-12-18.md`; detaliile: `claude/propunere_llm_local_2026-12-18.md` §3.1.

Reguli:
- Funcțiile LLM sunt pornite doar dacă există ambele chei, `LLM_URL` și `LLM_MODEL` (mediu sau `secrets.toml`).
  Lipsa e intenționată pe server și pe test1: `load_config` întoarce None, fără niciun mesaj.
- Apel prin `requests` (deja în `requirements.txt`). `think` (implicit false) și `stream: false` la rădăcina payload-ului;
  `repeat_penalty` 1,0 explicit (implicitul Ollama, 1,1, strică textele cu termeni repetați).
- Schema JSON se trimite în `format`, dar se validează și în Python: nu e verificat că modelele MLX din Ollama
  respectă `format`. Un răspuns invalid se respinge (`LlmError`), nu se „repară”.
- Erorile se prind pe tip (`requests.RequestException`, `ValueError`) și devin `LlmError` cu un motiv scurt.
- Fără reîncercare: o cerere poate dura zeci de secunde, iar o reîncercare automată ar dubla așteptarea.
"""
import json
import logging
import os
import tomllib
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)

PING_TIMEOUT_S = 2.0
CONNECT_TIMEOUT_S = 5.0
CHAT_TIMEOUT_S = 180.0
DEFAULT_NUM_CTX = 16384
DEFAULT_TEMPERATURE = 0.1
DEFAULT_KEEP_ALIVE = "10m"
_MAX_REASON = 200


class LlmError(Exception):
    """Cererea către model a eșuat. Mesajul e un motiv scurt, afișabil."""


@dataclass(frozen=True)
class LlmConfig:
    url: str
    model: str


@dataclass(frozen=True)
class PingResult:
    ok: bool
    models: tuple = ()
    model_installed: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class LlmResult:
    text: str
    data: dict | None
    model: str
    total_s: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    tokens_per_s: float | None = None
    raw: dict = field(default_factory=dict, repr=False)


def config_from_mapping(mapping):
    """`LlmConfig` din orice mapare (`st.secrets`, dicționar). Oricare cheie lipsă sau goală → None."""
    if mapping is None:
        return None
    try:
        url = str(mapping.get("LLM_URL") or "").strip().rstrip("/")
        model = str(mapping.get("LLM_MODEL") or "").strip()
    except (AttributeError, TypeError):
        return None
    if not url or not model:
        return None
    return LlmConfig(url=url, model=model)


def load_config(secrets_path=None, environ=None):
    """Configurarea pentru unelte și pentru app: întâi variabilele de mediu `LLM_URL` + `LLM_MODEL` (ambele),
    altfel cheile din `secrets_path`. Lipsă, goală sau fișier ilizibil → None (funcțiile LLM oprite)."""
    env = os.environ if environ is None else environ
    cfg = config_from_mapping(env)
    if cfg is not None:
        return cfg
    if not secrets_path:
        return None
    try:
        with open(secrets_path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logger.info("LLM: %s ilizibil (%s)", secrets_path, type(exc).__name__)
        return None
    return config_from_mapping(data)


def _short(text):
    text = " ".join(str(text).split())
    return text if len(text) <= _MAX_REASON else text[: _MAX_REASON - 1] + "…"


def _ollama_error(resp):
    """Motivul din corpul unui răspuns cu eroare (Ollama întoarce `{"error": "..."}`)."""
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    msg = payload.get("error") if isinstance(payload, dict) else None
    return f"HTTP {resp.status_code}" + (f": {_short(msg)}" if msg else "")


def model_matches(installed_name, wanted):
    """Ollama adaugă `:latest` când modelul e cerut fără etichetă."""
    if installed_name == wanted:
        return True
    return ":" not in wanted and installed_name == f"{wanted}:latest"


def ping(cfg, session=None, timeout=PING_TIMEOUT_S):
    """Disponibilitatea serverului Ollama și prezența modelului `cfg.model`. Nu ridică excepții."""
    if cfg is None:
        return PingResult(ok=False, reason="LLM neconfigurat")
    http = session or requests
    try:
        resp = http.get(f"{cfg.url}/api/tags", timeout=timeout)
    except requests.Timeout:
        return PingResult(ok=False, reason="timeout")
    except requests.RequestException as exc:
        return PingResult(ok=False, reason=f"conexiune ({type(exc).__name__})")
    if resp.status_code != 200:
        return PingResult(ok=False, reason=_ollama_error(resp))
    try:
        payload = resp.json()
        models = tuple(str(m["name"]) for m in payload.get("models", []) if isinstance(m, dict) and "name" in m)
    except (ValueError, AttributeError, TypeError):
        return PingResult(ok=False, reason="răspuns /api/tags invalid")
    installed = any(model_matches(name, cfg.model) for name in models)
    reason = None if installed else f"modelul {cfg.model} nu e instalat"
    return PingResult(ok=installed, models=models, model_installed=installed, reason=reason)


def build_payload(cfg, system, user, schema=None, num_ctx=DEFAULT_NUM_CTX,
                  temperature=DEFAULT_TEMPERATURE, keep_alive=DEFAULT_KEEP_ALIVE, think=False):
    """Corpul cererii `/api/chat`. Funcție separată ca să fie testată fără rețea."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    payload = {
        "model": cfg.model,
        "messages": messages,
        "stream": False,
        "think": bool(think),
        "keep_alive": keep_alive,
        "options": {
            "temperature": float(temperature),
            "repeat_penalty": 1.0,
            "num_ctx": int(num_ctx),
        },
    }
    if schema is not None:
        payload["format"] = schema
    return payload


def parse_json_answer(text, schema):
    """JSON-ul răspunsului, validat minim față de schemă: obiect + toate cheile din `required`.
    Fără curățare (fără scoaterea blocurilor ```), ca un răspuns în afara formatului să fie respins."""
    try:
        data = json.loads(text)
    except ValueError:
        raise LlmError("răspuns JSON invalid") from None
    if not isinstance(data, dict):
        raise LlmError("răspuns JSON invalid (nu e obiect)")
    missing = [k for k in (schema or {}).get("required", []) if k not in data]
    if missing:
        raise LlmError(f"răspuns JSON fără cheile: {', '.join(missing)}")
    return data


def _ns_to_s(value):
    return value / 1e9 if isinstance(value, (int, float)) and value > 0 else None


def _int_or_none(value):
    return int(value) if isinstance(value, (int, float)) and value >= 0 else None


def chat(cfg, system, user, schema=None, num_ctx=DEFAULT_NUM_CTX, temperature=DEFAULT_TEMPERATURE,
         timeout=CHAT_TIMEOUT_S, keep_alive=DEFAULT_KEEP_ALIVE, session=None, think=False):
    """O cerere `/api/chat` fără flux. Cu `schema`, `LlmResult.data` e JSON-ul validat; altfel None.
    Ridică `LlmError` la orice eșec (rețea, HTTP, răspuns gol, JSON invalid)."""
    if cfg is None:
        raise LlmError("LLM neconfigurat")
    payload = build_payload(cfg, system, user, schema=schema, num_ctx=num_ctx,
                            temperature=temperature, keep_alive=keep_alive, think=think)
    http = session or requests
    try:
        resp = http.post(f"{cfg.url}/api/chat", json=payload, timeout=(CONNECT_TIMEOUT_S, timeout))
    except requests.Timeout:
        logger.warning("LLM %s: timeout după %.0f s", cfg.model, timeout)
        raise LlmError(f"timeout după {timeout:.0f} s") from None
    except requests.RequestException as exc:
        logger.warning("LLM %s: %s", cfg.model, type(exc).__name__)
        raise LlmError(f"conexiune ({type(exc).__name__})") from None
    if resp.status_code != 200:
        reason = _ollama_error(resp)
        logger.warning("LLM %s: %s", cfg.model, reason)
        raise LlmError(reason)
    try:
        body = resp.json()
    except ValueError:
        raise LlmError("răspuns Ollama invalid (nu e JSON)") from None
    message = body.get("message") if isinstance(body, dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise LlmError("răspuns gol")
    data = parse_json_answer(text, schema) if schema is not None else None
    out_tokens = _int_or_none(body.get("eval_count"))
    eval_s = _ns_to_s(body.get("eval_duration"))
    tps = out_tokens / eval_s if out_tokens and eval_s else None
    return LlmResult(
        text=text,
        data=data,
        model=str(body.get("model") or cfg.model),
        total_s=_ns_to_s(body.get("total_duration")),
        prompt_tokens=_int_or_none(body.get("prompt_eval_count")),
        output_tokens=out_tokens,
        tokens_per_s=tps,
        raw=body,
    )
