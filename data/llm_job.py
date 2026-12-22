"""Generarea unei interpretări LLM într-un fir separat, cu ultima interpretare ținută în memorie. Fără `st.*`.
Etapa 6, Faza 3b (J1 și J2, 22.12.2026).

De ce fir separat: în Streamlit, un clic pe alt control în timpul generării (~30–100 s) pornește o rulare nouă și
răspunsul rulării vechi se pierde (măsurat 22.12). Aici modelul scrie în `JobBox`, iar orice rulare nouă a paginii
se reatașează la generarea în curs. O singură generare odată. O eroare nu șterge ultima interpretare bună.
"""
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from analytics.llm_market import (
    DEFAULT_NUM_CTX, SCHEMA, SYSTEM_PROMPT, build_record, build_user_prompt, validate_answer,
)
from data.helpers import now_ro
from data.llm_client import LlmError, chat, ping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Interpretation:
    """O interpretare terminată: instantaneul din care s-a făcut, verificarea și datele generării."""
    snapshot: object
    verification: object
    model: str
    generated: object            # datetime, ora României
    wall_s: float
    save_error: str | None = None


class JobBox:
    """Ultima interpretare, eroarea ultimei încercări și firul în curs."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._started = None
        self.last = None
        self.error = None

    @property
    def running(self):
        t = self._thread
        return t is not None and t.is_alive()

    @property
    def elapsed_s(self):
        return 0.0 if self._started is None else time.monotonic() - self._started

    def start(self, fn):
        """Pornește `fn()` (întoarce `Interpretation`). False dacă o generare e deja în curs."""
        with self._lock:
            if self.running:
                return False
            self.error = None
            self._started = time.monotonic()
            # daemon: oprirea aplicației nu așteaptă modelul
            self._thread = threading.Thread(target=self._run, args=(fn,), name="llm-interpretare", daemon=True)
            self._thread.start()
            return True

    def _run(self, fn):
        try:
            self.last = fn()
        except LlmError as exc:
            self.error = str(exc)
        except Exception as exc:  # firul nu are cine să prindă altceva: se loghează complet și se arată tipul
            logger.exception("interpretarea LLM")
            self.error = f"eroare internă ({type(exc).__name__})"

    def wait(self, timeout):
        """Așteaptă cel mult `timeout` secunde. True dacă nu mai e nimic în curs."""
        t = self._thread
        if t is not None:
            t.join(timeout)
        return not self.running


def save_record(record, folder, when, model):
    """Scrie înregistrarea în `folder` (creat la nevoie), un fișier pe generare. Întoarce calea; `OSError` la eșec."""
    path = Path(os.path.expanduser(str(folder)))
    path.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    out = path / f"piata_globala_{when:%Y-%m-%d_%H%M%S}_{name}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)
    return out


def interpret_market(cfg, snapshot, save_dir=None, ping_fn=ping, chat_fn=chat, now_fn=now_ro):
    """Ping, cerere, verificare, salvare. Ridică `LlmError` dacă modelul nu răspunde corect; o salvare eșuată nu
    pierde interpretarea (motivul ajunge în `save_error`)."""
    pr = ping_fn(cfg)
    if not pr.ok:
        raise LlmError(pr.reason or "Ollama indisponibil")
    t0 = time.perf_counter()
    res = chat_fn(cfg, SYSTEM_PROMPT, build_user_prompt(snapshot), schema=SCHEMA, num_ctx=DEFAULT_NUM_CTX)
    wall = time.perf_counter() - t0
    ver = validate_answer(res.data, snapshot)
    when, save_error = now_fn(), None
    if save_dir:
        rec = build_record(snapshot, res.data, ver, model=res.model, wall_s=wall, total_s=res.total_s,
                           prompt_tokens=res.prompt_tokens, output_tokens=res.output_tokens,
                           tokens_per_s=res.tokens_per_s, generated=when.isoformat(timespec="seconds"))
        try:
            save_record(rec, save_dir, when, res.model)
        except OSError as exc:
            logger.warning("salvarea interpretării LLM: %s", exc)
            save_error = type(exc).__name__
    logger.info("Interpretare LLM %s: %.1f s, %s tokeni intrare, %s ieșire, %s", res.model, wall, res.prompt_tokens,
                res.output_tokens, ver.badge())
    return Interpretation(snapshot, ver, res.model, when, wall, save_error)
