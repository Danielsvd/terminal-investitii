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
from datetime import datetime
from pathlib import Path

from analytics import llm_analysis, llm_company
from analytics.llm_guard import extract_numbers
from analytics.llm_market import (
    DEFAULT_NUM_CTX, SCHEMA, SYSTEM_PROMPT, build_record, build_user_prompt, validate_answer,
)
from analytics.market_snapshot import PageSnapshot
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

    def __init__(self, last=None):
        self._lock = threading.Lock()
        self._thread = None
        self._started = None
        self.last = last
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


def save_record(record, folder, when, model, prefix="piata_globala"):
    """Scrie înregistrarea în `folder` (creat la nevoie), un fișier pe generare. Întoarce calea; `OSError` la eșec."""
    path = Path(os.path.expanduser(str(folder)))
    path.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    out = path / f"{prefix}_{when:%Y-%m-%d_%H%M%S}_{name}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)
    return out


ANALYSIS_PREFIX = "analiza_piata"
ANALYSIS_TIMEOUT_S = 900.0        # măsurat 30.12.2026: 286–356 s cu gândire
POLISH_TIMEOUT_S = 300.0

POLISH_PROMPT = """Ești corector de limba română. Primești o listă de texte dintr-o analiză financiară. Corectezi DOAR ortografia, acordul, diacriticele, cuvintele inexistente și cuvintele englezești sau din alte limbi care au echivalent românesc. NU schimbi sensul, NU adaugi și NU scoți idei, NU atingi numerele, semnele, unitățile, numele de indici, indicatori și companii (VIX, RSP, SPY, high yield, Nasdaq Composite, trend 0/3). Un text corect îl întorci neschimbat. Răspunzi în JSON: {"texte": [...]}, cu același număr de texte, în aceeași ordine."""
POLISH_SCHEMA = {"type": "object", "properties": {"texte": {"type": "array", "items": {"type": "string"}}},
                 "required": ["texte"]}
# Cuvintele care schimbă sensul: numărul lor trebuie să rămână același după corectură
_MEANING = re.compile(r"\b(?:nu|fără|nici|sub|peste|înaintea|urma|crește|cresc|scade|scad|mai mult|mai puțin|mai mare|mai mic|"
                      r"sus|jos|favorabil|nefavorabil|defensiv|ofensiv|scump|ieftin)\b", re.IGNORECASE)


def _text_slots(answer):
    """Locurile textelor de corectat: listă de (obiect, cheie). Titlurile citate, cheile și etichetele nu intră."""
    slots = [(answer, k) for k in ("pe_scurt", "regim", "portofoliu") if answer.get(k)]
    for key, names in (("teme", ("tema", "ce_vedem", "ce_inseamna", "ce_ar_infirma")), ("contradictii", ("text", "explicatie")),
                       ("scenarii", ("conditii", "consecinte")), ("consecinte", ("text",)), ("cauze", ("text",))):
        slots += [(row, n) for row in answer.get(key) or [] if isinstance(row, dict) for n in names if row.get(n)]
    v = answer.get("verdict")
    if isinstance(v, dict):
        slots += [(v, k) for k in ("motivare", "argument_contra", "ce_ar_schimba", "termen_lung") if v.get(k)]
        pro = v.get("argumente_pro")
        if isinstance(pro, list):
            slots += [(pro, i) for i in range(len(pro))]
    return [(obj, k) for obj, k in slots if isinstance(obj[k], str)]


def same_meaning_marks(before, after):
    """True dacă textul corectat are aceleași numere (în aceeași ordine), aceleași cuvinte de sens și o lungime apropiată."""
    numbers = lambda t: [tok.text for tok in extract_numbers(t)]
    marks = lambda t: sorted(m.lower() for m in _MEANING.findall(t))
    return (numbers(before) == numbers(after) and marks(before) == marks(after)
            and 0.8 * len(before) <= len(after) <= 1.25 * len(before))


def polish(cfg, answer, chat_fn=chat, slots_fn=_text_slots):
    """Corectura limbii, într-o a doua cerere fără gândire. Întoarce (răspunsul, câte texte s-au schimbat, câte corecturi
    au fost respinse). Un text se înlocuiește doar dacă trece `same_meaning_marks`; la orice eșec rămâne originalul."""
    fixed = json.loads(json.dumps(answer))
    slots = slots_fn(fixed)
    if not slots:
        return fixed, 0, 0
    texts = [obj[k] for obj, k in slots]
    try:
        res = chat_fn(cfg, POLISH_PROMPT, json.dumps({"texte": texts}, ensure_ascii=False), schema=POLISH_SCHEMA,
                      num_ctx=llm_analysis.NUM_CTX, timeout=POLISH_TIMEOUT_S)   # același context: altfel Ollama reîncarcă modelul
    except LlmError as exc:
        logger.warning("corectura limbii: %s", exc)
        return fixed, 0, 0
    new = res.data.get("texte")
    if not isinstance(new, list) or len(new) != len(texts):
        logger.warning("corectura limbii: alt număr de texte")
        return fixed, 0, len(texts)
    changed = rejected = 0
    for (obj, k), old, text in zip(slots, texts, new):
        if not isinstance(text, str) or text == old:
            continue
        if same_meaning_marks(old, text):
            obj[k], changed = text, changed + 1
        else:
            rejected += 1
    return fixed, changed, rejected


_MODEL_BUSY = threading.Lock()      # piața și compania folosesc același model: o singură analiză odată


def _analyze(cfg, snap, *args, **kwargs):
    """`_run_analysis`, dar numai dacă modelul nu lucrează deja la altă analiză: a doua ar aștepta în coada Ollama până la timeout."""
    if not _MODEL_BUSY.acquire(blocking=False):
        raise LlmError("modelul lucrează deja la altă analiză; apasă din nou după ce termină")
    try:
        return _run_analysis(cfg, snap, *args, **kwargs)
    finally:
        _MODEL_BUSY.release()


def _run_analysis(cfg, snap, save_dir, ping_fn, chat_fn, now_fn, *, system, user, schema, version, prefix, validate,
                  slots_fn, extra=None):
    """Drumul comun al analizelor (piața, compania): cererea cu gândire, corectura limbii, verificarea și salvarea."""
    pr = ping_fn(cfg)
    if not pr.ok:
        raise LlmError(pr.reason or "Ollama indisponibil")
    t0 = time.perf_counter()
    res = chat_fn(cfg, system, user, schema=schema, num_ctx=llm_analysis.NUM_CTX, timeout=ANALYSIS_TIMEOUT_S, think=True)
    if (res.prompt_tokens or 0) + (res.output_tokens or 0) > llm_analysis.NUM_CTX:
        raise LlmError("datele și răspunsul au depășit contextul modelului; analiza nu e de încredere")
    answer, changed, rejected = polish(cfg, res.data, chat_fn, slots_fn)
    wall = time.perf_counter() - t0
    check = validate(answer, snap)
    when, save_error = now_fn(), None
    if save_dir:
        rec = {"prompt_version": version, "model": res.model, "generat": when.isoformat(timespec="seconds"),
               "ceas_s": round(wall, 1), "tokeni_intrare": res.prompt_tokens, "tokeni_iesire": res.output_tokens,
               "corectura": {"schimbate": changed, "respinse": rejected}, "raspuns_brut": res.data, "raspuns_corectat": answer,
               "insigna": check.badge(), "verdict": check.answer.get("verdict"), **(extra or {}), "instantaneu": snap.to_dict()}
        try:
            save_record(rec, save_dir, when, res.model, prefix=prefix)
        except OSError as exc:
            logger.warning("salvarea analizei LLM: %s", exc)
            save_error = type(exc).__name__
    logger.info("Analiză LLM %s, %s: %.1f s, %s tokeni intrare, %s ieșire, corectură %d/%d respinse, %s", prefix, res.model,
                wall, res.prompt_tokens, res.output_tokens, changed, rejected, check.badge())
    return Interpretation(snap, check, res.model, when, wall, save_error)


def analyze_market(cfg, snapshot, save_dir=None, ping_fn=ping, chat_fn=chat, now_fn=now_ro):
    """Analiza paginii Piață globală. `Interpretation.verification` e `llm_analysis.Check`."""
    snap = llm_analysis.prepare(snapshot)
    return _analyze(cfg, snap, save_dir, ping_fn, chat_fn, now_fn, system=llm_analysis.SYSTEM_PROMPT,
                    user=llm_analysis.build_user_prompt(snap), schema=llm_analysis.SCHEMA,
                    version=llm_analysis.ANALYSIS_VERSION, prefix=ANALYSIS_PREFIX,
                    validate=llm_analysis.validate_analysis, slots_fn=_text_slots)


COMPANY_PREFIX = "analiza_companie"


def company_prefix(symbol):
    """Prefixul fișierelor unui simbol: „analiza_companie_BRK-B”. Fără „_” în simbol, ca „AA” să nu citească „AA_…”."""
    return f"{COMPANY_PREFIX}_{re.sub(r'[^A-Z0-9.-]+', '-', str(symbol).upper()).strip('-.') or 'X'}"


def _company_slots(answer):
    """Ca `_text_slots`, pentru câmpurile analizei companiei."""
    slots = [(answer, k) for k in ("pe_scurt", "criterii", "pozitia") if answer.get(k)]
    for key, names in (("teme", ("tema", "ce_vedem", "ce_inseamna", "ce_ar_infirma")), ("contradictii", ("text", "explicatie")),
                       ("scenarii", ("conditii", "consecinte")), ("cauze", ("text",))):
        rows = answer.get(key)
        slots += [(row, n) for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict) for n in names if row.get(n)]
    v = answer.get("verdict") if isinstance(answer.get("verdict"), dict) else {}
    slots += [(v, k) for k in ("motivare", "argument_contra", "ce_ar_schimba", "moment_intrare", "termen_lung") if v.get(k)]
    for obj, key in ((v, "argumente_pro"), (answer, "de_urmarit")):
        if isinstance(obj.get(key), list):
            slots += [(obj[key], i) for i in range(len(obj[key]))]
    return [(obj, k) for obj, k in slots if isinstance(obj[k], str)]


def analyze_company(cfg, snapshot, symbol, save_dir=None, ping_fn=ping, chat_fn=chat, now_fn=now_ro):
    """Analiza companiei. Verdictele posibile depind de poziția din instantaneu (deținută sau nu)."""
    return _analyze(cfg, snapshot, save_dir, ping_fn, chat_fn, now_fn, system=llm_company.SYSTEM_PROMPT,
                    user=llm_company.build_user_prompt(snapshot), schema=llm_company.schema_for(snapshot),
                    version=llm_company.COMPANY_VERSION, prefix=company_prefix(symbol),
                    validate=llm_company.validate_company, slots_fn=_company_slots, extra={"simbol": str(symbol).upper()})


def _load_last(folder, prefix, validate):
    """Ultima analiză salvată cu prefixul dat; verificarea se reface cu codul de azi. None când nu există sau e ilizibilă."""
    if not folder:
        return None
    files = sorted(Path(os.path.expanduser(str(folder))).glob(f"{prefix}_*.json"))
    if not files:
        return None
    try:
        rec = json.loads(files[-1].read_text(encoding="utf-8"))
        snap = PageSnapshot.from_dict(rec["instantaneu"])
        check = validate(rec["raspuns_corectat"], snap)
        return Interpretation(snap, check, rec["model"], datetime.fromisoformat(rec["generat"]), rec["ceas_s"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("ultima analiză LLM, %s: %s", files[-1].name, type(exc).__name__)
        return None


def load_last_analysis(folder):
    """Ultima analiză a pieței (o generare durează ~6 minute, iar memoria se pierde la repornirea aplicației)."""
    return _load_last(folder, ANALYSIS_PREFIX, llm_analysis.validate_analysis)


def load_last_company(folder, symbol):
    """Ultima analiză salvată a simbolului."""
    return _load_last(folder, company_prefix(symbol), llm_company.validate_company)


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
