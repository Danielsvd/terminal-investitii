"""Jurnalul aplicației și timpul surselor externe. Fără `st.*`.

De ce (21.12.2026): aplicația nu configura `logging`, deci avertismentele ajungeau în jurnal (journalctl, logurile
Streamlit Cloud) prin handlerul de rezervă al Python, fără nivel și fără oră: `grep WARNING` dădea 0 deși FRED
picase de sute de ori. Iar prima încărcare a Pieței globale dura ~140 s fără să știm pe ce sursă.
Planul: `claude/plan_fred_api_2026-12-21.md` (Pasul 4).

- `setup_logging()`: un singur handler pe root (stderr), cu ora României, nivelul și numele modulului. Idempotent:
  Streamlit rulează scriptul la fiecare rerun, iar al doilea apel nu mai adaugă nimic.
- `timed_source`: decorator pus SUB `@st.cache_data`, deci măsoară doar cererile reale (cache miss), nu citirile din
  cache. Scrie în loggerul `terminal.timing` (INFO) fiecare cerere de cel puțin SLOW_S secunde și fiecare eșec.
"""
import functools
import logging
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Bucharest")
TIMING_LOGGER = "terminal.timing"
SLOW_S = 1.0
FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


def _ro_time(timestamp):
    return datetime.fromtimestamp(timestamp, TZ).timetuple()


def setup_logging(root=None, stream=None):
    """Handlerul aplicației pe root (o singură dată), nivel WARNING; `terminal.timing` la INFO. Întoarce handlerul."""
    root = root or logging.getLogger()
    for h in root.handlers:
        if getattr(h, "_terminal_handler", False):
            return h
    handler = logging.StreamHandler(stream or sys.stderr)
    fmt = logging.Formatter(FORMAT, DATEFMT)
    fmt.converter = _ro_time
    handler.setFormatter(fmt)
    handler._terminal_handler = True
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.WARNING:
        root.setLevel(logging.WARNING)
    logging.getLogger(TIMING_LOGGER).setLevel(logging.INFO)
    return handler


def _args_label(args, kwargs):
    # Doar primele 2 argumente poziționale și argumentele cu nume care nu încep cu „_” și nu conțin „key”
    # (ex. `_api_key` la calendarul FRED): o cheie nu ajunge niciodată în jurnal.
    safe_kw = [(k, v) for k, v in kwargs.items() if not k.startswith("_") and "key" not in k.lower()]
    parts = [repr(a) for a in args[:2]] + [f"{k}={v!r}" for k, v in safe_kw[:2]]
    text = ", ".join(parts)
    return text if len(text) <= 80 else text[:77] + "..."


def timed_source(func=None, *, slow_s=SLOW_S, clock=time.perf_counter, logger=None):
    """Decorator: notează în jurnal durata unei cereri reale dacă depășește `slow_s` sau dacă eșuează.
    Nu schimbă rezultatul și nu prinde excepția (o lasă să urce, ca înainte)."""
    def wrap(fn):
        log = logger or logging.getLogger(TIMING_LOGGER)

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            t0 = clock()
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                log.info("sursă %s(%s): %.1f s, EȘEC %s", fn.__name__, _args_label(args, kwargs), clock() - t0,
                         type(exc).__name__)
                raise
            dt = clock() - t0
            if dt >= slow_s:
                log.info("sursă %s(%s): %.1f s", fn.__name__, _args_label(args, kwargs), dt)
            return result
        return inner
    return wrap(func) if func is not None else wrap
