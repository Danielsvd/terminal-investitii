"""Preîncărcarea în paralel a seriilor externe. Fără `st.*`.

De ce (21.12.2026): pe test1, prima încărcare a Pieței globale a durat 118,9 s, din care 67,5 s pe 7 serii BCE
cerute una după alta (3 au dat timeout la 15 s) și ~19 s pe ~48 de serii FRED (sub 1 s fiecare, dar adunate).
Cerute în paralel, pagina așteaptă cât cea mai lentă serie, nu suma lor. Planul: claude/plan_fred_api_2026-12-21.md.

Cum se folosește: funcțiile primite sunt cele din app.py (cu pauză, copie de rezervă și `st.cache_data`), deci
preîncărcarea doar umple cache-ul; restul paginii le cere apoi normal și le găsește gata. O eroare la o serie nu le
oprește pe celelalte și nu urcă mai departe: pagina o va trata exact ca înainte (N/A sau copia salvată).
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

MAX_WORKERS = 8      # FRED permite ~120 de cereri pe minut pe cheie; 8 simultane, ~55 în total, rămân mult sub


def run_parallel(tasks, max_workers=MAX_WORKERS, thread_init=None, clock=time.perf_counter):
    """Rulează `tasks` = [(etichetă, funcție fără argumente)] pe cel mult `max_workers` fire și așteaptă toate.

    `thread_init()` rulează o dată la pornirea fiecărui fir (în app: contextul sesiunii Streamlit).
    Întoarce {"ok": n reușite, "failed": [etichete eșuate], "seconds": durata totală}."""
    tasks = list(tasks)
    if not tasks:
        return {"ok": 0, "failed": [], "seconds": 0.0}
    t0 = clock()
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(tasks))), initializer=thread_init,
                            thread_name_prefix="prefetch") as pool:
        futures = [(label, pool.submit(fn)) for label, fn in tasks]
        for label, fut in futures:
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 — orice eroare a unei surse; pagina o tratează la citire
                failed.append(label)
                logger.debug("preîncărcare %s: %s", label, type(exc).__name__)
    return {"ok": len(tasks) - len(failed), "failed": failed, "seconds": clock() - t0}
