"""Paza surselor externe (FRED, BCE): o sursă picată nu mai blochează pagina la fiecare rerun. Fără `st.*`.

De ce (21.12.2026): erorile nu intră în `st.cache_data`, deci o serie care dă timeout după 15 s se cerea din nou la
fiecare rerun. Pe test1, Piață globală a rulat 148 s: BCE a răspuns cu timeout la 5 serii (FRED: Pasul 1,
API-ul oficial). Planul: `claude/plan_fred_api_2026-12-21.md` (Pasul 2).

Reguli:
- După un eșec, seria nu se mai cere din rețea timp de COOLDOWN_S (15 minute).
- La eșec sau în pauză: ultima serie bună salvată (`data/series_store.py`), dacă există. Nu e o sursă nouă: e
  copia ultimei citiri reușite din aceeași sursă. `copies_in_use()` spune ce se afișează din copie, din ce zi și de ce.
- Fără copie: excepție (SourceUnavailable), deci interfața afișează N/A cu motivul. Nicio valoare presupusă.
- Starea e comună tuturor sesiunilor procesului (un singur utilizator; serverul rulează un singur proces).
"""
import re
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

COOLDOWN_S = 15 * 60
TZ = ZoneInfo("Europe/Bucharest")

_lock = threading.Lock()
_failures = {}      # cheie → (momentul eșecului, motiv)
_copies = {}        # cheie → {"until": ultima dată din copie, "reason": motiv}


# Numele afișate în avertisment; o cheie necunoscută apare ca atare.
LABELS = {
    "BCE FM/B.U2.EUR.4F.KR.DFR.LEV": "dobânda de depozit BCE",
    "BCE HICP/M.DE.N.000000.4D0.ANR": "inflația HICP Germania",
    "BCE HICP/M.RO.N.000000.4D0.ANR": "inflația HICP România",
    "BCE ICP/M.DE.N.000000.4.ANR": "inflația Germania (setul vechi)",
    "BCE ICP/M.RO.N.000000.4.ANR": "inflația România (setul vechi)",
    "BCE IRS/M.DE.L.L40.CI.0000.EUR.N.Z": "Bund 10 ani (BCE)",
    "BCE IRS/M.RO.L.L40.CI.0000.RON.N.Z": "titluri RO 10 ani (BCE)",
}


class SourceUnavailable(Exception):
    """Sursa a picat (sau e în pauză după un eșec) și nu există o copie salvată."""


class SourceCooling(SourceUnavailable):
    """Sursa e în pauză după un eșec recent; nu s-a făcut nicio cerere."""


def _reason(exc):
    return f"{type(exc).__name__}: {str(exc)[:100]}".rstrip(": ")


def _clock(now):
    return time.time() if now is None else now


def reset():
    """Golește toată starea (pentru teste)."""
    with _lock:
        _failures.clear()
        _copies.clear()


def record_failure(key, exc, now=None):
    """Notează eșecul. O pauză în curs (SourceCooling) nu o prelungește."""
    if isinstance(exc, SourceCooling):
        return
    with _lock:
        _failures[key] = (_clock(now), _reason(exc))


def record_success(key):
    with _lock:
        _failures.pop(key, None)
        _copies.pop(key, None)


def record_copy(key, saved):
    """Notează că pentru `key` se afișează o copie salvată (pentru codul care nu trece prin `fetch_with_fallback`)."""
    with _lock:
        _copies[key] = {"until": str(saved.index[-1])[:10], "reason": _failures.get(key, (0, "eroare"))[1]}


def retry_at(key, now=None):
    """Momentul (epoch) de la care seria se poate cere din nou, sau None dacă nu e în pauză."""
    with _lock:
        item = _failures.get(key)
    if item is None:
        return None
    until = item[0] + COOLDOWN_S
    return until if _clock(now) < until else None


def check(key, now=None):
    """Ridică SourceCooling dacă seria e în pauză după un eșec recent."""
    until = retry_at(key, now)
    if until is not None:
        with _lock:
            reason = _failures.get(key, (0, "eroare"))[1]
        raise SourceCooling(f"{key}: indisponibil ({reason}); următoarea încercare după "
                            f"{datetime.fromtimestamp(until, TZ):%H:%M}")


def fetch_with_fallback(key, fetch, load_saved, now=None):
    """`fetch()` cu pauză după eșec și copie de rezervă.

    Întoarce (serie, None) la succes sau (copie, motiv) când se folosește ultima serie bună (`load_saved()`,
    None dacă nu există). Fără copie → SourceUnavailable (sau SourceCooling în pauză)."""
    try:
        check(key, now)
        ser = fetch()
    except Exception as exc:  # noqa: BLE001 — orice eroare a sursei (rețea, HTTP, format, serie goală)
        record_failure(key, exc, now)
        saved = load_saved()
        if saved is None or len(saved) == 0:
            if isinstance(exc, SourceUnavailable):
                raise
            raise SourceUnavailable(f"{key}: indisponibil ({_reason(exc)}), fără copie salvată") from None
        with _lock:
            reason = _failures.get(key, (0, _reason(exc)))[1]
            _copies[key] = {"until": str(saved.index[-1])[:10], "reason": reason}
        return saved, reason
    record_success(key)
    return ser, None


def copies_in_use():
    """[(cheie, ultima dată din copie, motiv)], sortat după cheie: ce se afișează acum din copia salvată."""
    with _lock:
        return sorted((k, v["until"], v["reason"]) for k, v in _copies.items())


def failed_without_copy(now=None):
    """[(cheie, motiv)] pentru sursele picate în ultimele 15 minute, fără copie salvată: valorile lor apar N/A."""
    t = _clock(now)
    with _lock:
        return sorted((k, r) for k, (at, r) in _failures.items() if k not in _copies and t < at + COOLDOWN_S)


def short_reason(reason):
    """Motivul pe scurt: „eroare 504”, „fără răspuns la timp”, „conexiune eșuată”, altfel tipul erorii."""
    m = re.search(r"\b([45]\d\d)\b(?: \w+)? Error", reason) or re.search(r"HTTP (\d{3})", reason)
    if m:
        return f"eroare {m.group(1)}"
    if re.search(r"time(?:d )?-?out", reason, re.I):
        return "fără răspuns la timp"
    if "ConnectionError" in reason:
        return "conexiune eșuată"
    return reason.split(":", 1)[0]


def notice(now=None):
    """Avertismentul paginii sau None. Spune separat ce se afișează din copie și ce lipsește cu totul (N/A): fără a
    doua parte, o sursă picată fără copie (test1 după Reboot) trecea neobservată (22.12.2026)."""
    copies, missing = copies_in_use(), failed_without_copy(now)
    parts = []
    if copies:
        parts.append("Din ultima copie bună: " + "; ".join(
            f"{LABELS.get(k, k)} (date până la {u}, {short_reason(r)})" for k, u, r in copies) + ".")
    if missing:
        parts.append("Fără copie, apar N/A: " + "; ".join(
            f"{LABELS.get(k, k)} ({short_reason(r)})" for k, r in missing) + ".")
    if not parts:
        return None
    return "⚠️ Surse care nu răspund acum. " + " ".join(parts) + " Se reîncearcă automat după 15 minute."
