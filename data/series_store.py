"""Ultima versiune bună a unei serii de timp, salvată pe disc (CSV), pentru momentele în care sursa e indisponibilă.

Folosit la cursurile de referință BCE din „Legături între piețe” (08–09.12.2026: BCE a răspuns 503 pe test1).
Nu e o sursă nouă: e copia ultimei citiri reușite din aceeași sursă. Interfața spune explicit când o folosește și din
ce zi e. Fără date publice în repo: fișierele stau într-un director local (implicit directorul temporar al sistemului).
"""
import logging
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

STORE_ENV = "TERMINAL_SERIES_STORE"


def store_dir():
    """Directorul fișierelor: variabila de mediu TERMINAL_SERIES_STORE, altfel <temp>/terminal_series_store."""
    return Path(os.environ.get(STORE_ENV) or Path(tempfile.gettempdir()) / "terminal_series_store")


def _path(key, directory=None):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))
    return Path(directory or store_dir()) / f"{safe}.csv"


def save_series(key, series, directory=None):
    """Scrie seria (index de date, valori numerice) ca CSV. Seria goală nu se scrie. Întoarce True la succes.
    O eroare de disc se loghează și nu se propagă: salvarea e doar o rezervă."""
    if series is None or len(series) == 0:
        return False
    path = _path(key, directory)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame({"date": pd.to_datetime(series.index, format="ISO8601").strftime("%Y-%m-%d"),
                      "value": pd.to_numeric(series.values, errors="coerce")}).to_csv(tmp, index=False)
        os.replace(tmp, path)          # scriere atomică: un cititor nu vede niciodată un fișier pe jumătate
        return True
    except OSError as exc:
        logger.warning("save_series %s: %s", key, exc)
        return False


def load_series(key, directory=None):
    """Seria salvată (pd.Series float, index DatetimeIndex sortat, fără NaN) sau None dacă nu există / nu se poate citi."""
    path = _path(key, directory)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        ser = pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(dtype="float64"),
                        index=pd.to_datetime(df["date"])).dropna().sort_index()
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        logger.warning("load_series %s: %s", key, exc)
        return None
    return ser if len(ser) else None
