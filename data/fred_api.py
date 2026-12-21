"""Seriile FRED prin API-ul oficial (`fred/series/observations`, cere cheie). Fără `st.*`.

De ce (21.12.2026): `fred.stlouisfed.org/graph/fredgraph.csv`, adresa folosită de `pandas_datareader`, răspunde
403 „Access Denied” sau nu răspunde deloc. Cu reîncercările bibliotecii, fiecare serie cădea după ~37 s, iar
pagina Piață globală (~50 de serii) nu se mai încărca. API-ul oficial dă aceleași serii din aceeași bază de date
(măsurat pe server: ~1 s pe serie). Planul: `claude/plan_fred_api_2026-12-21.md`.

Reguli:
- „.” (zi fără valoare în FRED) se elimină; nu devine niciodată 0.
- O singură reîncercare, doar la eroare de server (5xx) sau rețea/timeout. 4xx (cheie greșită, serie
  inexistentă, limită de cereri) nu se reîncearcă.
- Cheia e în adresa cererii, deci niciun mesaj de eroare nu conține adresa sau cheia.
"""
import logging
import os
import time
import tomllib

import pandas as pd
import requests

logger = logging.getLogger(__name__)

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
TIMEOUT_S = 15
RETRY_WAIT_S = 2


class FredApiError(Exception):
    """Seria FRED nu a putut fi citită. Mesajul nu conține cheia API."""


def parse_observations(payload, code):
    """Răspunsul JSON al API-ului → serie float cu index de date, numele = `code`. „.” și valorile nenumerice
    se elimină. Răspuns fără cheia `observations` → FredApiError. Fără observații → serie goală."""
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
        raise FredApiError(f"FRED {code}: răspuns fără observații")
    rows = [(o.get("date"), o.get("value")) for o in payload["observations"] if isinstance(o, dict)]
    if not rows:
        return pd.Series(dtype="float64", name=code, index=pd.DatetimeIndex([], name="DATE"))
    dates = pd.to_datetime([r[0] for r in rows], errors="coerce")
    values = pd.to_numeric(pd.Series([r[1] for r in rows]), errors="coerce").to_numpy(dtype="float64")
    ser = pd.Series(values, index=pd.DatetimeIndex(dates, name="DATE"), name=code)
    ser = ser[ser.index.notna()].dropna()
    return ser.sort_index()


def _fred_message(resp, api_key):
    """Mesajul de eroare dat de FRED (`error_message`), scurtat și fără cheie."""
    try:
        msg = str(resp.json().get("error_message") or "")
    except ValueError:
        msg = ""
    if api_key:
        msg = msg.replace(api_key, "***")
    return msg[:160]


def fetch_series(code, start, end, api_key, session=None, sleep=time.sleep, timeout=TIMEOUT_S):
    """Seria FRED `code` între `start` și `end` (date sau datetime), ca serie float (poate fi goală).
    Fără cheie, eroare HTTP sau de rețea → FredApiError (mesaj fără cheie și fără adresă)."""
    if not api_key:
        raise FredApiError(f"FRED {code}: FRED_API_KEY lipsă din secrets")
    params = {"series_id": code, "api_key": api_key, "file_type": "json",
              "observation_start": pd.Timestamp(start).strftime("%Y-%m-%d"),
              "observation_end": pd.Timestamp(end).strftime("%Y-%m-%d")}
    http = session or requests
    resp = None
    for attempt in (1, 2):
        try:
            resp = http.get(FRED_OBSERVATIONS_URL, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as exc:
            # Mesajul excepției conține adresa cu cheia: se păstrează doar tipul.
            if attempt == 2:
                raise FredApiError(f"FRED {code}: {type(exc).__name__} (rețea sau timeout)") from None
            logger.warning("FRED %s: încercarea 1 a eșuat (%s), reîncerc", code, type(exc).__name__)
            sleep(RETRY_WAIT_S)
            continue
        if resp.status_code >= 500 and attempt == 1:
            logger.warning("FRED %s: HTTP %s la încercarea 1, reîncerc", code, resp.status_code)
            sleep(RETRY_WAIT_S)
            continue
        break
    if resp.status_code != 200:
        detail = _fred_message(resp, api_key)
        raise FredApiError(f"FRED {code}: HTTP {resp.status_code}" + (f" — {detail}" if detail else ""))
    try:
        payload = resp.json()
    except ValueError:
        raise FredApiError(f"FRED {code}: răspunsul nu e JSON") from None
    return parse_observations(payload, code)


def key_from_env_or_secrets(secrets_path):
    """Cheia FRED pentru uneltele rulate local (fără Streamlit): variabila de mediu `FRED_API_KEY`, altfel
    `FRED_API_KEY` din `secrets_path` (`.streamlit/secrets.toml`). Lipsă, goală sau fișier ilizibil → None.
    Cheia nu se afișează și nu se loghează."""
    key = (os.environ.get("FRED_API_KEY") or "").strip()
    if key:
        return key
    try:
        with open(secrets_path, "rb") as f:
            key = str(tomllib.load(f).get("FRED_API_KEY") or "").strip()
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logger.info("FRED_API_KEY: %s ilizibil (%s)", secrets_path, type(exc).__name__)
        return None
    return key or None
