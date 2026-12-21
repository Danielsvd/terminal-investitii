"""data/fred_api.py: parsarea răspunsului FRED, reîncercarea doar la 5xx/rețea, cheia absentă din mesajele de eroare.
Fără rețea: sesiunea HTTP e înlocuită cu una falsă. Valori sintetice."""
from datetime import datetime

import pandas as pd
import pytest
import requests

from data.fred_api import FRED_OBSERVATIONS_URL, FredApiError, fetch_series, parse_observations

KEY = "abcdef0123456789abcdef0123456789"   # cheie falsă, 32 de caractere


class FakeResp:
    def __init__(self, status=200, payload=None, text_json=True):
        self.status_code = status
        self._payload = payload
        self._json = text_json

    def json(self):
        if not self._json:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """Întoarce pe rând răspunsurile (sau ridică excepțiile) din `script`; reține parametrii cererilor."""
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params), timeout))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def obs(*pairs):
    return {"observations": [{"date": d, "value": v} for d, v in pairs]}


def no_sleep(_s):
    pass


# --- parse_observations ------------------------------------------------------------------------------------------

def test_parse_valori_float_index_date_si_punct_eliminat():
    ser = parse_observations(obs(("2026-12-01", "4.15"), ("2026-12-02", "."), ("2026-12-03", "4.20")), "DGS10")
    assert list(ser.index) == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-03")]
    assert ser.tolist() == [4.15, 4.20]
    assert ser.dtype == "float64" and ser.name == "DGS10"
    assert 0.0 not in ser.tolist()          # „.” nu devine 0


def test_parse_sortat_dupa_data():
    ser = parse_observations(obs(("2026-03-01", "3"), ("2026-01-01", "1"), ("2026-02-01", "2")), "X")
    assert ser.tolist() == [1.0, 2.0, 3.0]


def test_parse_fara_observatii_serie_goala():
    ser = parse_observations({"observations": []}, "NFCI")
    assert ser.empty and isinstance(ser.index, pd.DatetimeIndex)


def test_parse_raspuns_fara_cheia_observations():
    with pytest.raises(FredApiError):
        parse_observations({"error_code": 400}, "X")


def test_parse_valori_negative_pastrate():
    ser = parse_observations(obs(("2026-11-27", "-0.512")), "NFCI")
    assert ser.iloc[0] == pytest.approx(-0.512)


# --- fetch_series ------------------------------------------------------------------------------------------------

def test_fetch_parametri_cerere():
    sess = FakeSession([FakeResp(200, obs(("2026-11-01", "5.40")))])
    ser = fetch_series("AAA", datetime(2026, 6, 1, 13, 5), datetime(2026, 12, 21, 9, 0), KEY, session=sess)
    url, params, timeout = sess.calls[0]
    assert url == FRED_OBSERVATIONS_URL
    assert params == {"series_id": "AAA", "api_key": KEY, "file_type": "json",
                      "observation_start": "2026-06-01", "observation_end": "2026-12-21"}
    assert timeout == 15
    assert ser.tolist() == [5.40]


def test_fetch_fara_cheie_nu_face_cerere():
    sess = FakeSession([])
    for missing in (None, ""):
        with pytest.raises(FredApiError, match="FRED_API_KEY lipsă"):
            fetch_series("DGS10", "2026-01-01", "2026-12-01", missing, session=sess)
    assert sess.calls == []


def test_fetch_reincearca_o_data_la_5xx():
    sess = FakeSession([FakeResp(503, {}), FakeResp(200, obs(("2026-12-01", "1.5")))])
    waits = []
    ser = fetch_series("DGS3MO", "2026-01-01", "2026-12-01", KEY, session=sess, sleep=waits.append)
    assert len(sess.calls) == 2 and waits == [2]
    assert ser.tolist() == [1.5]


def test_fetch_5xx_de_doua_ori_eroare():
    sess = FakeSession([FakeResp(500, {}), FakeResp(502, {})])
    with pytest.raises(FredApiError, match="HTTP 502"):
        fetch_series("DGS10", "2026-01-01", "2026-12-01", KEY, session=sess, sleep=no_sleep)
    assert len(sess.calls) == 2


@pytest.mark.parametrize("status", [400, 403, 429])
def test_fetch_4xx_fara_reincercare(status):
    sess = FakeSession([FakeResp(status, {"error_code": status, "error_message": "Bad Request."})])
    with pytest.raises(FredApiError, match=f"HTTP {status} — Bad Request."):
        fetch_series("DGS10", "2026-01-01", "2026-12-01", KEY, session=sess, sleep=no_sleep)
    assert len(sess.calls) == 1


def test_fetch_timeout_reincercare_apoi_eroare_fara_cheie_si_adresa():
    leak = f"HTTPSConnectionPool: Read timed out. url={FRED_OBSERVATIONS_URL}?api_key={KEY}"
    sess = FakeSession([requests.Timeout(leak), requests.ConnectionError(leak)])
    with pytest.raises(FredApiError) as info:
        fetch_series("NFCI", "2026-01-01", "2026-12-01", KEY, session=sess, sleep=no_sleep)
    msg = str(info.value)
    assert KEY not in msg and "api_key" not in msg and "stlouisfed" not in msg
    assert "ConnectionError" in msg
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_fetch_timeout_o_data_apoi_reusita():
    sess = FakeSession([requests.Timeout("x"), FakeResp(200, obs(("2026-12-01", "2")))])
    assert fetch_series("X", "2026-01-01", "2026-12-01", KEY, session=sess, sleep=no_sleep).tolist() == [2.0]


def test_fetch_mesajul_fred_cu_cheia_e_mascat():
    sess = FakeSession([FakeResp(400, {"error_message": f"api_key {KEY} is not registered"})])
    with pytest.raises(FredApiError) as info:
        fetch_series("X", "2026-01-01", "2026-12-01", KEY, session=sess)
    assert KEY not in str(info.value) and "***" in str(info.value)


def test_fetch_raspuns_care_nu_e_json():
    sess = FakeSession([FakeResp(200, None, text_json=False)])
    with pytest.raises(FredApiError, match="nu e JSON"):
        fetch_series("X", "2026-01-01", "2026-12-01", KEY, session=sess)


def test_fetch_serie_goala_nu_e_eroare():
    sess = FakeSession([FakeResp(200, {"observations": []})])
    assert fetch_series("X", "2026-01-01", "2026-12-01", KEY, session=sess).empty


def test_app_nu_mai_citeste_fred_prin_pandas_datareader():
    """Regresie: fredgraph.csv e blocat; app.py citește FRED doar prin fred_series → data/fred_api.py."""
    from pathlib import Path
    src = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert "DataReader(" not in src
    assert "fred_api.fetch_series(code, start, end, fred_api_key())" in src
