"""Uneltele de backtest pe API-ul oficial FRED (21.12.2026): cheia din mediu sau din secrets.toml, cererea corectă,
cache-ul (același format ca înainte) și serie goală la eroare. Fără rețea: fetch_series e înlocuit. Valori sintetice."""
import pandas as pd
import pytest

from data import fred_api
from data.fred_api import FredApiError, key_from_env_or_secrets
import tools.backtest_fundamental as tbf
import tools.backtest_idei as tbi

KEY = "abcdef0123456789abcdef0123456789"   # cheie falsă


@pytest.fixture
def secrets(tmp_path):
    def write(text):
        p = tmp_path / "secrets.toml"
        p.write_text(text, encoding="utf-8")
        return p
    return write


def test_cheia_din_mediu_are_prioritate(monkeypatch, secrets):
    monkeypatch.setenv("FRED_API_KEY", f"  {KEY}  ")
    assert key_from_env_or_secrets(secrets('FRED_API_KEY = "altceva"\n')) == KEY


def test_cheia_din_secrets_cand_lipseste_din_mediu(monkeypatch, secrets):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert key_from_env_or_secrets(secrets(f'FRED_API_KEY = "{KEY}"\n[gcp_service_account]\ntype = "x"\n')) == KEY


@pytest.mark.parametrize("text", ['FRED_API_KEY = ""\n', 'FRED_API_KEY = "   "\n', 'ALTA = "x"\n', "nu e [toml"])
def test_cheie_goala_lipsa_sau_fisier_invalid_e_none(monkeypatch, secrets, text):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert key_from_env_or_secrets(secrets(text)) is None


def test_fara_fisier_si_fara_mediu_e_none(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert key_from_env_or_secrets(tmp_path / "lipsa.toml") is None


def _fake_fetch(calls, ser=None, err=None):
    def fetch(code, start, end, key):
        calls.append((code, pd.Timestamp(start), key))
        if err:
            raise err
        return ser.rename(code)
    return fetch


@pytest.mark.parametrize("mod, fn, code, start, fname", [
    (tbf, lambda r: tbf.download_fred("AAA", r), "AAA", "2005-01-01", "FRED_AAA.csv"),
    (tbi, lambda r: tbi.download_cash(refresh=r), "DGS3MO", "1995-01-01", "fred_DGS3MO.csv"),
])
def test_descarcare_cache_si_recitire(monkeypatch, tmp_path, mod, fn, code, start, fname):
    monkeypatch.setattr(mod, "CACHE", tmp_path)
    monkeypatch.setenv("FRED_API_KEY", KEY)
    ser = pd.Series([4.81, 4.85, 4.90], index=pd.DatetimeIndex(["2026-09-01", "2026-10-01", "2026-11-01"], name="DATE"))
    calls = []
    monkeypatch.setattr(fred_api, "fetch_series", _fake_fetch(calls, ser))
    got = fn(True)
    assert calls == [(code, pd.Timestamp(start), KEY)]
    assert got.tolist() == [4.81, 4.85, 4.90]
    assert (tmp_path / fname).exists()
    head = (tmp_path / fname).read_text().splitlines()[0]
    assert head == f"DATE,{code}"                       # același antet ca vechiul cache pandas_datareader
    again = fn(False)                                   # din cache: nicio cerere nouă
    assert len(calls) == 1
    assert again.tolist() == [4.81, 4.85, 4.90] and list(again.index) == list(ser.index)


@pytest.mark.parametrize("mod, fn, fname", [
    (tbf, lambda: tbf.download_fred("AAA", True), "FRED_AAA.csv"),
    (tbi, lambda: tbi.download_cash(refresh=True), "fred_DGS3MO.csv"),
])
def test_eroare_da_serie_goala_fara_cheie_in_mesaj(monkeypatch, tmp_path, capsys, mod, fn, fname):
    monkeypatch.setattr(mod, "CACHE", tmp_path)
    monkeypatch.setenv("FRED_API_KEY", KEY)
    monkeypatch.setattr(fred_api, "fetch_series", _fake_fetch([], err=FredApiError("FRED X: HTTP 400 — Bad Request")))
    got = fn()
    assert got.empty
    assert not (tmp_path / fname).exists()
    out = capsys.readouterr().out
    assert "HTTP 400" in out and KEY not in out


def test_fara_cheie_mesaj_clar_si_serie_goala(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tbf, "CACHE", tmp_path)
    monkeypatch.setattr(tbf, "ROOT", tmp_path)          # fără .streamlit/secrets.toml
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert tbf.download_fred("AAA", True).empty         # fetch_series real: fără cheie, fără rețea
    assert "FRED_API_KEY lipsă" in capsys.readouterr().out
