"""data/source_guard.py: pauza de 15 minute după un eșec, copia de rezervă, nota despre copii. Ceas fals, valori sintetice."""
import pandas as pd
import pytest

from data import source_guard as sg

T0 = 1_766_300_000.0          # un moment fix (epoch)
SER = pd.Series([4.1, 4.2], index=pd.to_datetime(["2026-11-01", "2026-12-01"]))
COPY = pd.Series([3.9, 4.0], index=pd.to_datetime(["2026-10-01", "2026-11-01"]))


@pytest.fixture(autouse=True)
def _clean():
    sg.reset()
    yield
    sg.reset()


class Fetcher:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_succes_fara_nota():
    f = Fetcher(SER)
    ser, note = sg.fetch_with_fallback("FRED X", f, lambda: COPY, now=T0)
    assert ser is SER and note is None and sg.copies_in_use() == []


def test_esec_cu_copie_intoarce_copia_si_nota():
    f = Fetcher(TimeoutError("read timed out"))
    ser, note = sg.fetch_with_fallback("BCE K", f, lambda: COPY, now=T0)
    assert ser is COPY and "TimeoutError" in note
    assert sg.copies_in_use() == [("BCE K", "2026-11-01", "TimeoutError: read timed out")]


def test_esec_fara_copie_ridica_sourceunavailable():
    f = Fetcher(ValueError("FRED X: fără observații"))
    with pytest.raises(sg.SourceUnavailable, match="fără copie salvată"):
        sg.fetch_with_fallback("FRED X", f, lambda: None, now=T0)


def test_copie_goala_tratata_ca_lipsa():
    f = Fetcher(TimeoutError("x"))
    with pytest.raises(sg.SourceUnavailable):
        sg.fetch_with_fallback("FRED X", f, lambda: pd.Series(dtype="float64"), now=T0)


def test_pauza_15_minute_fara_cerere_in_retea():
    f = Fetcher(TimeoutError("x"), SER)
    sg.fetch_with_fallback("BCE K", f, lambda: COPY, now=T0)
    ser, note = sg.fetch_with_fallback("BCE K", f, lambda: COPY, now=T0 + 14 * 60)
    assert f.calls == 1 and ser is COPY and note is not None        # în pauză: nicio cerere nouă
    ser, note = sg.fetch_with_fallback("BCE K", f, lambda: COPY, now=T0 + 15 * 60)
    assert f.calls == 2 and ser is SER and note is None             # după 15 min: se reîncearcă
    assert sg.copies_in_use() == []                                 # succesul șterge nota


def test_pauza_fara_copie_ridica_sourcecooling_cu_ora():
    f = Fetcher(TimeoutError("x"))
    with pytest.raises(sg.SourceUnavailable):
        sg.fetch_with_fallback("FRED X", f, lambda: None, now=T0)
    with pytest.raises(sg.SourceCooling, match=r"următoarea încercare după \d\d:\d\d"):
        sg.fetch_with_fallback("FRED X", f, lambda: None, now=T0 + 60)
    assert f.calls == 1


def test_pauza_nu_se_prelungeste_cand_e_deja_in_pauza():
    f = Fetcher(TimeoutError("x"), SER)
    sg.fetch_with_fallback("K", f, lambda: COPY, now=T0)
    sg.fetch_with_fallback("K", f, lambda: COPY, now=T0 + 10 * 60)   # în pauză: nu mută momentul eșecului
    assert sg.retry_at("K", now=T0 + 10 * 60) == T0 + 15 * 60
    ser, _ = sg.fetch_with_fallback("K", f, lambda: COPY, now=T0 + 15 * 60)
    assert ser is SER


def test_chei_independente():
    sg.record_failure("A", TimeoutError("x"), now=T0)
    f = Fetcher(SER)
    ser, note = sg.fetch_with_fallback("B", f, lambda: COPY, now=T0 + 1)
    assert ser is SER and sg.retry_at("A", now=T0 + 1) is not None and sg.retry_at("B", now=T0 + 1) is None


def test_check_si_record_pentru_cursurile_bce():
    sg.record_failure("BCE EXR", ConnectionError("503"), now=T0)
    with pytest.raises(sg.SourceCooling):
        sg.check("BCE EXR", now=T0 + 5)
    sg.check("BCE EXR", now=T0 + 15 * 60)       # pauza a expirat: nu ridică
    sg.record_success("BCE EXR")
    assert sg.retry_at("BCE EXR", now=T0) is None


def test_ecb_copia_restaurata_cu_index_text(tmp_path, monkeypatch):
    """Copia BCE salvată ca dată revine cu indexul text al citirii din rețea (lunar „AAAA-LL”, zilnic „AAAA-LL-ZZ”)."""
    from data import series_store as ss
    monkeypatch.setenv(ss.STORE_ENV, str(tmp_path))
    monthly = pd.Series({"2026-10": 3.21, "2026-11": 3.293})
    daily = pd.Series({"2026-12-22": 2.5, "2026-12-23": 2.75})
    assert ss.save_series("BCE_IRS/M.DE.L.L40.CI.0000.EUR.N.Z_30", monthly)
    assert ss.save_series("BCE_FM/B.U2.EUR.4F.KR.DFR.LEV_600", daily)
    m = ss.load_series("BCE_IRS/M.DE.L.L40.CI.0000.EUR.N.Z_30")
    d = ss.load_series("BCE_FM/B.U2.EUR.4F.KR.DFR.LEV_600")
    # aceeași transformare ca _ecb_saved din app.py
    assert list(m.index.strftime("%Y-%m")) == ["2026-10", "2026-11"] and m.tolist() == [3.21, 3.293]
    assert list(d.index.strftime("%Y-%m-%d")) == ["2026-12-22", "2026-12-23"] and d.tolist() == [2.5, 2.75]


def test_app_paza_aplicata_pe_fred_si_bce():
    """Regresie: seriile FRED și BCE trec prin source_guard; Barometrul nu mai are cache propriu de 24 h."""
    from pathlib import Path
    src = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert 'source_guard.fetch_with_fallback(f"FRED {code}"' in src
    assert 'source_guard.fetch_with_fallback(f"BCE {key}"' in src
    assert 'source_guard.check(f"BCE {key}")' in src
    assert "@st.cache_data(ttl=86400)\r\ndef get_fred_macro_data" not in src
    assert "_pg_sources.warning" in src


def test_notice_separa_copia_de_lipsa():
    assert sg.notice(T0) is None
    err = RuntimeError("504 Server Error: Gateway Time-out for url: https://exemplu/x")
    sg.fetch_with_fallback("BCE HICP/M.RO.N.000000.4D0.ANR", Fetcher(err), lambda: COPY, now=T0)
    with pytest.raises(sg.SourceUnavailable):
        sg.fetch_with_fallback("BCE IRS/M.DE.L.L40.CI.0000.EUR.N.Z", Fetcher(TimeoutError("read timed out")),
                               lambda: None, now=T0)
    assert sg.notice(T0 + 1) == (
        "⚠️ Surse care nu răspund acum. Din ultima copie bună: inflația HICP România (date până la 2026-11-01, eroare 504). "
        "Fără copie, apar N/A: Bund 10 ani (BCE) (fără răspuns la timp). Se reîncearcă automat după 15 minute.")
    assert sg.failed_without_copy(T0 + sg.COOLDOWN_S) == []          # după pauză nu se mai afirmă nimic despre ea


def test_short_reason():
    assert sg.short_reason("HTTPError: 504 Server Error: Gateway Time-out for url: x") == "eroare 504"
    assert sg.short_reason("ReadTimeout: HTTPSConnectionPool(...): Read timed out.") == "fără răspuns la timp"
    assert sg.short_reason("ConnectionError: x") == "conexiune eșuată"
    assert sg.short_reason("ValueError: BCE K: fără observații") == "ValueError"


def test_record_copy_scoate_seria_din_lipsa():
    sg.record_failure("BCE EXR/X", RuntimeError("503 Server Error"), now=T0)
    assert [k for k, _ in sg.failed_without_copy(T0 + 1)] == ["BCE EXR/X"]
    sg.record_copy("BCE EXR/X", COPY)
    assert sg.failed_without_copy(T0 + 1) == [] and sg.copies_in_use()[0][:2] == ("BCE EXR/X", "2026-11-01")


# ---------- app._ecb_rate_series_net: o singură reîncercare, doar la 5xx ----------

def _load_ecb_net(statuses, calls, sleeps):
    """Funcția din app.py, extrasă cu ast (app.py nu se poate importa fără Streamlit), cu rețea falsă."""
    import ast
    import logging
    import types
    from pathlib import Path
    tree = ast.parse(Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_ecb_rate_series_net")
    fn.decorator_list = []

    def get(url, params, timeout):
        calls.append(url)
        code = statuses.pop(0)
        if isinstance(code, Exception):
            raise code

        def raise_for_status():
            if code >= 400:
                raise RuntimeError(f"{code} Server Error")
        return types.SimpleNamespace(status_code=code, text="x", raise_for_status=raise_for_status)
    ns = {"requests": types.SimpleNamespace(get=get), "ECB_DATA_URL": "u/{key}", "logger": logging.getLogger("t"),
          "time": types.SimpleNamespace(sleep=sleeps.append), "parse_ecb_series": lambda t: SER,
          "series_store": types.SimpleNamespace(save_series=lambda *a: True)}
    exec(compile(ast.Module([fn], []), "app.py", "exec"), ns)
    return ns["_ecb_rate_series_net"]


@pytest.mark.parametrize("statuses,n_calls,ok", [
    ([200], 1, True), ([504, 200], 2, True), ([504, 504], 2, False), ([404], 1, False), ([TimeoutError("t")], 1, False)])
def test_bce_reincearca_o_data_doar_la_5xx(statuses, n_calls, ok):
    calls, sleeps = [], []
    fn = _load_ecb_net(list(statuses), calls, sleeps)
    if ok:
        assert fn("K", 30) is SER
    else:
        with pytest.raises((RuntimeError, TimeoutError)):
            fn("K", 30)
    assert len(calls) == n_calls and sleeps == [3] * (n_calls - 1)
