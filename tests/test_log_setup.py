"""data/log_setup.py: jurnalul cu oră și nivel (o singură dată) și timpul surselor externe. Fără rețea."""
import io
import logging
from pathlib import Path

import pytest

from data import log_setup as ls


@pytest.fixture
def root():
    lg = logging.getLogger("test_root_izolat")
    lg.handlers[:] = []
    lg.setLevel(logging.NOTSET)
    lg.propagate = False
    yield lg
    lg.handlers[:] = []


def test_handler_o_singura_data_cu_nivel_si_modul(root):
    buf = io.StringIO()
    h1 = ls.setup_logging(root, buf)
    h2 = ls.setup_logging(root, buf)          # al doilea rerun Streamlit: nimic nou
    ours = [h for h in root.handlers if getattr(h, "_terminal_handler", False)]   # pytest își poate adăuga ale lui
    assert h1 is h2 and ours == [h1] and root.level == logging.WARNING
    child = root.getChild("app")
    child.warning("FRED %s: test", "DGS10")
    line = buf.getvalue().strip()
    assert " WARNING [test_root_izolat.app] FRED DGS10: test" in line
    assert line[:4].isdigit() and line[4] == "-"           # începe cu data


def test_nivelul_info_nu_trece_in_afara_de_timing(root):
    buf = io.StringIO()
    ls.setup_logging(root, buf)
    root.getChild("altceva").info("zgomot")
    assert buf.getvalue() == ""


def test_ora_e_a_romaniei():
    # 21.12.2026 10:00 UTC = 12:00 la București (iarna, UTC+2)
    import calendar
    ts = calendar.timegm((2026, 12, 21, 10, 0, 0))
    assert ls._ro_time(ts)[3] == 12


class Clock:
    def __init__(self, *values):
        self.values = list(values)

    def __call__(self):
        return self.values.pop(0)


class Rec(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def _logger():
    lg = logging.getLogger("test_timing_izolat")
    lg.handlers[:] = []
    rec = Rec()
    lg.addHandler(rec)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    return lg, rec


def test_cerere_lenta_se_noteaza_rezultat_neschimbat():
    lg, rec = _logger()
    f = ls.timed_source(lambda code, days=800: [code, days], clock=Clock(0.0, 15.4), logger=lg)
    assert f("DGS10", days=4400) == ["DGS10", 4400]
    assert rec.msgs == ["sursă <lambda>('DGS10', days=4400): 15.4 s"]


def test_cerere_rapida_nu_se_noteaza():
    lg, rec = _logger()

    @ls.timed_source(clock=Clock(0.0, 0.3), logger=lg)
    def get_vix_last():
        return 17.2
    assert get_vix_last() == 17.2 and rec.msgs == [] and get_vix_last.__name__ == "get_vix_last"


def test_esecul_se_noteaza_si_urca_mai_departe():
    lg, rec = _logger()

    @ls.timed_source(clock=Clock(0.0, 40.1), logger=lg)
    def _ecb_fx_daily(key, start):
        raise TimeoutError("read timed out")
    with pytest.raises(TimeoutError):
        _ecb_fx_daily("EXR/D.RON.EUR.SP00.A", "2006-01-01")
    assert rec.msgs == ["sursă _ecb_fx_daily('EXR/D.RON.EUR.SP00.A', '2006-01-01'): 40.1 s, EȘEC TimeoutError"]


def test_cheia_nu_ajunge_in_jurnal():
    lg, rec = _logger()

    @ls.timed_source(clock=Clock(0.0, 2.0), logger=lg)
    def _fred_calendar_cached(start_iso, end_iso, _api_key):
        return []
    _fred_calendar_cached("2026-12-21", "2027-01-03", "abcdef0123456789abcdef0123456789")
    _fred_calendar_cached.__wrapped__   # functools.wraps păstrează funcția (cheia de cache Streamlit)
    lg2, rec2 = _logger()

    @ls.timed_source(clock=Clock(0.0, 2.0), logger=lg2)
    def g(x, api_key=None, _secret=None):
        return x
    g("A", api_key="SECRET1", _secret="SECRET2")
    assert "abcdef0123456789" not in rec.msgs[0] and "SECRET" not in rec2.msgs[0]


def test_app_configureaza_jurnalul_si_masoara_sursele():
    src = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert "setup_logging()" in src
    for name in ("_fred_rate_series_net", "_ecb_rate_series_net", "_ecb_fx_daily", "get_crossasset_yahoo"):
        assert f"@timed_source\ndef {name}(" in src, name   # read_text: CRLF → \n
    assert "Piață globală: pagina a rulat în" in src
