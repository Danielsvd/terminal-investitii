"""data/series_store.py: salvarea și citirea ultimei versiuni bune a unei serii (valori sintetice)."""
import pandas as pd
import pytest

from data import series_store as ss


def test_save_load_dus_intors(tmp_path):
    ser = pd.Series([5.2500, 5.2546, 5.2525], index=pd.to_datetime(["2026-09-08", "2026-09-09", "2026-09-10"]))
    assert ss.save_series("EXR/D.RON.EUR.SP00.A", ser, tmp_path) is True
    assert (tmp_path / "EXR_D.RON.EUR.SP00.A.csv").exists()               # „/” din cheie nu creează subdirectoare
    back = ss.load_series("EXR/D.RON.EUR.SP00.A", tmp_path)
    assert list(back.index) == list(ser.index)
    assert back.tolist() == pytest.approx(ser.tolist())


def test_load_lipsa_sau_stricat(tmp_path):
    assert ss.load_series("nu-exista", tmp_path) is None
    (tmp_path / "rau.csv").write_text("fara,antet\n1,2\n")
    assert ss.load_series("rau", tmp_path) is None                        # fără coloanele date/value
    (tmp_path / "gol.csv").write_text("date,value\n2026-01-01,abc\n")
    assert ss.load_series("gol", tmp_path) is None                        # nicio valoare numerică


def test_save_goala_nu_scrie(tmp_path):
    assert ss.save_series("x", pd.Series(dtype="float64"), tmp_path) is False
    assert ss.save_series("x", None, tmp_path) is False
    assert not list(tmp_path.iterdir())


def test_store_dir_din_mediu(tmp_path, monkeypatch):
    monkeypatch.setenv(ss.STORE_ENV, str(tmp_path / "rezerva"))
    assert ss.store_dir() == tmp_path / "rezerva"


def test_lunile_text_se_salveaza_in_orice_zi(tmp_path, recwarn):
    """Lunile „AAAA-LL” (BCE) au formatul spus explicit: pe 31 ale lunii pandas nu îl putea ghici (31.12.2026)."""
    import datetime as dt
    for index in (["2025-09", "2025-10"], ["2025-11-07", "2025-11-10"], pd.to_datetime(["2025-09-01", "2025-10-01"]),
                  [dt.date(2025, 9, 1), dt.date(2025, 10, 1)]):
        assert ss.save_series("x", pd.Series([1.0, 2.0], index=index), tmp_path)
        expected = [str(i)[:10] if len(str(i)) > 7 else f"{i}-01" for i in index]
        assert ss.load_series("x", tmp_path).index.strftime("%Y-%m-%d").tolist() == expected
    assert not [w for w in recwarn if "infer format" in str(w.message)]
