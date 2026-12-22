"""analytics/llm_guard.py: extragerea numerelor RO/EN, verificatorul de numere (G1–G3, toleranța de rotunjire),
datele, citatele și pachetul de date. Valori sintetice."""
import math

import pytest

from analytics.llm_guard import (
    NA_TEXT, extract_numbers, fact_pack, normalize_quote, pack_to_text, parse_number_candidates,
    verify_numbers, verify_quotes,
)


def texts(tokens):
    return [t.text for t in tokens]


# ---------- parse_number_candidates ----------

@pytest.mark.parametrize("raw, expected", [
    ("42", [(42.0, 0)]),
    ("4,99", [(4.99, 2)]),                       # RO zecimal
    ("4.99", [(4.99, 2)]),                       # EN zecimal
    ("1.234,5", [(1234.5, 1)]),                  # RO cu mii
    ("1,234.5", [(1234.5, 1)]),                  # EN cu mii
    ("1.234.567", [(1234567.0, 0)]),             # RO mii, fără zecimale
    ("1,234,567", [(1234567.0, 0)]),             # EN mii, fără zecimale
    ("1.234", [(1.234, 3), (1234.0, 0)]),        # G1: ambele citiri
    ("126,899", [(126.899, 3), (126899.0, 0)]),  # G1: ambele citiri
    ("12.34.5", []),                             # invalid
    ("1,2.3,4", []),                             # invalid
    ("1\u00a0234,5", [(1234.5, 1)]),             # spațiu fix ca separator de mii
    ("1\u202f234", [(1234.0, 0)]),
])
def test_parse_number_candidates(raw, expected):
    got = parse_number_candidates(raw)
    assert len(got) == len(expected)
    for (v, d), (ev, ed) in zip(got, expected):
        assert math.isclose(v, ev) and d == ed


# ---------- extract_numbers ----------

def test_extrage_procente_pp_unitati_si_semn():
    toks = extract_numbers("CPI 3,73%, panta −0,5 pp, M2 4,2 mld. și +1,5%.")
    assert texts(toks) == ["3,73%", "−0,5 pp", "4,2 mld.", "+1,5%"]
    assert [t.unit for t in toks] == ["%", "pp", "mld.", "%"]
    assert math.isclose(toks[1].candidates[0][0], -0.5)
    assert math.isclose(toks[3].candidates[0][0], 1.5)


def test_punctul_de_final_de_propozitie_nu_e_zecimal():
    assert texts(extract_numbers("Randamentul e 4,99. Apoi 7.")) == ["4,99", "7"]


def test_cifrele_lipite_de_litere_nu_sunt_numere():
    assert extract_numbers("Q3, DGS10, 10Y, 3L, H2O") == []


def test_ani_si_date():
    toks = extract_numbers("În 2026, pe 21.12.2026, seria 2026-11 și ziua 2026-12-17; 21.12")
    kinds = [(t.text, t.kind) for t in toks]
    assert kinds == [("2026", "year"), ("21.12.2026", "date"), ("2026-11", "date"),
                     ("2026-12-17", "date"), ("21.12", "daymonth")]
    assert toks[1].when == (2026, 12, 21)
    assert toks[2].when == (2026, 11)
    assert toks[4].when == (12, 21)


def test_data_invalida_nu_e_data():
    toks = extract_numbers("31.02.2026")
    assert all(t.kind != "date" for t in toks)


def test_an_cu_unitate_sau_negativ_e_numar():
    toks = extract_numbers("2026% și -2026")
    assert [t.kind for t in toks] == ["number", "number"]


# ---------- fact_pack / pack_to_text ----------

def test_fact_pack_pastreaza_lipsa_ca_none():
    pack = fact_pack({"a": 1.5, "b": None, "c": float("nan"),
                      "d": {"valoare": 4.81, "unitate": "%", "data": "21.12.2026"}})
    assert pack["a"] == {"valoare": 1.5, "unitate": None, "data": None}
    assert pack["b"]["valoare"] is None
    assert pack["c"]["valoare"] is None
    assert pack["d"] == {"valoare": 4.81, "unitate": "%", "data": "2026-12-21"}


def test_fact_pack_numpy_si_pandas():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pack = fact_pack({"i": np.int64(3), "f": np.float64(2.5), "n": np.nan, "na": pd.NA,
                      "t": {"valoare": 1, "data": pd.Timestamp("2026-12-18")}})
    assert pack["i"]["valoare"] == 3 and type(pack["i"]["valoare"]) is int
    assert pack["f"]["valoare"] == 2.5
    assert pack["n"]["valoare"] is None
    assert pack["na"]["valoare"] is None
    assert pack["t"]["data"] == "2026-12-18"


def test_fact_pack_cheie_invalida():
    with pytest.raises(ValueError):
        fact_pack({"": 1})
    with pytest.raises(ValueError):
        fact_pack({3: 1})


def test_pack_to_text_na():
    pack = fact_pack({"vix": {"valoare": 15.2, "data": "2026-12-21"}, "sahm": None,
                      "cpi": {"valoare": 3.73, "unitate": "%"}})
    assert pack_to_text(pack) == f"vix = 15.2 (2026-12-21)\nsahm = {NA_TEXT}\ncpi = 3.73 %"


# ---------- verify_numbers ----------

PACK = fact_pack({
    "dgs10": {"valoare": 4.99, "unitate": "%", "data": "2026-12-18"},
    "dgs2": 4.81,
    "panta": 0.18,
    "delta_3l": -0.5,
    "total_lei": 126899.4,
    "lipsa": None,
    "eticheta": "PROFIL 70 · TREND 40",
})


def uncovered(text, allowed=()):
    return texts(verify_numbers(text, PACK, allowed))


def test_toate_acoperite_ro_si_en():
    assert uncovered("DGS10 4,99% − DGS2 4,81 = 0,18 pp; în engleză 4.99 și 0.18.") == []


def test_numar_inventat_e_prins():
    assert uncovered("DGS10 e 5,12%, iar DGS2 4,81.") == ["5,12%"]


def test_toleranta_de_rotunjire():
    assert uncovered("4,8 și 5 și 0,2") == []            # 4,81→4,8; 4,99→5; 0,18→0,2
    assert uncovered("4,98") == ["4,98"]                  # 4,99 scris cu 2 zecimale: diferența 0,01 > 0,005
    assert uncovered("126.899 lei") == []                 # G1: citirea RO de mii, rotunjit la leu
    assert uncovered("126.900 lei") == ["126.900"]        # 126899,4 nu se rotunjește la 126900 cu 0 zecimale


def test_g1_citirea_en_a_aceluiasi_text():
    pack = fact_pack({"x": 1.234})
    assert texts(verify_numbers("1.234", pack)) == []     # citirea zecimală
    pack = fact_pack({"x": 1234})
    assert texts(verify_numbers("1.234", pack)) == []     # citirea de mii


def test_g3_fara_conversii_automate():
    pack = fact_pack({"cpi": 0.0373, "pib": 4.2e9})
    assert texts(verify_numbers("CPI 3,73%, PIB 4,2 mld.", pack)) == ["3,73%", "4,2 mld."]


def test_valoarea_absoluta_semnul_nu_e_verificat():
    assert uncovered("a scăzut cu 0,5 pp") == []          # delta_3l = −0,5
    assert uncovered("−0,5") == []


def test_lipsa_nu_acopera_nimic():
    pack = fact_pack({"lipsa": None, "nan": float("nan")})
    assert texts(verify_numbers("0 și 1", pack)) == ["0", "1"]   # None/NaN nu devin 0 sau 1


def test_intregii_au_toleranta_de_o_jumatate():
    # limită asumată a regulii de rotunjire: un întreg scris fără zecimale e acoperit de orice valoare la ±0,5
    assert uncovered("0") == []                           # 0,18 → 0
    assert uncovered("1") == []                           # |−0,5| → 1 (jumătatea se rotunjește în sus)


def test_numerele_din_textele_pachetului_sunt_acoperite():
    assert uncovered("profilul 70 și trendul 40") == []


def test_g2_contextul_doar_prin_allowed():
    text = "S&P 500 peste SMA 50/200, momentum 12-1, pe 3 luni"
    assert uncovered(text) == ["500", "50", "200", "12", "3"]   # „1” e acoperit de |−0,5| (rotunjire)
    assert uncovered(text, allowed=(500, 50, 200, 12, 1, 3)) == []


def test_date_si_ani_fata_de_datele_pachetului():
    assert uncovered("la 18.12.2026, în 2026, pe 18.12, luna 2026-12") == []
    assert uncovered("la 19.12.2026") == ["19.12.2026"]
    assert uncovered("în 2025") == ["2025"]
    assert uncovered("pe 19.12") == ["19.12"]


def test_text_gol():
    assert verify_numbers("", PACK) == []
    assert verify_numbers(None, PACK) == []


# ---------- citate ----------

SOURCE = "Fed menține dobânda: „Inflația rămâne ridicată”, a spus Powell.\nPiețele   au scăzut."


def test_citat_literal_cu_normalizare():
    assert verify_quotes(['"Inflația rămâne ridicată"', "Piețele au scăzut.", "Fed menține dobânda"], SOURCE) == []


def test_citat_modificat_e_respins():
    bad = ["inflația rămâne ridicată",            # literă mică
           "Inflatia ramane ridicata",            # fără diacritice
           "Piețele au scăzut puternic",          # cuvânt adăugat
           "", None]
    assert verify_quotes(bad, SOURCE) == bad


def test_normalize_quote_nfc():
    decomposed = "Pie\u0163ele".replace("\u0163", "t\u0327")   # ţ descompus
    assert normalize_quote(decomposed) == normalize_quote("Pie\u0163ele")


# ---------- „K” = mii (J3, 22.12.2026): NFP, ADP, JOLTS se afișează „+412K” ----------

def test_k_e_unitate_de_mii():
    toks = extract_numbers("NFP +412K, ADP −19K, dar nu DGS10, Q3 sau 10-K.")
    assert [(t.text, t.unit) for t in toks if t.unit] == [("+412K", "K"), ("−19K", "K")]
    assert [t.candidates[0][0] for t in toks if t.unit] == [412.0, -19.0]


def test_k_inventat_e_prins_si_forma_cu_mii_e_acoperita():
    pack = fact_pack({"barometru.nfp": "+412K"})
    assert [t.text for t in verify_numbers("NFP a crescut cu 999K", pack)] == ["999K"]
    assert verify_numbers("NFP a crescut cu 412K, adică 412 mii", pack) == []
