"""Interpretarea Barometrului FED: un indicator lipsă nu mai e 0 (regula se sare)."""
import pandas as pd

from analytics.macro import interpret_fred


def _df(rows):
    return pd.DataFrame([{"_simbol": k, "Valoare Curentă": v, "_change_raw": c, "_yoy": y} for k, v, c, y in rows])


def test_somaj_lipsa_nu_declanseaza_goldilocks():
    # înainte: UNRATE lipsă = 0 < 4 → „GOLDILOCKS” cu PCE 0,1 și retail +0,4
    out = interpret_fred(_df([("PCEPILFE", 125.0, 0.1, None), ("RSAFS", 720000.0, 0.4, None)]))
    assert not any("GOLDILOCKS" in b for b in out)
    assert any("șomaj" in b and "Fără date" in b for b in out)


def test_goldilocks_cu_date_complete():
    out = interpret_fred(_df([("UNRATE", 3.8, -0.1, None), ("PCEPILFE", 125.0, 0.1, None), ("RSAFS", 720000.0, 0.4, None)]))
    assert any("GOLDILOCKS" in b for b in out)


def test_inflatie_si_dobanda_reala():
    out = interpret_fred(_df([("PCEPILFE", 125.0, 0.3, None)]))
    assert any("INFLAȚIE REZISTENTĂ" in b for b in out)
    out2 = interpret_fred(_df([("PCEPILFE", 125.0, 0.1, None), ("FEDFUNDS", 5.3, 0.0, None), ("CPIAUCSL", 320.0, 0.2, 3.0)]))
    assert any("DOBÂNZI REALE MARI" in b and "2,3%" in b for b in out2)    # 5,3 − 3,0


def test_somaj_in_crestere():
    out = interpret_fred(_df([("UNRATE", 4.3, 0.2, None)]))
    assert any("ȘOMAJ ÎN CREȘTERE" in b for b in out)


def test_gol():
    assert interpret_fred(pd.DataFrame()) == []


def test_somaj_in_crestere_nu_mai_pretinde_regula_sahm():
    out = interpret_fred(_df([("UNRATE", 4.3, 0.2, None)]))
    b = next(x for x in out if "ȘOMAJ ÎN CREȘTERE" in x)
    assert "mai sensibilă decât regula Sahm" in b
    assert not any("REGULA SAHM" in x for x in out)          # fără SAHMREALTIME nu se dă verdict Sahm
    assert any("regula Sahm" in x and "Fără date" in x for x in out)


def test_regula_sahm_declansata_la_prag():
    out = interpret_fred(_df([("SAHMREALTIME", 0.50, 0.10, None)]))      # exact pragul 0,50 → declanșat
    assert any("REGULA SAHM DECLANȘATĂ" in b and "0,50 pp" in b for b in out)


def test_regula_sahm_zona_de_atentie():
    out = interpret_fred(_df([("SAHMREALTIME", 0.37, 0.04, None)]))
    assert any("SE APROPIE DE PRAG" in b and "0,37 pp" in b for b in out)
    assert not any("DECLANȘATĂ" in b for b in out)


def test_regula_sahm_sub_zona_fara_mesaj():
    out = interpret_fred(_df([("SAHMREALTIME", 0.13, 0.0, None)]))
    assert not any("REGULA SAHM" in b for b in out)


# --- P15 (27.12.2026): textele spun valoarea și pragul, fără cauze presupuse ---------------------------------------

def test_inflatie_rezistenta_arata_valorile():
    out = interpret_fred(_df([("PCEPILFE", 131.71, 0.25, None), ("CPILFESL", 340.73, 0.24, None)]))    # datele din 27.12.2026
    b = next(x for x in out if "INFLAȚIE REZISTENTĂ" in x)
    assert "Core PCE +0,25% pe lună (prag +0,2%), Core CPI +0,24% pe lună (prag +0,3%)" in b
    assert round((1.02 ** (1 / 12) - 1) * 100, 2) == 0.17 and "+0,17% pe lună" in b
    out = interpret_fred(_df([("CPILFESL", 340.73, 0.35, None)]))
    assert any("INFLAȚIE REZISTENTĂ:** Core CPI +0,35%" in x for x in out)


def test_fara_formularile_vechi():
    rows = [("PCEPILFE", 1, 0.3, None), ("CPILFESL", 1, 0.4, None), ("PAYEMS", 1, 250, None), ("ADPMNUSNERSA", 1, 50, None),
            ("JTSJOL", 1, -500, None), ("RSAFS", 1, 0.8, None), ("UMCSENT", 1, -3, None), ("HOUST", 1, -4, None), ("INDPRO", 1, -0.5, None)]
    txt = " ".join(interpret_fred(_df(rows)) + interpret_fred(_df([("HOUST", 1, 3, None)])))
    for label in ("DIVERGENȚĂ PRIVAT-STAT", "LOCURILOR DE MUNCĂ VACANTE", "ÎN SENS OPUS", "FRÂNĂ INDUSTRIALĂ", "CONSTRUCȚII ÎN CREȘTERE"):
        assert label in txt, label
    for old in ("val inflaționar", "ciclu târziu", "susținute de sectorul public", "planurile de angajare", "în ciuda dobânzilor"):
        assert old not in txt, old
