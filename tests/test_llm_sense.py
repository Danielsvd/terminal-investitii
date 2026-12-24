"""Sensul lățimii pieței față de semnul din date (23.12.2026). Valori sintetice."""
from datetime import datetime

import pytest

from analytics.llm_market import SYSTEM_PROMPT, validate_answer
from analytics.llm_sense import PAIRS, small_cap_issues, width_sense_issues
from analytics.market_page import TABLES
from analytics.market_snapshot import PageSnapshot
from data.llm_job import Interpretation
from ui.llm_box import answer_html

FACTS = {"latime.rsp_spy_diferenta_3_luni": "+5,4 pp", "latime.rsp_spy_diferenta_12_luni": "+4,2 pp",
         "latime.iwm_spy_diferenta_3_luni": "-1,6 pp", "latime.iwm_spy_diferenta_12_luni": "+2,5 pp"}
RSP3, RSP12 = "RSP / SPY pe 3 luni: +5,4 pp", "RSP / SPY pe 12 luni: +4,2 pp"
IWM3, IWM12 = "IWM / SPY pe 3 luni: -1,6 pp", "IWM / SPY pe 12 luni: +2,5 pp"


@pytest.mark.parametrize("text,expected", [
    # inversări
    ("RSP a rămas în urma SPY cu 5,4 pp pe 3 luni.", [RSP3]),
    ("Pe 12 luni, RSP a rămas în urma SPY cu 4,2 pp, iar IWM a rămas în urma SPY cu 2,5 pp.", [RSP12, IWM12]),
    ("Lățimea e îngustă, cu RSP în urma SPY cu 5,4 pp pe 3 luni.", [RSP3]),
    ("IWM a depășit SPY cu 1,6 pp pe 3 luni.", [IWM3]),
    ("SPY a rămas înaintea lui RSP cu 5,4 pp.", [RSP3]),
    ("RSP a rămas în urma SPY.", [RSP3, RSP12]),
    ("RSP a mers mai slab decât SPY pe 12 luni.", [RSP12]),
    # corecte
    ("RSP (+1,1%) a rămas înaintea lui SPY (-4,3%) cu 5,4 pp pe 3 luni și cu 4,2 pp pe 12 luni.", []),
    ("RSP a depășit SPY cu +5,4 pp pe 3 luni, dar IWM rămâne în urmă cu -1,6 pp.", []),
    ("SPY a rămas în urma RSP cu 5,4 pp.", []),
    ("IWM a rămas în urma SPY.", []),                       # cele două orizonturi au semne diferite: neclar
    # nu sunt afirmații despre pereche
    ("RSP a crescut în urma datelor de inflație.", []),
    ("RSP nu a rămas în urma SPY.", []),
    ("RSP crește. Europa e înaintea SUA cu 9 pp.", []),
    ("", []),
    (None, []),
])
def test_sensul(text, expected):
    assert width_sense_issues(text, FACTS) == expected


def test_lipsa_sau_zero_nu_semnaleaza():
    for value in (None, "0,0 pp"):
        facts = dict.fromkeys(FACTS, value)
        assert width_sense_issues("RSP a rămas în urma SPY.", facts) == []
    assert width_sense_issues("RSP a rămas în urma SPY.", {}) == []


def snapshot():
    s = PageSnapshot(date="18.12.2026")
    title, labels, values = TABLES["latime"]                # aceleași chei ca în pagină
    s.add_table("latime", title, [
        {"Pereche": "RSP / SPY", "Diferență 3 luni": "+5,4 pp", "Diferență 12 luni": "+4,2 pp"},
        {"Pereche": "IWM / SPY", "Diferență 3 luni": "-1,6 pp", "Diferență 12 luni": "+2,5 pp"}], labels, values)
    return s


def test_cheile_exista_in_pagina():
    facts = snapshot().facts()
    assert all(p + h in facts for p in PAIRS.values() for h in ("3_luni", "12_luni"))


def test_verificarea_si_caseta():
    s = snapshot()
    a = {"rezumat": "", "contradictii": [], "de_urmarit": [], "cauze": [], "puncte": [
        {"tema": "Lățime", "text": "RSP a rămas în urma SPY cu 5,4 pp pe 3 luni.",
         "fapte": ["latime.rsp_spy_diferenta_3_luni"]}]}
    v = validate_answer(a, s)
    assert not v.ok and v.badge() == "⚠️ 1 afirmații cu sensul contrazis de date"
    html = answer_html(Interpretation(s, v, "m", datetime(2026, 12, 18), 1.0))
    assert "RSP a rămas în urma SPY" in html and f"⚠️ Sens contrazis de date: {RSP3}" in html
    a["puncte"][0]["text"] = "RSP a rămas înaintea SPY cu 5,4 pp pe 3 luni."
    v = validate_answer(a, s)
    assert v.ok and "Sens contrazis" not in answer_html(Interpretation(s, v, "m", datetime(2026, 12, 18), 1.0))


def test_promptul_nu_mai_da_exemplu_cu_sens():
    assert "în urma SPY" not in SYSTEM_PROMPT and "primul ETF din pereche" in SYSTEM_PROMPT
    assert "+" not in SYSTEM_PROMPT        # „semnul +” ajungea lipit în cuvinte: „a+bătut” (proba din 23.12)


SMALL_FACTS = {"latime.rsp_spy_diferenta_3_luni": "+5,4 pp", "latime.rsp_spy_diferenta_12_luni": "+4,2 pp",
               "latime.iwm_spy_diferenta_3_luni": "-1,6 pp", "latime.iwm_spy_diferenta_12_luni": "-0,7 pp"}
SMALL3, SMALL12 = "IWM (companii mici) / SPY pe 3 luni: -1,6 pp", "IWM (companii mici) / SPY pe 12 luni: -0,7 pp"


@pytest.mark.parametrize("text,expected", [
    ("RSP a depășit SPY cu +5,4 pp pe 3 luni și +4,2 pp pe 12 luni, sugerând că piețele mici sunt mai rezistente.",
     [SMALL3, SMALL12]),
    ("Lățimea pe 3 luni e favorabilă (RSP +5,4 pp peste SPY), sugerând că companiile mai mici susțin bursa.", [SMALL3]),
    ("RSP a bătut SPY cu +5,4 pp, indicând că companiile mici și mijlocii au rezistat mai bine.", [SMALL3]),
    ("RSP e înaintea SPY cu 5,4 pp: small caps conduc.", [SMALL3]),
    # corecte sau neclare
    ("RSP a depășit SPY cu +5,4 pp, indicând că companiile mai mici din S&P 500 au mers mai bine.", []),
    ("RSP a depășit SPY cu +5,4 pp, dar IWM (companii mici) a rămas în urmă cu -1,6 pp.", []),
    ("RSP a depășit SPY cu +5,4 pp. Companiile mici au rămas în urmă.", []),
    ("RSP a depășit SPY cu +5,4 pp, dar nu companiile mici conduc.", []),
    ("RSP a depășit SPY cu +5,4 pp, semn de participare largă.", []),
    (None, []),
])
def test_rsp_nu_inseamna_companii_mici(text, expected):
    assert small_cap_issues(text, SMALL_FACTS) == expected


def test_companii_mici_fara_contradictie_in_date():
    text = "RSP a depășit SPY cu +5,4 pp pe 3 luni, sugerând că companiile mici rezistă mai bine."
    assert small_cap_issues(text, dict(SMALL_FACTS, **{"latime.iwm_spy_diferenta_3_luni": "+2,0 pp"})) == []
    assert small_cap_issues(text, dict(SMALL_FACTS, **{"latime.iwm_spy_diferenta_3_luni": None})) == []
    assert small_cap_issues(text, {}) == []


def test_companii_mici_ajunge_in_insigna():
    s = snapshot()
    v = validate_answer({"rezumat": "RSP a depășit SPY cu 5,4 pp pe 3 luni, deci companiile mici conduc.", "puncte": [],
                         "contradictii": [], "de_urmarit": [], "cauze": []}, s)
    assert not v.ok and "1 afirmații cu sensul contrazis de date" in v.badge()
    assert v.sense_issues[0].details == [SMALL3]
