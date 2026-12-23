"""Sensul lățimii pieței față de semnul din date (23.12.2026). Valori sintetice."""
from datetime import datetime

import pytest

from analytics.llm_market import SYSTEM_PROMPT, validate_answer
from analytics.llm_sense import PAIRS, width_sense_issues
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
