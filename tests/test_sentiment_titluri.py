"""P3 (27.12.2026): titlurile pilonului „Sentiment” vin echilibrat din fluxurile S&P 500 și Nasdaq, fără dubluri."""
import ast
import pathlib

from analytics.market_page import balanced_news

SPX = [{"title": f"s{i}"} for i in range(1, 8)]
NDQ = [{"title": f"n{i}"} for i in range(1, 8)]
titles = lambda news: [n["title"] for n in news]


def test_primele_zece_sunt_cinci_si_cinci():
    got = titles(balanced_news(SPX, NDQ))[:10]   # analyze_sentiment_ai citește primele 10
    assert got == ["s1", "n1", "s2", "n2", "s3", "n3", "s4", "n4", "s5", "n5"]


def test_titlul_din_ambele_fluxuri_conteaza_o_data():
    got = titles(balanced_news([{"title": "Fed cuts"}, {"title": "a"}], [{"title": " fed  CUTS "}, {"title": "b"}]))
    assert got == ["Fed cuts", "a", "b"]


def test_un_flux_gol_nu_pierde_titluri():
    assert titles(balanced_news(SPX, [])) == titles(SPX)
    assert balanced_news([], []) == []


def test_listele_primite_nu_se_modifica():
    a, b = list(SPX), list(NDQ)
    balanced_news(a, b)
    assert a == SPX and b == NDQ


def test_pagina_foloseste_titlurile_echilibrate():
    src = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    values = [ast.unparse(n.value) for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "news_samples"]
    assert values == ["balanced_news(news_spx, news_ndq)"]
