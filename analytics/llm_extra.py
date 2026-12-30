"""Datele pe care modelul le primește în plus față de tabelele paginii: portofoliul (doar ponderi) și legăturile
istorice dintre piețe. Pur: primește poziții evaluate și serii, întoarce text afișabil. Etapa 6, 30.12.2026.

Portofoliul: numai procente, fără sume în lei; rămâne pe Mac (modelul e local, instantaneul se salvează local).
Legăturile: aceleași calcule ca în „🔗 Legături între piețe” (`analytics/crossasset.py`), care pe pagină afișează
un singur grafic odată.
"""
import pandas as pd

from analytics import crossasset as xa
from analytics import diversification as dv
from analytics.diversification_deep import SCENARIOS, bond_metrics, romania_exposure, stress_test
from data.helpers import format_ro, ro

PORTFOLIO_ID, PORTFOLIO_TITLE = "portofoliu", "Portofoliul investitorului (ponderi din total, fără sume)"
LINKS_ID, LINKS_TITLE = "legaturi", "Legături între piețe: corelații istorice pe ferestre de 13 săptămâni"
MOVES_ID, MOVES_TITLE = "variatii_13s", "Variația pe 13 săptămâni"
CHANCES_ID, CHANCES_TITLE = "sanse", "Șanse istorice: S&P 500 la 6 luni după zile asemănătoare (calculate, nu estimate)"
TOP_POSITIONS, TOP_SECTORS = 8, 5

# (eticheta, seria x, seria y, felul lui x, felul lui y, perioadele) — ca în graficele din pagină
LINKS = (
    ("Dobânda reală SUA și aurul", "DFII10", "GC=F", "pp", "log", xa.REAL_RATE_PERIODS),
    ("Dobânda reală SUA și Nasdaq", "DFII10", "^IXIC", "pp", "log", xa.REAL_RATE_PERIODS),
    ("Dobânda reală SUA și S&P 500", "DFII10", "^GSPC", "pp", "log", xa.REAL_RATE_PERIODS),
    ("Dolarul larg și piețele emergente", "DTWEXBGS", "EEM", "log", "log", xa.DOLLAR_PERIODS),
    ("Condițiile financiare NFCI și S&P 500", "NFCI", "^GSPC", "pp", "log", xa.NFCI_SP_PERIODS),
    ("Randamentul SUA 10 ani și raportul cupru/aur", "DGS10", "RATIO", "pp", "log", xa.COPPER_GOLD_PERIODS),
    ("Spread-ul de credit Baa și S&P 500", "BAA10Y", "^GSPC", "pp", "log", xa.CREDIT_PERIODS),
    ("Petrolul Brent și S&P 500", "DCOILBRENTEU", "^GSPC", "log", "log", xa.OIL_PERIODS),
)
MOVES = (("S&P 500", "^GSPC", "pct"), ("Nasdaq Composite", "^IXIC", "pct"), ("Aur (futures)", "GC=F", "pct"),
         ("Piețe emergente (EEM)", "EEM", "pct"), ("Petrol Brent", "DCOILBRENTEU", "pct"),
         ("Raportul cupru/aur", "RATIO", "pct"), ("Dolarul larg (indicele Fed)", "DTWEXBGS", "pct"),
         ("Spread-ul de credit Baa − 10 ani", "BAA10Y", "pp"), ("Dobânda reală 10 ani (TIPS)", "DFII10", "pp"))


def _pct(x, dec=1):
    return f"{ro(x * 100):.{dec}f}%"


def _shares(table, n=None):
    """„A 40,0% · B 30,0%” din tabelul de expunere, de la cea mai mare; categoriile sub 0,5% se adună la „altele”."""
    rows = [(c, float(p) / 100.0) for c, p in zip(table["Categorie"], table["Pondere %"])] if len(table) else []
    rows = sorted(rows, key=lambda r: -r[1])
    shown = [r for r in rows if r[1] >= 0.005][:n]
    rest = sum(p for _, p in rows) - sum(p for _, p in shown)
    parts = [f"{c} {_pct(p)}" for c, p in shown] + ([f"altele {_pct(rest)}"] if rest >= 0.0005 else [])
    return " · ".join(parts) or None


def _bond_facts(bonds, holdings, total, today):
    """(texte pe titlu, durate): moneda, randamentul la scadență și durata titlurilor deținute. Fără ele, modelul judecă
    titlurile în euro după randamentul și inflația în lei ale paginii (analiza din 30.12.2026)."""
    out, durations = {}, {}
    if bonds is None or bonds.empty:
        return out, durations
    held = holdings[holdings["Class"] == dv.CLASS_BOND].groupby("Symbol")["ValueRON"].sum()
    for rec in bonds.itertuples(index=False):
        if rec.Symbol not in held.index:
            continue
        m = bond_metrics(rec.Price, rec.Coupon, rec.Maturity, today)
        text = f"{_pct(held[rec.Symbol] / total)} din portofoliu, titlu de stat RO în {rec.Currency}"
        if m:
            durations[rec.Symbol] = m["mod_duration"]
            text += (f", scadent la {pd.Timestamp(rec.Maturity):%d.%m.%Y}, randament la scadență {_pct(m['ytm'], 2)}, la "
                     f"+1 pp dobândă prețul scade cu circa {format_ro(m['mod_duration'], 1)}%")
        out[f"Titlul {rec.Symbol}"] = text
    return out, durations


def portfolio_facts(holdings, lookthrough=None, bonds=None, today=None):
    """`{eticheta: text}` cu structura portofoliului; {} când nu există poziții evaluate.

    `bonds`: `parse_bond_holdings` (monedă, cupon, scadență). Testele de stres sunt cele din „Diversificare → Stres”,
    cu beta 1 la acțiuni; sunt ipotetice.

    Sensibilitățile sunt aritmetică simplă (pondere × 10%), nu o prognoză: presupun că celelalte nu se mișcă."""
    if holdings is None or holdings.empty:
        return {}
    total = float(holdings["ValueRON"].sum())
    if not total > 0:
        return {}
    classes = dv.class_exposure(holdings).rename(columns={"Clasă": "Categorie"})
    currency = dv.exposure(holdings, "Valuta", lookthrough)
    out = {
        "Clase de active": _shares(classes),
        "Valuta de care depinde valoarea": _shares(currency),
        "Regiuni (doar acțiuni și ETF-uri)": _shares(dv.exposure(holdings, "Regiune", lookthrough, classes=dv.EQUITY_CLASSES)),
        "Sectoare (doar acțiuni și ETF-uri)": _shares(
            dv.exposure(holdings, "Sector", lookthrough, classes=dv.EQUITY_CLASSES), TOP_SECTORS),
    }
    positions = holdings[holdings["Class"] != dv.CLASS_CASH].groupby("Symbol")["ValueRON"].sum().sort_values(ascending=False)
    out[f"Cele mai mari {min(TOP_POSITIONS, len(positions))} poziții"] = " · ".join(
        f"{s} {_pct(v / total)}" for s, v in positions.head(TOP_POSITIONS).items()) or None
    cash = holdings[holdings["Class"] == dv.CLASS_CASH].groupby("Currency")["ValueRON"].sum().sort_values(ascending=False)
    if len(cash):
        out["Numerarul pe valute (din total portofoliu)"] = " · ".join(f"{c} {_pct(v / total)}" for c, v in cash.items())
    bond_text, durations = _bond_facts(bonds, holdings, total, today)
    out.update(bond_text)
    ro_exp = romania_exposure(holdings)
    if ro_exp["pct"] is not None:
        parts = " · ".join(f"{k} {_pct(v / total)}" for k, v in ro_exp["parts"].items() if v > 0)
        out["Expunerea totală la România"] = f"{_pct(ro_exp['pct'])} = {parts}; toate depind de același risc de țară"
    conc = dv.concentration(holdings)
    if conc["n_eff"]:
        out["Emitenți efectivi (fără titluri de stat și numerar)"] = f"{ro(conc['n_eff']):.1f}"
    usd = currency.loc[currency["Categorie"] == "USD", "Pondere %"].sum() / 100.0 if len(currency) else 0.0
    equity = float(holdings.loc[holdings["Class"].isin(dv.EQUITY_CLASSES), "ValueRON"].sum()) / total
    if usd > 0:
        out["Dacă dolarul scade cu 10% față de leu"] = f"portofoliul scade cu circa {_pct(usd * 0.10)} (aritmetică, restul neschimbat)"
    if equity > 0:
        out["Dacă toate acțiunile și ETF-urile scad cu 10%"] = (
            f"portofoliul scade cu circa {_pct(equity * 0.10)} (aritmetică, restul neschimbat)")
    stress, skipped = stress_test(holdings, durations=durations, lookthrough=lookthrough)
    eur = {s["name"]: s["fx"]["EUR"] for s in SCENARIOS}
    in_eur = {}
    for row in stress.to_dict("records"):
        name = row["Scenariu"]
        # aceeași pierdere măsurată în euro: în scenariile cu leul slab, cifra în lei ascunde o parte din pierdere
        in_eur[name] = ((1 + row["Total %"] / 100) / (1 + eur[name]) - 1) * 100
        out[f"Test ipotetic: {name}"] = (
            f"portofoliul {ro(row['Total %']):+.1f}% în lei, {ro(in_eur[name]):+.1f}% în euro; {row['Descriere']}"
            + (f" Fără efectul dobânzii la: {', '.join(skipped)}." if skipped and row["Fără dobândă RON"] > 0 else ""))
    if not skipped:                     # un titlu fără durată ar face clasamentul fals
        worst = min(in_eur, key=in_eur.get)
        out["Cel mai sever test ipotetic, în euro"] = f"{worst}: {ro(in_eur[worst]):+.1f}%, din {len(in_eur)} teste"
    return out


def links_rows(series):
    """Rândurile corelațiilor: perioada recentă și toată perioada, cu numărul de ferestre. Seriile lipsă se sar."""
    rows = []
    for label, x, y, kx, ky, periods in LINKS:
        if series.get(x) is None or series.get(y) is None:
            continue
        res = xa.correlations(series[x], series[y], kx, ky, periods)
        text = lambda r: None if r["corr"] is None else (
            f"{ro(r['corr']):.2f} ({r['Perioada']}, {r['n']} ferestre" + (", eșantion mic)" if r["n"] < xa.CORR_MIN_OBS else ")"))
        rows.append({"Legătura": label, "recent": text(res[-2] if len(res) > 1 else res[-1]), "pe tot istoricul": text(res[-1])})
    return rows


def moves_facts(series):
    """Variația pe 13 săptămâni a fiecărei serii disponibile."""
    out = {}
    for label, key, kind in MOVES:
        ser = series.get(key)
        change = None if ser is None or len(ser) == 0 else xa.change_weeks(ser, kind)
        if change is not None and not pd.isna(change):
            out[label] = f"{ro(change):+.2f}" + (" pp" if kind == "pp" else "%")
    return out


def add_extra(snapshot, portfolio=None, series=None, chances=None):
    """Adaugă în instantaneu portofoliul (`portfolio_facts`), șansele istorice și legăturile din `series`, dacă există."""
    if chances:
        snapshot.add_metrics(CHANCES_ID, CHANCES_TITLE, chances)
    if portfolio:
        snapshot.add_metrics(PORTFOLIO_ID, PORTFOLIO_TITLE, portfolio)
    if series:
        rows, moves = links_rows(series), moves_facts(series)
        if moves:
            snapshot.add_metrics(MOVES_ID, MOVES_TITLE, moves)
        if rows:
            snapshot.add_table(LINKS_ID, LINKS_TITLE, rows, ["Legătura"], ["recent", "pe tot istoricul"])
    return snapshot
