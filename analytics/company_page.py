"""Din ce afișează pagina „2. Analiză Companie” în `PageSnapshot`, pentru analiza LLM a companiei. Pur (fără `st.*`,
fără rețea). Etapa 6, pasul B1 (`claude/propunere_llm_analiza_verdict_2026-12-30.md`, §5), 31.12.2026.

Trei părți:
- `build_company_snapshot`: secțiunile paginii, cu valorile deja formatate ca text (aceeași regulă ca la Piață globală);
- `company_signals`: relațiile dintre cifre, calculate aici ca modelul să nu calculeze nimic;
- `position_facts`: poziția lui Daniel în companie, doar în procente (fără sume), citită numai la cererea analizei.

Nu intră: Prophet, sezonalitatea, K-Means (netestate) și textele blocurilor pe reguli (audit, SWOT, „Prezentare generală”).
"""
import math
from numbers import Real

from analytics import diversification as dv
from analytics.decision import MY_CRITERIA
from analytics.market_snapshot import ALLOWED_CONTEXT, PageSnapshot
from data.helpers import ro

# Constantele de structură ale paginii: 5 și 10 ani, 9 criterii Piotroski, RSI 14, SMA 20, fereastra de 90 de zile
COMPANY_CONTEXT = ALLOWED_CONTEXT + (5, 9, 14, 20, 90)

SIGNALS_ID, MARKS_ID, POSITION_ID, RULES_ID = "relatii", "repere", "pozitia", "reguli"

# cheie în `shown` → titlul secțiunii; valorile sunt dicționare etichetă → text
CARDS = {
    "companie": "Compania și prețul",
    "scor": "Scorul fundamental al aplicației",
    "moment": "Momentul (tehnic, separat de fundamental)",
    "indicatori": "Indicatori fundamentali",
    "financiar": "Rezultate financiare și analiști",
    "crestere_sursa": "De unde a venit randamentul acțiunii (perioada situațiilor financiare)",
    "dcf": "Valoarea intrinsecă: DCF și Graham (cu ipotezele alese pe pagină)",
    "sanatate": "Sănătatea financiară: Altman, îndatorare, calitatea profitului",
    "insideri": "Insideri (Form 4, 90 de zile; netestat)",
    "fonduri": "Fonduri SUA concentrate (13F; netestat)",
    "detinatori": "Deținători peste 5% (13D/13G; netestat)",
    "pilon2": "Fondurile de pensii Pilon II (netestat)",
    "optiuni": "Opțiuni (netestat)",
    RULES_ID: "Verdictul pe reguli al aplicației",
}
# cheie în `shown` → (titlul secțiunii, coloanele etichetă, coloanele valoare); valorile sunt liste de rânduri cu text
TABLES = {
    "scor_componente": ("Componentele scorului fundamental", ["Pilon", "Componentă"], ["Valoare", "Notă"]),
    "crestere": ("Creșterea afacerii (CAGR)", ["Indicator", "Măsură"], ["3 ani", "5 ani", "10 ani"]),
    "randament": ("Randament total anualizat, cu dividende", ["Perioada"], ["Acțiunea", "Benchmark", "Diferență (pp/an)"]),
    "comparabili": ("Compania față de mediana comparabililor din sector", ["Indicator"],
                    ["Compania", "Mediana", "Comparabili cu date"]),
    "surprize": ("Profitul pe acțiune raportat față de estimări", ["Trimestru"], ["Estimare", "Realizat", "Surpriză %"]),
    "piotroski": ("Piotroski: criteriile", ["Criteriu"], ["Rezultat", "Valoare"]),
    "criterii": ("Criteriile minime de cumpărare ale investitorului", ["Criteriu"], ["Prag", "Valoare", "Îndeplinit"]),
}
ORDER = ("companie", "scor", "scor_componente", "moment", "indicatori", "comparabili", "financiar", "surprize", "crestere",
         "crestere_sursa", "randament", "dcf", "sanatate", "piotroski", "insideri", "fonduri", "detinatori", "pilon2",
         "optiuni", "criterii", RULES_ID)

MARKS = {
    "Banda neutră a evaluării (DCF, Graham)": "±10% față de preț = la valoare",
    "Criteriul lui Graham (P/E × P/BV)": "cel mult 22,5",
    "PEG": "în jur de 1 = preț corect după Lynch; peste 3 = scump",
    "Altman Z (producție)": "sub 1,81 dificultate, 1,81–2,99 zonă gri, peste 2,99 sigur",
    "Altman Z'' (servicii, piețe emergente)": "sub 1,1 dificultate, 1,1–2,6 zonă gri, peste 2,6 sigur",
    "Piotroski": "7–9 solid, 0–3 slab; măsoară direcția față de anul trecut, nu nivelul",
    "Datorie netă / EBITDA": "sub 1 mic, peste 4 mare",
    "Acoperirea dobânzii (EBIT / dobânzi)": "sub 1,5 riscant, peste 8 confortabil",
    "Scor fundamental SUA și UE": "de la 70 profil solid, sub 40 profil slab; fără putere de predicție în testul istoric",
    "Moment": "de la 80 trend pozitiv, sub 40 trend negativ",
    "RSI 14": "peste 70 supracumpărat, sub 30 supravândut",
    "Volatilitate implicită / realizată": "peste 1 = opțiunile cer mai mult decât mișcarea recentă",
    "Vânzări prin plan 10b5-1": "programate dinainte, aproape fără informație",
    "Prescurtări la sume": "K = mii, M sau mil = milioane, B sau mld = miliarde, T = mii de miliarde",
    "Criteriile minime ale investitorului": "; ".join(f"{name} {threshold}" for _key, name, threshold, _test in MY_CRITERIA),
}


def _ok(*values):
    """True dacă toate sunt numere finite (și numpy)."""
    return all(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def _pct(v, dec=1, sign=False):
    return f"{ro(v):{'+' if sign else ''}.{dec}f}%"


def build_company_snapshot(shown, date):
    """`PageSnapshot` din `shown`. O secțiune care nu s-a afișat lipsește. `shown["brut"]` = intrările numerice pentru
    `company_signals`; `shown["titluri"]` = titlurile de știri."""
    snap = PageSnapshot(date=date, allowed=COMPANY_CONTEXT)
    for key in ORDER:
        data = shown.get(key)
        if not data:
            continue
        if key in CARDS:
            snap.add_metrics(key, CARDS[key], data)
        else:
            title, labels, values = TABLES[key]
            snap.add_table(key, title, data, labels, values)
    signals = company_signals(shown.get("brut") or {})
    if signals:
        snap.add_metrics(SIGNALS_ID, "Relații calculate de aplicație din valorile de mai sus", signals)
    snap.add_metrics(MARKS_ID, "Repere fixe (praguri, nu date ale companiei)", MARKS)
    snap.add_headlines(shown.get("titluri"))
    return snap


# =====================================================================================================================
# Relațiile
# =====================================================================================================================

def _valuation(raw):
    out = {}
    pe, fpe, rf = raw.get("pe"), raw.get("pe_anticipat"), raw.get("rf")
    if _ok(pe) and pe > 0:
        if _ok(rf):
            ey = 100 / pe
            diff = ey - rf * 100
            out["Randamentul profiturilor (E/P) față de titlurile de stat"] = (
                f"{_pct(ey, 2)} față de {_pct(rf * 100, 2)}: diferență {ro(diff):+.2f} pp; "
                + ("acțiunea aduce din profitul de azi mai puțin decât titlul, deci prețul cere creștere" if diff < 0
                   else "profitul de azi aduce mai mult decât titlul"))
        if _ok(fpe) and fpe > 0:
            out["Ce creștere a profitului presupun analiștii (P/E curent / P/E anticipat)"] = (
                f"{_pct((pe / fpe - 1) * 100, 0, True)} față de ultimele 12 luni; definițiile profitului pot diferi")
    fcf, cap = raw.get("fcf"), raw.get("capitalizare")
    if _ok(fcf, cap) and cap > 0:
        out["Free cash flow raportat la capitalizare"] = _pct(fcf / cap * 100, 2)
    return out


def _dcf(raw):
    out = {}
    grid, price = raw.get("sensibilitate"), raw.get("pret")
    values = [v for v in grid or [] if _ok(v)]
    if values and _ok(price) and price > 0:
        above = sum(v > price for v in values)
        out["DCF: câte ipoteze susțin prețul"] = (
            f"{above} din {len(values)} combinații de rată de scont și creștere terminală dau o valoare peste preț; "
            f"valorile merg de la {ro(min(values)):.2f} la {ro(max(values)):.2f}, prețul e {ro(price):.2f}")
    dcf, analysts = raw.get("dcf_fata_de_pret"), raw.get("analisti_fata_de_pret")
    if _ok(dcf, analysts):
        same = dcf * analysts > 0
        out["DCF față de ținta analiștilor"] = (
            f"DCF {_pct(dcf * 100, 1, True)}, analiștii {_pct(analysts * 100, 1, True)} față de preț: "
            + ("același sens" if same else "sensuri opuse"))
    return out


NEAR_MEDIAN = 0.05      # o diferență de cel mult 5% din mediană nu e o diferență


def _peers(raw):
    med, own, out = raw.get("mediane") or {}, raw.get("companie") or {}, {}

    def side(label):
        o, m = own.get(label), (med.get(label) or (None, 0))[0]
        if not _ok(o, m):
            return None
        return "la" if abs(o - m) <= NEAR_MEDIAN * abs(m) else "peste" if o > m else "sub"

    # un P/E negativ nu e „sub mediană”: compania are pierdere
    pe = side("P/E") if _ok(own.get("P/E")) and own["P/E"] > 0 else None
    quality = {k: side(k) for k in ("ROE (%)", "Marjă netă (%)")}
    known = {k: v for k, v in quality.items() if v}
    if pe and known:
        text = "; ".join(f"{k.replace(' (%)', '')} {v} mediană" for k, v in known.items())
        sides = set(known.values())
        if sides | {pe} == {"la"}:
            tail = "la nivelul sectorului"
        elif sides == {pe} and pe == "peste":
            tail = "mai scumpă și mai profitabilă: prima de preț are un motiv"
        elif sides == {pe} and pe == "sub":
            tail = "mai ieftină și mai puțin profitabilă: reducerea are un motiv"
        elif pe == "peste" and sides == {"sub"}:
            tail = "mai scumpă deși e mai puțin profitabilă"
        elif pe == "sub" and sides == {"peste"}:
            tail = "mai ieftină deși e mai profitabilă"
        else:
            tail = "semnale amestecate"
        out["Prețul față de calitate, comparativ cu sectorul"] = f"P/E {pe} mediană; {text}: {tail}"
    return out


def _quality(raw):
    out = {}
    roe, roa = raw.get("roe"), raw.get("roa")
    if _ok(roe, roa) and roe > 0 and roa > 0 and not raw.get("financiar"):
        mult = roe / roa
        out["ROE față de ROA"] = (f"ROE {_pct(roe * 100)} la ROA {_pct(roa * 100)}: activele sunt de circa "
                                  f"{ro(mult):.1f} ori capitalul propriu"
                                  + ("; o mare parte din ROE vine din capitalul propriu mic, nu din randamentul activelor"
                                     if mult > 3 else ""))
    rev, ni = raw.get("crestere_venituri"), raw.get("crestere_profit")
    if _ok(rev, ni):
        out["Venituri față de profit, ultimul an fiscal"] = (
            f"venituri {_pct(rev * 100, 1, True)}, profit {_pct(ni * 100, 1, True)}: marja netă "
            + ("a crescut" if ni > rev else "a scăzut" if ni < rev else "a stat pe loc"))
    parts = raw.get("sursa_randamentului") or {}
    if _ok(*(parts.get(k) for k in ("eps", "pe", "div"))):
        names = {"eps": "creșterea profitului pe acțiune", "pe": "schimbarea P/E", "div": "dividendele"}
        top = max(names, key=lambda k: parts[k])
        out["Ce a contribuit cel mai mult la randamentul acțiunii"] = (
            f"{names[top]} ({_pct(parts[top] * 100, 1, True)} pe an)" if parts[top] > 0 else "nicio componentă nu a fost pozitivă")
    return out


def _price(raw):
    out = {}
    price, high, sma = raw.get("inchidere"), raw.get("maxim_52"), raw.get("sma200")
    if _ok(price, high) and high > 0:
        out["Prețul față de maximul închiderilor (ajustate) pe 52 de săptămâni"] = _pct((price / high - 1) * 100, 1, True)
    if _ok(price, sma) and sma > 0:
        out["Prețul față de SMA 200"] = _pct((price / sma - 1) * 100, 1, True)
    score, moment = raw.get("scor"), raw.get("moment")
    if _ok(score, moment):
        good, trend = score >= 70, moment >= 80
        bad, down = score < 40, moment < 40
        if good and down:
            out["Fundamental față de moment"] = "companie bine cotată de scor, cu trend negativ: piața nu confirmă încă"
        elif bad and trend:
            out["Fundamental față de moment"] = "scor slab, cu trend pozitiv: prețul urcă fără sprijinul scorului"
    return out


def company_signals(raw):
    """`{eticheta: text}`; o relație apare doar când toate intrările ei există.

    `raw`: pe, pe_anticipat, rf (fracție, în valuta acțiunii), fcf și capitalizare (aceeași monedă, altfel None),
    sensibilitate (lista valorilor din tabelul DCF), pret, dcf_fata_de_pret, analisti_fata_de_pret (fracții),
    mediane {etichetă: (mediană, n)}, companie {etichetă: valoare}, roe, roa, crestere_venituri, crestere_profit (fracții),
    financiar (bool), sursa_randamentului {eps, pe, div}, inchidere, maxim_52, sma200 (aceeași serie de închideri ajustate), scor, moment (0–100)."""
    out = {}
    for part in (_valuation, _dcf, _peers, _quality, _price):
        out.update(part(raw))
    return out


# =====================================================================================================================
# Poziția
# =====================================================================================================================
OWNED = "Compania e în portofoliu"


def is_owned(snapshot):
    """True / False după secțiunea poziției; None când poziția nu s-a putut citi sau nu a fost cerută."""
    sec = snapshot.sections.get(POSITION_ID)
    value = (sec or {}).get("valori", {}).get("compania_e_in_portofoliu")
    return {"da": True, "nu": False}.get(value)


def position_facts(holdings, symbol, sector=None, currency=None, held=(), avg_price=None, price=None):
    """Poziția în companie și cât din portofoliu depinde deja de același sector, valută și țară. Doar procente.

    `holdings`: `diversification.value_holdings`; `held`: simbolurile din foaia `Portofoliu` (o poziție fără preț lipsește
    din `holdings`, dar rămâne deținută); `avg_price` și `price` în aceeași valută, altfel None."""
    if holdings is None or holdings.empty or not float(holdings["ValueRON"].sum()) > 0:
        return {OWNED: "necunoscut (portofoliul nu s-a putut evalua)"}
    sym = str(symbol).upper()
    total = float(holdings["ValueRON"].sum())
    mine = holdings[holdings["Symbol"].str.upper() == sym]
    owned = not mine.empty or sym in {str(s).upper() for s in held}
    out = {OWNED: "da" if owned else "nu"}
    share = lambda part: float(part["ValueRON"].sum()) / total * 100
    stocks = holdings[holdings["Class"].isin(dv.EQUITY_CLASSES)]
    if owned:
        if mine.empty:
            out["Ponderea în portofoliu"] = None
        else:
            weight = share(mine)
            ranks = holdings[holdings["Class"] != dv.CLASS_CASH].groupby("Symbol")["ValueRON"].sum().sort_values(ascending=False)
            pos = [str(s).upper() for s in ranks.index].index(sym) + 1
            out["Ponderea în portofoliu"] = f"{_pct(weight)}, poziția {pos} din {len(ranks)} ca mărime (fără numerar)"
            out["Dacă acțiunea scade cu 30%"] = f"portofoliul scade cu circa {_pct(weight * 0.30)} (aritmetică, restul neschimbat)"
        if _ok(avg_price, price) and avg_price > 0:
            out["Prețul de azi față de costul mediu"] = f"{_pct((price / avg_price - 1) * 100, 1, True)} (fără dividende)"
    others = stocks[stocks["Symbol"].str.upper() != sym]
    if sector:
        out["Alte acțiuni din același sector"] = (
            f"{_pct(share(others[others['Sector'] == sector]))} din portofoliu (fără ce e în ETF-uri)")
    if currency:
        out[f"Alte dețineri în {currency}"] = f"{_pct(share(holdings[(holdings['Currency'] == currency) & (holdings['Symbol'].str.upper() != sym)]))} din portofoliu"
    out["Acțiuni și ETF-uri în total"] = f"{_pct(share(stocks))} din portofoliu"
    out["Numerar"] = f"{_pct(share(holdings[holdings['Class'] == dv.CLASS_CASH]))} din portofoliu"
    return out


def with_position(snapshot, facts):
    """O copie a instantaneului cu secțiunea poziției. `facts` None = citirea a eșuat."""
    snap = PageSnapshot.from_dict(snapshot.to_dict())
    snap.sections.pop(POSITION_ID, None)
    snap.add_metrics(POSITION_ID, "Poziția investitorului (doar procente)",
                     facts or {OWNED: "necunoscut (portofoliul nu s-a putut citi)"})
    return snap
