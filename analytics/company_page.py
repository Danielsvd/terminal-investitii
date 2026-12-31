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
from statistics import median

from analytics import diversification as dv
from analytics.decision import MY_CRITERIA
from analytics.diversification_deep import romania_exposure
from analytics.market_snapshot import ALLOWED_CONTEXT, PageSnapshot
from data.helpers import ro

# Constantele de structură ale paginii: 5 și 10 ani, 9 criterii Piotroski, RSI 14, SMA 20, fereastra de 90 de zile
COMPANY_CONTEXT = ALLOWED_CONTEXT + (5, 9, 14, 20, 90)

SIGNALS_ID, MARKS_ID, POSITION_ID, RULES_ID = "relatii", "repere", "pozitia", "reguli"
ARITHMETIC_ID = "aritmetica"
ARITHMETIC_YEARS = 5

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
    "crestere": ("Creșterea afacerii (CAGR)", ["Indicator", "Măsură"],
                 ["3 ani", "5 ani", "10 ani", "Consecvență", "Notă"]),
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
    arithmetic = return_arithmetic(shown.get("brut") or {})
    if arithmetic:
        snap.add_metrics(ARITHMETIC_ID, f"Aritmetica randamentului pe {ARITHMETIC_YEARS} ani, calculată de aplicație (nu e o prognoză)",
                         arithmetic)
    signals = company_signals(shown.get("brut") or {})
    if signals:
        snap.add_metrics(SIGNALS_ID, "Relații calculate de aplicație din valorile de mai sus", signals)
    snap.add_metrics(MARKS_ID, "Repere fixe (praguri, nu date ale companiei)", MARKS)
    snap.add_headlines(shown.get("titluri"))
    return snap


# =====================================================================================================================
# Relațiile
# =====================================================================================================================

PE_HISTORY_MIN = 5      # sub 5 ani fiscali, mediana P/E-ului propriu nu spune nimic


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
        eps, target = raw.get("eps"), raw.get("tinta_intrare")
        if _ok(eps, target) and eps > 0 and target > 0:
            out["La ținta de intrare a investitorului"] = (
                f"P/E ar fi {ro(target / eps):.1f} și E/P {_pct(eps / target * 100, 2)}, cu profitul de azi")
        history = [v for v in raw.get("pe_istoric") or [] if _ok(v) and v > 0]
        if len(history) >= PE_HISTORY_MIN:
            mid = median(history)
            out["P/E de azi față de istoricul propriu"] = (
                f"{ro(pe):.1f} față de mediana {ro(mid):.1f} ({_pct((pe / mid - 1) * 100, 0, True)}); la sfârșitul ultimilor "
                f"{len(history)} ani fiscali a fost între {ro(min(history)):.1f} și {ro(max(history)):.1f}; pe rând, "
                f"de la cel mai vechi: {'; '.join(f'{ro(v):.1f}' for v in history)}")
        if _ok(fpe) and fpe > 0:
            out["Ce creștere a profitului presupun analiștii (P/E curent / P/E anticipat)"] = (
                f"{_pct((pe / fpe - 1) * 100, 0, True)} față de ultimele 12 luni; definițiile profitului pot diferi")
    fcf, cap = raw.get("fcf"), raw.get("capitalizare")
    if _ok(fcf, cap) and cap > 0:
        out["Free cash flow raportat la capitalizare"] = _pct(fcf / cap * 100, 2)
    need, got = raw.get("crestere_ceruta"), raw.get("crestere_livrata")
    if _ok(need, got):
        out["Creșterea cerută de preț (DCF invers)"] = (
            f"prețul de azi cere ca fluxul liber de numerar să aibă {_pct(need * 100, 1, True)} pe an timp de 5 ani, apoi tot mai "
            f"încet până în anul 10; cifra de afaceri a avut {_pct(got * 100, 1, True)} pe an în ultimii ani fiscali")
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
    # ROE crește și din îndatorare sau răscumpărări, deci calitatea se judecă pe ROA și marjă; la bănci, pe ROE
    known = {k: side(k) for k in (("ROE (%)",) if raw.get("financiar") else ("ROA (%)", "Marjă netă (%)")) if side(k)}
    if pe and known:
        gap = (own["P/E"] / med["P/E"][0] - 1) * 100
        text = "; ".join(f"{k.replace(' (%)', '')} {v} mediană" for k, v in known.items())
        sides = {v for v in known.values() if v != "la"} or {"la"}
        if sides | {pe} == {"la"}:
            tail = "la nivelul sectorului"
        elif sides == {pe} and pe == "peste":
            tail = "mai scumpă și mai profitabilă: prima are un motiv, dar comparația nu spune cât de mare ar trebui să fie"
        elif sides == {pe} and pe == "sub":
            tail = "mai ieftină și mai puțin profitabilă: reducerea are un motiv"
        elif pe == "peste" and sides == {"sub"}:
            tail = "mai scumpă deși e mai puțin profitabilă"
        elif pe == "sub" and sides == {"peste"}:
            tail = "mai ieftină deși e mai profitabilă"
        elif pe == "peste" and sides == {"la"}:
            tail = "mai scumpă la o profitabilitate obișnuită"
        elif pe == "sub" and sides == {"la"}:
            tail = "mai ieftină la o profitabilitate obișnuită"
        else:
            tail = "semnale amestecate"
        out["Prețul față de calitate, comparativ cu sectorul"] = f"P/E {pe} mediană ({_pct(gap, 0, True)}); {text}: {tail}"
    return out


def _quality(raw):
    out = {}
    roe, liab = raw.get("roe"), raw.get("datorii_active")
    if _ok(roe, liab) and roe > 0 and 0 <= liab < 1 and not raw.get("financiar"):
        # active / capital propriu din bilanț. NU ROE / ROA: Yahoo calculează ROA din profitul operațional (AAPL: 5,5 în loc de 3,6)
        mult = 1 / (1 - liab)
        out["Cât din ROE vine din capitalul propriu mic"] = (
            f"activele sunt de {ro(mult):.1f} ori capitalul propriu, deci ROE de {_pct(roe * 100)} e umflat de îndatorare sau de "
            "răscumpărări; calitatea se judecă după ROA și marjă" if mult > 3 else
            f"activele sunt de {ro(mult):.1f} ori capitalul propriu: ROE de {_pct(roe * 100)} nu vine în principal din îndatorare")
    fcf, ni_ttm = raw.get("fcf"), raw.get("profit_net")
    if _ok(fcf, ni_ttm) and ni_ttm > 0:
        out["Free cash flow față de profitul net, 12 luni"] = (
            f"{ro(fcf / ni_ttm):.2f} ori profitul net: " + ("profitul se transformă aproape integral în numerar" if fcf / ni_ttm >= 0.9
                                                           else "o parte din profit nu ajunge numerar liber"))
    rev, ni = raw.get("crestere_venituri"), raw.get("crestere_profit")
    if _ok(rev, ni):
        out["Venituri față de profit, ultimul an fiscal"] = (
            f"venituri {_pct(rev * 100, 1, True)}, profit {_pct(ni * 100, 1, True)}: marja netă "
            + ("a crescut" if ni > rev else "a scăzut" if ni < rev else "a stat pe loc"))
    g = raw.get("crestere_3_ani") or {}
    total, per_share, eps = g.get("venituri"), g.get("venituri_pe_actiune"), g.get("eps")
    if _ok(total, per_share, eps) and min(total, per_share, eps) > -1:
        out["Din ce a crescut profitul pe acțiune, pe 3 ani"] = (
            f"{_pct(eps * 100, 1, True)} pe an = vânzări {_pct(total * 100, 1, True)}, marjă netă "
            f"{_pct(((1 + eps) / (1 + per_share) - 1) * 100, 1, True)}, efectul numărului de acțiuni "
            f"{_pct(((1 + per_share) / (1 + total) - 1) * 100, 1, True)} (efecte care se înmulțesc)")
    if _ok(total, rev) and min(total, rev) > -1:
        before = ((1 + total) ** 3 / (1 + rev)) ** 0.5 - 1
        out["Ultimul an față de cei doi dinainte"] = (
            f"variația veniturilor: {_pct(rev * 100, 1, True)} în ultimul an fiscal, {_pct(before * 100, 1, True)} pe an în cei doi dinainte"
            + (": creșterea pe 3 ani vine mai ales dintr-un singur an" if rev > 0 and rev >= 2 * max(before, 0) else ""))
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
    beats, reports = raw.get("surprize_pozitive"), raw.get("surprize_total")
    if _ok(beats, reports) and reports > 0:
        out["Rezultate peste estimări"] = f"{beats} din ultimele {reports} trimestre"
    sma50 = raw.get("sma50")
    if _ok(price, sma50) and sma50 > 0:
        out["Prețul față de SMA 50"] = _pct((price / sma50 - 1) * 100, 1, True)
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

    `raw` (fracții, dacă nu scrie altfel): pe, pe_anticipat, eps, pret, tinta_intrare; pe_istoric (P/E la sfârșitul anilor
    fiscali); rf (în valuta acțiunii); fcf, capitalizare și profit_net (aceeași monedă, altfel None); crestere_ceruta și
    crestere_livrata (DCF invers); sensibilitate (valorile din tabelul DCF); dcf_fata_de_pret, analisti_fata_de_pret; mediane
    {etichetă: (mediană, n)}, companie {etichetă: valoare}; roe, datorii_active; crestere_venituri, crestere_profit (ultimul
    an); crestere_3_ani {venituri, venituri_pe_actiune, eps}; crestere_eps {5: , 3: }; randament_dividend; financiar (bool);
    sursa_randamentului {eps, pe, div}; inchidere, maxim_52, sma50, sma200 (aceeași serie ajustată); surprize_pozitive,
    surprize_total; scor, moment (0–100)."""
    out = {}
    for part in (_valuation, _dcf, _peers, _quality, _price):
        out.update(part(raw))
    return out


MAX_GROWTH = 0.25      # peste 25% pe an, 5 ani la rând, aritmetica nu mai e o ipoteză utilă


def return_arithmetic(raw, years=ARITHMETIC_YEARS):
    """`{ipoteza despre P/E: text}`: ce creștere a profitului pe acțiune egalează titlul de stat și ce randament ar da ritmul
    din trecut. Randament pe an = (1 + creșterea EPS) × (P/E final / P/E azi)^(1/ani) − 1 + randamentul dividendului.
    Aritmetică, nu prognoză: P/E-ul final e o ipoteză, dividendul e ținut constant ca procent. {} fără P/E pozitiv sau rf."""
    pe, rf = raw.get("pe"), raw.get("rf")
    if not _ok(pe, rf) or pe <= 0:
        return {}
    dy = raw.get("randament_dividend")
    dy = dy if _ok(dy) and dy >= 0 else 0.0
    past = raw.get("crestere_eps") or {}
    base = next(((n, past[n]) for n in (5, 3) if _ok(past.get(n)) and 0 < past[n] <= MAX_GROWTH), None)
    history = [v for v in raw.get("pe_istoric") or [] if _ok(v) and v > 0]
    ends = [(f"P/E rămâne {ro(pe):.1f}", pe)]
    move = lambda v: "coboară" if v < pe else "urcă"
    differs = lambda v: abs(v / pe - 1) > NEAR_MEDIAN      # o mediană lipită de P/E-ul de azi ar repeta primul rând
    if len(history) >= PE_HISTORY_MIN:
        mid = median(history)
        if differs(mid):
            ends.append((f"P/E {move(mid)} la mediana proprie, {ro(mid):.1f}", mid))
    sector = ((raw.get("mediane") or {}).get("P/E") or (None, 0))[0]
    if _ok(sector) and sector > 0 and differs(sector):
        ends.append((f"P/E {move(sector)} la mediana sectorului, {ro(sector):.1f}", sector))
    out = {}
    for label, end in ends:
        change = (end / pe) ** (1 / years)
        need = (1 + rf - dy) / change - 1
        text = (f"dacă {label}: ca să egaleze titlul de stat ({_pct(rf * 100, 2)} pe an), profitul pe acțiune "
                + (f"trebuie să crească cu {_pct(need * 100)} pe an" if need > 0 else f"poate și să scadă cu {_pct(-need * 100)} pe an"))
        if base:
            n, growth = base
            text += (f"; dacă ar crește cu {_pct(growth * 100)} pe an, ca în ultimii {n} ani, randamentul ar fi "
                     f"{_pct(((1 + growth) * change - 1 + dy) * 100, 1, True)} pe an")
        out[label] = text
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


NEW_POSITION = 5      # % din portofoliu, ipoteza pentru o poziție nouă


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
    same_sector = share(others[others["Sector"] == sector]) if sector else None
    same_cur = share(holdings[(holdings["Currency"] == currency) & (holdings["Symbol"].str.upper() != sym)]) if currency else None
    if sector:
        out["Alte acțiuni din același sector"] = f"{_pct(same_sector)} din portofoliu (fără ce e în ETF-uri)"
    if currency:
        out[f"Alte dețineri în {currency}"] = f"{_pct(same_cur)} din portofoliu"
    ro_pct = romania_exposure(holdings)["pct"] * 100
    out["Expunerea totală la România"] = f"{_pct(ro_pct)} din portofoliu (acțiuni, titluri de stat, numerar în lei)"
    if not owned:
        parts = ([f"sectorul ar ajunge la {_pct(same_sector + NEW_POSITION)}"] if sector else []) + (
            [f"deținerile în {currency} la {_pct(same_cur + NEW_POSITION)}"] if currency else [])
        parts.append("ar crește expunerea la România" if sym.endswith(".RO") else f"expunerea la România ar rămâne {_pct(ro_pct)}")
        out[f"O poziție nouă de {NEW_POSITION}%, plătită din numerar"] = "; ".join(parts)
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
