"""Portofolii model (secțiunea din pagina Portofoliu, 29.12.2026). Funcții pure: fără Streamlit, fără rețea.

Compară pozițiile evaluate în RON (`diversification.value_holdings`) cu un portofoliu model: cât se încadrează,
abaterea pe fiecare componentă și împărțirea banilor noi, fără vânzări.

Decizii (Daniel, 29.12.2026): 5 modele; acțiunile individuale umplu componenta lor (TLV.RO → „Acțiuni România”);
titlurile de stat, aurul și ETF-urile la fel; cripto, numerarul și ce nu poate fi încadrat rămân în afara modelului.

Limite, de afișat în aplicație:
- pragul de rebalansare 5 pp / 25% din țintă e o regulă de bună practică, netestată;
- randamentele din REFERENCE sunt istorice, din indici, cu perioade care nu coincid exact; un ticker fără intrare
  acolo dă N/A pentru tot modelul, nu o valoare aproximată.
"""
import math
import re

import pandas as pd

from analytics import diversification as dv

# --- Componente ------------------------------------------------------------------------------------------------------
C_GLOBAL = "Acțiuni globale"
C_US = "Acțiuni SUA"
C_NDX = "Nasdaq 100"
C_SCV = "SUA small cap value"
C_EU = "Acțiuni Europa"
C_EM = "Piețe emergente"
C_RO = "Acțiuni România"
C_GOLD = "Aur"
C_BOND = "Titluri de stat RO"
COMPONENTS = [C_GLOBAL, C_US, C_NDX, C_SCV, C_EU, C_EM, C_RO, C_GOLD, C_BOND]

BONDS_SYMBOL = "TITLURI_RO"      # ține locul oricărui titlu de stat

OUT_CASH = "Numerar"
OUT_CRYPTO = "Cripto"
OUT_NO_SLOT = "Fără loc în model"      # componenta e cunoscută, dar modelul ales nu o are (ex. titluri la „Dinamic”)
OUT_OTHER = "Neîncadrat"               # componenta nu poate fi stabilită (țară sau tip de fond lipsă)
OUTSIDE = [OUT_CASH, OUT_CRYPTO, OUT_NO_SLOT, OUT_OTHER]

# Dacă modelul nu are componenta potrivită, poziția trece la prima din listă pe care modelul o are.
FALLBACK = {
    C_GLOBAL: [C_GLOBAL],
    C_US: [C_US, C_GLOBAL],
    C_NDX: [C_NDX, C_US, C_GLOBAL],
    C_SCV: [C_SCV, C_US, C_GLOBAL],
    C_EU: [C_EU, C_GLOBAL],
    C_EM: [C_EM, C_GLOBAL],
    C_RO: [C_RO],
    C_GOLD: [C_GOLD],
    C_BOND: [C_BOND],
}

# ETF-urile cunoscute → componenta lor. Un ETF din afara listei și a modelului rămâne „Neîncadrat” și e semnalat.
ETF_COMPONENT = {
    "VWCE.DE": C_GLOBAL, "IUSQ.DE": C_GLOBAL, "EUNL.DE": C_GLOBAL,
    "SXR8.DE": C_US, "XD9U.DE": C_US,
    "SXRV.DE": C_NDX,
    "ZPRV.DE": C_SCV,
    "EXSA.DE": C_EU,
    "IS3N.DE": C_EM,
    "TVBETETF.RO": C_RO,
}

SHEET_NAME = "Portofolii_model"   # foaia din portofoliu_db (creată la 29.12.2026, cu acordul lui Daniel)

# --- Cele 5 modele implicite (ponderi în %) ---------------------------------------------------------------------------
MODEL_COLUMNS = ["Component", "Symbol", "Weight"]
DEFAULT_MODELS = {
    "Echilibrat": [
        (C_GLOBAL, "VWCE.DE", 40), (C_RO, "TVBETETF.RO", 15), (C_GOLD, "PPFB.DE", 15), (C_BOND, BONDS_SYMBOL, 30)],
    "Creștere globală": [
        (C_GLOBAL, "VWCE.DE", 55), (C_SCV, "ZPRV.DE", 10), (C_RO, "TVBETETF.RO", 15), (C_GOLD, "PPFB.DE", 10),
        (C_BOND, BONDS_SYMBOL, 10)],
    "Dinamic": [
        (C_GLOBAL, "VWCE.DE", 20), (C_US, "SXR8.DE", 40), (C_RO, "TVBETETF.RO", 25), (C_GOLD, "PPFB.DE", 15)],
    "Guda original": [
        (C_GLOBAL, "EUNL.DE", 10), (C_US, "SXR8.DE", 20), (C_NDX, "SXRV.DE", 10), (C_EU, "EXSA.DE", 20),
        (C_EM, "IS3N.DE", 10), (C_RO, "TVBETETF.RO", 30)],
    "Guda adaptat": [
        (C_GLOBAL, "EUNL.DE", 8), (C_US, "SXR8.DE", 16), (C_NDX, "SXRV.DE", 8), (C_EU, "EXSA.DE", 16),
        (C_EM, "IS3N.DE", 8), (C_RO, "TVBETETF.RO", 24), (C_GOLD, "PPFB.DE", 10), (C_BOND, BONDS_SYMBOL, 10)],
}

# --- Randamente anuale compuse, în EUR, înainte de taxe și comisioane --------------------------------------------------
# (10 ani, 30 de ani, șoc ca în 2008). Sursele și perioadele: propunere_portofolii_model_2026-12-29.md, §3.
REFERENCE = {
    "VWCE.DE": (0.1137, 0.0819, -0.58),      # MSCI ACWI
    "EUNL.DE": (0.1199, 0.0819, -0.58),      # MSCI World
    "SXR8.DE": (0.1379, 0.1009, -0.58),      # S&P 500
    "SXRV.DE": (0.1947, 0.1421, -0.58),       # Nasdaq 100; 10 ani compus din randamentele anuale 2017–2026
    "ZPRV.DE": (0.1052, 0.1085, -0.58),
    "EXSA.DE": (0.0963, 0.0662, -0.58),      # 30 de ani: proxy EURO STOXX 50
    "IS3N.DE": (0.0763, 0.0664, -0.65),
    "TVBETETF.RO": (0.2333, 0.0819, -0.70),  # BET-TR în EUR (curs presupus); 30 de ani: proxy acțiuni globale
    "PPFB.DE": (0.1133, 0.0812, 0.0),
    BONDS_SYMBOL: (0.04, 0.04, 0.0),         # presupunere, nu dată istorică
}
REF_10Y, REF_30Y, REF_SHOCK = 0, 1, 2

# Reper, nu model-țintă (Daniel, 29.12.2026): All Weather în EUR, la 30.11.2026 (lazyportfolioetf.com)
ALL_WEATHER = {"name": "All Weather (Dalio), reper", "y10": 0.0571, "y30": 0.0741}

# --- Rebalansare ------------------------------------------------------------------------------------------------------
BAND_ABS = 0.05          # 5 puncte procentuale
BAND_REL = 0.25          # 25% din țintă
MIN_ORDER_RON = 1000.0   # minimul lui Daniel pe ordin („Hartă în investiții”)

STATE_UNDER = "Sub țintă"
STATE_OK = "În bandă"
STATE_OVER = "Peste țintă"

WEIGHT_TOLERANCE = 0.01  # puncte procentuale, la suma ponderilor
_SYMBOL_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=_]{0,19}$")


# =====================================================================================================================
# 1. Modelul: tabel, validare, istoric
# =====================================================================================================================
def model_frame(rows):
    """Rânduri (componentă, simbol, pondere în %) → DataFrame MODEL_COLUMNS, cu simbolurile normalizate."""
    df = pd.DataFrame(list(rows), columns=MODEL_COLUMNS)
    df["Component"] = df["Component"].map(lambda x: "" if x is None or x != x else str(x).strip())
    df["Symbol"] = df["Symbol"].map(lambda x: "" if x is None or x != x else str(x).strip().upper())
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce").astype(float)
    return df


def default_model(name):
    return model_frame(DEFAULT_MODELS[name])


def validate_model(model):
    """Lista erorilor (goală = model valid). Un model invalid nu se folosește și nu se salvează."""
    if model is None or model.empty:
        return ["Modelul nu are niciun rând."]
    errors = []
    for i, rec in enumerate(model.itertuples(index=False), start=1):
        if rec.Component not in COMPONENTS:
            errors.append(f"Rândul {i}: componentă necunoscută.")
        if not _SYMBOL_RE.match(rec.Symbol):
            errors.append(f"Rândul {i}: ticker lipsă sau invalid.")
        elif (rec.Symbol == BONDS_SYMBOL) != (rec.Component == C_BOND):
            errors.append(f"Rândul {i}: componenta „{C_BOND}” se folosește doar cu {BONDS_SYMBOL}.")
        if not math.isfinite(rec.Weight) or rec.Weight <= 0 or rec.Weight > 100:
            errors.append(f"Rândul {i}: ponderea trebuie să fie peste 0 și cel mult 100%.")
    dup = sorted(set(model.loc[model["Symbol"].duplicated() & (model["Symbol"] != ""), "Symbol"]))
    if dup:
        errors.append(f"Ticker trecut de mai multe ori: {', '.join(dup)}.")
    total = float(model["Weight"].sum())      # NaN e deja semnalat pe rând
    if abs(total - 100.0) > WEIGHT_TOLERANCE:
        errors.append(f"Suma ponderilor e {total:.2f}".replace(".", ",") + "%, nu 100%.")
    return errors


def reference_return(model, horizon=REF_10Y, reference=None):
    """Randamentul anual compus al modelului: exp(Σ wᵢ·ln(1+gᵢ)) − 1. None dacă un ticker nu are istoric.

    La ponderi readuse periodic la țintă, rezultatul real e cel puțin atât, înainte de costuri (Jensen), dacă
    seriile au aceeași perioadă."""
    ref = REFERENCE if reference is None else reference
    acc = 0.0
    for rec in model.itertuples(index=False):
        if rec.Symbol not in ref:
            return None
        acc += rec.Weight / 100.0 * math.log1p(ref[rec.Symbol][horizon])
    return math.expm1(acc)


def reference_shock(model, reference=None):
    """Scăderea modelului dacă toate componentele ating minimul din 2008 deodată: Σ wᵢ·șocᵢ (estimare). None ca mai sus."""
    ref = REFERENCE if reference is None else reference
    if any(s not in ref for s in model["Symbol"]):
        return None
    return float(sum(w / 100.0 * ref[s][REF_SHOCK] for s, w in zip(model["Symbol"], model["Weight"])))


def parse_models(values, to_number):
    """Foaia `Portofolii_model` (antet + rânduri, ca din get_all_values) → (dict nume → model, probleme).

    Coloane: Model, Componenta, Symbol, Pondere (în %); restul se ignoră. `to_number` citește o celulă în format
    românesc (portfolio_sheet.cell_number). Un model invalid nu se folosește: dacă e unul dintre cele implicite, îi ia
    locul varianta implicită; altfel e omis. Fără foaie sau fără niciun model valid → modelele implicite."""
    defaults = {name: default_model(name) for name in DEFAULT_MODELS}
    if not values:
        return defaults, [f"Foaia `{SHEET_NAME}` lipsește sau nu a putut fi citită; se folosesc modelele implicite."]
    header = [str(h).strip().lower() for h in values[0]]
    wanted = ["model", "componenta", "symbol", "pondere"]
    missing = [c for c in wanted if c not in header]
    if missing:
        return defaults, [f"Foaia `{SHEET_NAME}` nu are coloanele: {', '.join(missing)}; se folosesc modelele implicite."]
    pos = [header.index(c) for c in wanted]
    raw, problems = {}, []
    for row in values[1:]:
        name, comp, sym, weight = (row[i] if i < len(row) else "" for i in pos)
        name = str(name).strip()
        if not name:
            if any(str(x).strip() for x in (comp, sym, weight)):
                problems.append(f"Un rând din `{SHEET_NAME}` nu are nume de model și a fost sărit.")
            continue
        raw.setdefault(name, []).append((comp, sym, to_number(weight)))
    models = {}
    for name, rows in raw.items():
        model = model_frame(rows)
        errors = validate_model(model)
        if not errors:
            models[name] = model
            continue
        used = "se folosește varianta implicită" if name in defaults else "modelul e omis"
        problems.append(f"„{name}” din foaie e invalid ({' '.join(errors)}); {used}.")
        if name in defaults:
            models[name] = defaults[name]
    if not models:
        return defaults, problems + ["Niciun model valid în foaie; se folosesc modelele implicite."]
    return models, problems


def editor_model(rows):
    """Rândurile din editor (componentă, ticker, pondere) → model; rândurile complet goale sunt ignorate."""
    blank = lambda x: x is None or x != x or not str(x).strip()
    return model_frame([r for r in rows if not all(blank(x) for x in r)])


def same_model(a, b):
    """Același conținut, indiferent de ordinea rândurilor."""
    key = lambda m: sorted((c, s, round(float(w), 6)) for c, s, w in m[MODEL_COLUMNS].itertuples(index=False))
    return key(a) == key(b)


def sheet_cells(values, name, model, today):
    """Celulele de scris în `Portofolii_model` pentru un model: listă (rând, coloană, valoare), numerotate de la 1.

    Se ating doar rândurile modelului `name`: cele existente se rescriu, cele în plus se golesc, iar cele noi merg pe
    rânduri goale sau la sfârșit. Celelalte modele și coloanele necunoscute rămân neatinse. Valoarea din `Data` e un
    `date`: apelantul o scrie ca dată, nu ca text. ValueError dacă foaia nu are antetul așteptat sau modelul e invalid."""
    errors = validate_model(model)
    if errors:
        raise ValueError(" ".join(errors))
    header = [str(h).strip().lower() for h in (values[0] if values else [])]
    missing = [c for c in ("model", "componenta", "symbol", "pondere") if c not in header]
    if missing:
        raise ValueError(f"Foaia `{SHEET_NAME}` nu are coloanele: {', '.join(missing)}.")
    cols = {c: header.index(c) + 1 for c in ("model", "componenta", "symbol", "pondere", "data") if c in header}
    mine, empty = [], []
    for i, row in enumerate(values[1:], start=2):
        cell = lambda c: str(row[cols[c] - 1]).strip() if cols[c] <= len(row) else ""
        if cell("model") == name:
            mine.append(i)
        elif not any(str(x).strip() for x in row):
            empty.append(i)
    n = len(model)
    extra = (empty + list(range(len(values) + 1, len(values) + 1 + n)))[:max(n - len(mine), 0)]
    target = sorted(mine[:n] + extra)
    cells = []
    for i, rec in zip(target, model.itertuples(index=False)):
        row = {"model": name, "componenta": rec.Component, "symbol": rec.Symbol, "pondere": float(rec.Weight),
               "data": today}
        cells += [(i, col, row[c]) for c, col in cols.items()]
    cells += [(i, col, "") for i in mine[n:] for col in cols.values()]
    return cells


# =====================================================================================================================
# 2. Încadrarea pozițiilor
# =====================================================================================================================
def natural_component(symbol, cls, country=None):
    """Componenta firească a unei poziții, fără să țină cont de model; None dacă nu poate fi stabilită."""
    s = str(symbol or "").upper()
    if cls == dv.CLASS_BOND:
        return C_BOND
    if cls == dv.CLASS_GOLD:
        return C_GOLD
    if s in ETF_COMPONENT:
        return ETF_COMPONENT[s]
    if cls != dv.CLASS_STOCK:
        return None
    if s.endswith(".RO") or country == "Romania":
        return C_RO
    region = dv.COUNTRY_REGION.get(country) if isinstance(country, str) else None
    return {"SUA": C_US, "Europa dezvoltată": C_EU, "Emergente": C_EM, "România": C_RO,
            "Canada": C_GLOBAL, "Japonia și Pacific dezvoltat": C_GLOBAL}.get(region)


def assign_positions(holdings, model):
    """Pozițiile cu încă două coloane: `Component` (din model sau OUTSIDE) și `Exact` (tickerul e chiar în model).

    Ordinea: tickerul din model, apoi componenta firească, apoi FALLBACK. Întoarce (DataFrame, probleme)."""
    by_symbol = dict(zip(model["Symbol"], model["Component"]))
    available = set(model["Component"])
    comps, exact, problems = [], [], []
    for rec in holdings.itertuples(index=False):
        sym = str(rec.Symbol).upper()
        if rec.Class == dv.CLASS_CASH:
            comps.append(OUT_CASH)
            exact.append(False)
            continue
        if sym in by_symbol:
            comps.append(by_symbol[sym])
            exact.append(True)
            continue
        if rec.Class == dv.CLASS_CRYPTO:
            comps.append(OUT_CRYPTO)
            exact.append(False)
            continue
        natural = natural_component(sym, rec.Class, rec.Country)
        target = next((c for c in FALLBACK.get(natural, []) if c in available), None)
        if natural is None:
            problems.append(f"{sym}: nu se știe componenta (țară sau tip de fond lipsă); rămâne în afara modelului.")
        comps.append(target or (OUT_OTHER if natural is None else OUT_NO_SLOT))
        exact.append(target == C_BOND and BONDS_SYMBOL in by_symbol)
    out = holdings.copy()
    out["Component"], out["Exact"] = comps, exact
    return out, problems


def _state(current, target):
    band = min(BAND_ABS, BAND_REL * target)
    gap = current - target
    if abs(gap) <= band + 1e-12:
        return STATE_OK
    return STATE_OVER if gap > 0 else STATE_UNDER


def compare(holdings, model, cash_reserve=0.0):
    """Portofoliul față de model. Întoarce un dict sau None dacă nu există valoare de comparat.

    fit       : Σ min(pondere actuală, țintă) pe componente (0–1); 1 = identic cu modelul
    fit_exact : la fel, dar doar cu tickerele din model
    table     : Component, Symbols, ValueRON, Current, Target, Gap (fracții), GapRON (+ = peste țintă), State
    outside   : dict {Numerar, Cripto, Neîncadrat: fracție din bază}
    base      : totalul în RON fără rezerva de numerar; reserve = rezerva scoasă (cel mult numerarul existent)
    """
    if holdings is None or holdings.empty:
        return None
    pos, problems = assign_positions(holdings, model)
    values = pos.groupby("Component")["ValueRON"].sum().to_dict()
    cash = float(values.get(OUT_CASH, 0.0))
    reserve = min(max(float(cash_reserve or 0.0), 0.0), max(cash, 0.0))
    base = float(pos["ValueRON"].sum()) - reserve
    if not math.isfinite(base) or base <= 0:
        return None
    values[OUT_CASH] = cash - reserve

    targets = (model.groupby("Component", sort=False)["Weight"].sum() / 100.0).to_dict()
    rows = []
    for comp, target in targets.items():
        value = float(values.get(comp, 0.0))
        current = value / base
        held = pos[pos["Component"] == comp].sort_values("ValueRON", ascending=False)["Symbol"].tolist()
        rows.append({"Component": comp, "Symbols": held, "ValueRON": value, "Current": current, "Target": target,
                     "Gap": current - target, "GapRON": value - target * base, "State": _state(current, target)})
    table = pd.DataFrame(rows)

    exact_pos = pos[pos["Exact"]]
    exact_vals = {}
    for sym, cls, v in zip(exact_pos["Symbol"], exact_pos["Class"], exact_pos["ValueRON"]):
        key = BONDS_SYMBOL if cls == dv.CLASS_BOND else str(sym).upper()
        exact_vals[key] = exact_vals.get(key, 0.0) + float(v)
    fit_exact = sum(min(exact_vals.get(s, 0.0) / base, w / 100.0) for s, w in zip(model["Symbol"], model["Weight"]))

    return {"fit": float(table[["Current", "Target"]].min(axis=1).sum()), "fit_exact": float(fit_exact),
            "table": table, "outside": {k: float(values.get(k, 0.0)) / base for k in OUTSIDE},
            "base": base, "reserve": reserve, "cash": cash - reserve, "positions": pos, "problems": problems}


# =====================================================================================================================
# 3. Rebalansare fără vânzări
# =====================================================================================================================
def plan_buys(comparison, from_cash=0.0, new_money=0.0, min_order=MIN_ORDER_RON):
    """Împarte banii către componentele aflate sub țintă, fără vânzări. (dict, None) sau (None, mesaj).

    from_cash : din numerarul existent (e deja în bază); peste disponibil → refuz
    new_money : bani aduși din afară (măresc baza)
    Lipsa unei componente = țintă × baza nouă − valoarea ei. Dacă banii nu ajung, se împart proporțional cu lipsurile.
    Un ordin sub `min_order` e scos, iar banii lui trec la celelalte (întâi cel mai mic). Ce rămâne nefolosit apare
    în `leftover`.
    """
    from_cash, new_money = float(from_cash or 0.0), float(new_money or 0.0)
    if not (math.isfinite(from_cash) and math.isfinite(new_money)) or from_cash < 0 or new_money < 0:
        return None, "Sumele trebuie să fie pozitive."
    if from_cash > comparison["cash"] + 1e-6:
        return None, "Suma din numerar depășește numerarul disponibil în afara rezervei."
    amount = from_cash + new_money
    if amount <= 0:
        return None, "Introdu o sumă de investit."
    base = comparison["base"] + new_money
    t = comparison["table"]
    values = dict(zip(t["Component"], t["ValueRON"]))
    targets = dict(zip(t["Component"], t["Target"]))
    need = {c: targets[c] * base - values[c] for c in targets if targets[c] * base - values[c] > 1e-6}

    orders = {}
    active = dict(need)
    while active:
        total_need = sum(active.values())
        share = min(1.0, amount / total_need)
        orders = {c: v * share for c, v in active.items()}
        smallest = min(orders, key=orders.get)
        if orders[smallest] >= min_order - 1e-6:
            break
        del active[smallest]
        orders = {}

    used = sum(orders.values())
    after = {c: (values[c] + orders.get(c, 0.0)) / base for c in targets}
    fit_after = sum(min(after[c], targets[c]) for c in targets)
    return {"orders": orders, "used": used, "leftover": amount - used, "base": base, "after": after,
            "fit_after": fit_after, "skipped": [c for c in need if c not in orders]}, None


# =====================================================================================================================
# 4. Efectul cumpărărilor (a înlocuit tabul „Simulator” din Diversificare, 29.12.2026)
# =====================================================================================================================
NEW_MONEY_LABEL = "Bani noi"
BONDS_SIM_LABEL = "Titluri RO (simulat)"
SUM_TOLERANCE = 0.05      # RON, pentru rotunjirea sumelor propuse la bani
RISK_KEYS = ("sigma", "sigma_total", "dr", "enb")

# Valuta de care depinde valoarea ETF-urilor fără defalcare în data/etf_lookthrough.csv. Fără ea, summary_metrics ar
# lua valuta de cotare (EUR) și ar subestima expunerea pe dolar. PROXY: World ~70% SUA, de verificat pe factsheet.
MODEL_CURRENCY = {
    "EUNL.DE": {"USD": 0.70, "Alte valute dezvoltate": 0.30},
    "SXR8.DE": {"USD": 1.0},
    "XD9U.DE": {"USD": 1.0},
    "SXRV.DE": {"USD": 1.0},
    "ZPRV.DE": {"USD": 1.0},
    "EXSA.DE": {"Valute europene": 1.0},
    "IS3N.DE": {"Valute emergente": 1.0},
}


def model_lookthrough(lookthrough):
    """Tabelul de defalcare completat cu MODEL_CURRENCY, doar unde valuta lipsește. Tabelul primit nu se modifică."""
    out = {k: dict(v) for k, v in (lookthrough or {}).items()}
    for sym, split in MODEL_CURRENCY.items():
        out.setdefault(sym, {}).setdefault("Valuta", dict(split))
    return out


def _new_position(symbol, component):
    """Rândul (fără valoare) pentru un activ din model care nu e deținut încă."""
    row = {"Symbol": symbol, "Value": float("nan"), "ValueRON": 0.0, "Sector": None, "Country": None,
           "Currency": dv.quote_currency(symbol), "Broker": "IBKR", "PriceSource": "simulat"}
    if component == C_BOND:
        row.update(Symbol=BONDS_SIM_LABEL, Class=dv.CLASS_BOND, Currency="EUR", Broker="Tradeville", Country="Romania")
    elif component == C_GOLD:
        row["Class"] = dv.CLASS_GOLD
    elif component == C_RO or symbol.endswith(".RO"):
        row.update(Class=dv.CLASS_STOCK, Country="Romania", Broker="Tradeville")   # TVBETETF: ca în restul aplicației
    elif "." not in symbol:
        row.update(Class=dv.CLASS_STOCK, Country="United States")
    else:
        row["Class"] = dv.CLASS_ETF
    row["Issuer"] = dv.issuer_of(row["Symbol"], row["Class"])
    return row


def apply_buys(holdings, model, buys, new_money=0.0, cash_reserve=0.0):
    """Pozițiile după cumpărări: (DataFrame, None) sau (None, mesaj). Fără vânzări; pozițiile primite nu se modifică.

    buys      : dict ticker din model → RON. new_money intră întâi în numerar, iar cumpărările se plătesc din el.
    Ordinea plății: banii noi, apoi valuta activului la brokerul lui, aceeași valută la alți brokeri, alte valute,
    leii la urmă. Ce s-a folosit e în `attrs["cash_used"]`: (broker, valută, RON).
    """
    components = dict(zip(model["Symbol"], model["Component"]))
    new_money = float(new_money or 0.0)
    amounts = {}
    for sym, v in (buys or {}).items():
        v = float(v or 0.0)
        if sym not in components:
            return None, f"{sym} nu e în model."
        if not math.isfinite(v) or v < 0:
            return None, "Sumele trebuie să fie pozitive."
        if v > 0:
            amounts[sym] = v
    if not math.isfinite(new_money) or new_money < 0:
        return None, "Sumele trebuie să fie pozitive."
    h = holdings.reset_index(drop=True).copy()
    h[["Value", "ValueRON"]] = h[["Value", "ValueRON"]].astype(float)
    cash = float(h.loc[h["Class"] == dv.CLASS_CASH, "ValueRON"].sum())
    reserve = min(max(float(cash_reserve or 0.0), 0.0), max(cash, 0.0))
    available, total = cash - reserve + new_money, sum(amounts.values())
    if total > available + SUM_TOLERANCE:
        return None, (f"Sumele adună {dv._fmt(total, 0)} RON, peste cei {dv._fmt(available, 0)} RON disponibili "
                      "(numerarul din afara rezervei + banii noi).")
    if new_money > 0:
        h = pd.concat([h, pd.DataFrame([{
            "Symbol": f"{NEW_MONEY_LABEL} (simulat)", "Class": dv.CLASS_CASH, "Currency": "RON", "Value": new_money,
            "ValueRON": new_money, "Issuer": NEW_MONEY_LABEL, "Broker": NEW_MONEY_LABEL, "Country": None,
            "Sector": None, "PriceSource": "simulat"}])], ignore_index=True)
    used = {}
    for sym, ron in amounts.items():
        new = _new_position(sym, components[sym])
        held = h.index[(h["Symbol"].str.upper() == new["Symbol"].upper()) & (h["Class"] != dv.CLASS_CASH)]
        cur, broker = (h.at[held[0], "Currency"], h.at[held[0], "Broker"]) if len(held) else (new["Currency"], new["Broker"])

        def rank(i):
            row_cur, row_broker = h.at[i, "Currency"], h.at[i, "Broker"]
            level = (0 if row_broker == NEW_MONEY_LABEL else 1 if row_cur == cur and row_broker == broker
                     else 2 if row_cur == cur else 4 if row_cur == "RON" else 3)
            return level, -h.at[i, "ValueRON"]

        need = ron
        for i in sorted(h.index[h["Class"] == dv.CLASS_CASH], key=rank):
            have = float(h.at[i, "ValueRON"])
            take = min(need, have)
            if take <= 0:
                continue
            h.at[i, "Value"] = h.at[i, "Value"] * (1 - take / have)
            h.at[i, "ValueRON"] = have - take
            key = (h.at[i, "Broker"], h.at[i, "Currency"])
            used[key] = used.get(key, 0.0) + take
            need -= take
        if len(held):
            h.at[held[0], "ValueRON"] += ron
        else:
            h = pd.concat([h, pd.DataFrame([{**new, "ValueRON": ron}])], ignore_index=True)
    h.attrs["cash_used"] = [(b, c, v) for (b, c), v in used.items()]
    return h, None


def buy_metrics(before, after, buys, model, lookthrough, returns, cov_fn, metrics_fn):
    """Indicatorii înainte și după: (dict, dict, note). `metrics_fn` = diversification_deep.summary_metrics.

    Un indicator care nu poate ține cont de activele cumpărate devine None (N/A) după, nu o cifră incompletă:
    riscul, dacă un activ nu are istoric; expunerea USD și sectorul, dacă un ETF nu are defalcarea respectivă."""
    lt = model_lookthrough(lookthrough)
    m0 = metrics_fn(before, lt, returns, cov_fn)
    m1 = metrics_fn(after, lt, returns, cov_fn)
    notes = []
    components = dict(zip(model["Symbol"], model["Component"]))
    held = {str(s).upper() for s in before["Symbol"]}
    bought = [s for s, v in buys.items() if v and v > 0]
    columns = set(returns.columns) if returns is not None else set()
    no_history = [s for s in bought if components[s] != C_BOND and s not in columns]
    if no_history:
        m1.update({k: None for k in RISK_KEYS})
        notes.append("Fără istoric suficient de preț, deci riscul după cumpărare e N/A: " + ", ".join(no_history) + ".")
    classes = {s: _new_position(s, components[s])["Class"] for s in bought}
    etfs = [s for s in bought if classes[s] == dv.CLASS_ETF and s not in held]
    no_ccy = [s for s in etfs if "Valuta" not in lt.get(s, {})]
    if no_ccy:
        m1["usd_pct"] = None
        notes.append("Fără valuta expunerii, deci expunerea pe USD după cumpărare e N/A: " + ", ".join(no_ccy) + ".")
    equity = [s for s in bought if classes[s] in dv.EQUITY_CLASSES]
    no_sector = [s for s in equity if "Sector" not in lt.get(s, {})
                 and (s not in held or not before.loc[before["Symbol"].str.upper() == s, "Sector"].notna().any())]
    if no_sector:
        m1["top_sector"] = m1["top_sector_pct"] = None
        notes.append("Fără defalcare pe sectoare, deci cel mai mare sector după cumpărare e N/A: "
                     + ", ".join(no_sector) + ".")
    return m0, m1, notes
