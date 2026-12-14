"""Diversificarea portofoliului (secțiunea din pagina Portofoliu, 14.12.2026). Funcții pure: fără Streamlit, fără rețea.

Surse (decizia lui Daniel, 14.12.2026): foaia `Portofoliu` (acțiuni, ETF-uri, cripto), foaia `Preturi_manuale` (titlurile
de stat, rândurile cu Quantity) și foaia `Cash` (numerarul pe broker). Totul se aduce în RON la cursul zilei.

Dimensiuni: clase de active, valută (de cotare și a expunerii), regiuni, sectoare, concentrare (HHI pe emitent),
risc (contribuția Euler, raportul de diversificare, numărul efectiv de pariuri) și brokeri. La final, propunerile:
reguli de bună practică, cu prag explicit, netestate istoric (eticheta o spune).

Limite asumate și afișate în aplicație:
- regiunea și valuta unei acțiuni = țara emitentului (proxy; veniturile pe regiuni nu sunt disponibile);
- ETF-urile se defalcă (look-through) dintr-un tabel static aproximativ (`data/etf_lookthrough.csv`), cu data lui;
- o valoare lipsă nu devine 0: poziția fără preț sau fără curs iese din calcul și e listată.
"""
import math

import numpy as np
import pandas as pd

# --- Clase -----------------------------------------------------------------------------------------------------------
CLASS_STOCK = "Acțiuni"
CLASS_ETF = "ETF acțiuni"
CLASS_BOND = "Titluri de stat"
CLASS_GOLD = "Aur"
CLASS_CRYPTO = "Cripto"
CLASS_CASH = "Numerar"
CLASS_ORDER = [CLASS_STOCK, CLASS_ETF, CLASS_BOND, CLASS_GOLD, CLASS_CRYPTO, CLASS_CASH]
RISKY_CLASSES = (CLASS_STOCK, CLASS_ETF, CLASS_GOLD, CLASS_CRYPTO)     # intră în partea de risc
EQUITY_CLASSES = (CLASS_STOCK, CLASS_ETF)                              # au sector și regiune

NA = "N/A"
REGION_NONE = "Fără regiune (aur, cripto)"
SECTOR_ETF_UNSPLIT = "ETF nedefalcat"
CURRENCY_GOLD = "Aur (XAU)"
CURRENCY_CRYPTO = "Cripto"
ISSUER_RO_STATE = "Statul român"

# --- Praguri (reguli de bună practică, netestate; se pot schimba aici) -------------------------------------------------
MAX_SINGLE_STOCK = 0.10        # R1: o acțiune individuală peste 10% din total
MAX_SECTOR = 0.25              # R2: un sector peste 25% din componenta de acțiuni
SECTOR_REL_MULT = 2.0          # R2: sau peste 2× ponderea globală (doar dacă sectorul are > 10%)
SECTOR_REL_FLOOR = 0.10
MAX_REGION_GAP_PP = 20.0       # R3: abatere de regiune față de piața globală, în puncte procentuale
MIN_ENB = 5.0                  # R4: număr efectiv de pariuri independente
MIN_DR = 1.2                   # R4: raport de diversificare
RC_RATIO = 2.0                 # R5: contribuția la risc / pondere
RC_MIN = 0.10                  # R5: și contribuția la risc peste 10%
CASH_MIN = 0.03                # R6
CASH_MAX = 0.20                # R6
BROKER_LIMIT_EUR = 20000.0     # R7: plafonul minim UE de compensare a investitorilor (Directiva 97/9/CE)
MIN_POSITION = 0.01            # R8: poziții sub 1% din total
MAX_FOREIGN_CCY = 0.50         # R9: o singură valută străină peste 50% din total (fără EUR: vezi mai jos)
# EUR/RON e o flotare administrată de BNR, cu volatilitate anuală mică față de USD/RON: R9 privește valutele din afara
# blocului RON/EUR. Ponderea EUR rămâne vizibilă în tabul Valută.
HOME_BLOC = ("RON", "EUR")
MIN_RISK_OBS = 60              # zile comune minime pentru partea de risc

RULE_NOTE = "regulă de bună practică, netestată istoric"

# --- Țări → regiune, valută ------------------------------------------------------------------------------------------
_EUR_COUNTRIES = ("Germany", "France", "Netherlands", "Italy", "Spain", "Ireland", "Belgium", "Finland", "Austria",
                  "Portugal", "Greece", "Luxembourg", "Slovakia", "Slovenia", "Estonia", "Latvia", "Lithuania",
                  "Croatia", "Cyprus", "Malta")
COUNTRY_REGION = {
    "United States": "SUA", "Canada": "Canada", "Romania": "România",
    **{c: "Europa dezvoltată" for c in _EUR_COUNTRIES},
    "United Kingdom": "Europa dezvoltată", "Switzerland": "Europa dezvoltată", "Denmark": "Europa dezvoltată",
    "Sweden": "Europa dezvoltată", "Norway": "Europa dezvoltată", "Poland": "Europa dezvoltată",
    "Japan": "Japonia și Pacific dezvoltat", "Australia": "Japonia și Pacific dezvoltat",
    "Hong Kong": "Japonia și Pacific dezvoltat", "Singapore": "Japonia și Pacific dezvoltat",
    "New Zealand": "Japonia și Pacific dezvoltat",
    "China": "Emergente", "Taiwan": "Emergente", "India": "Emergente", "South Korea": "Emergente",
    "Brazil": "Emergente", "Mexico": "Emergente", "South Africa": "Emergente", "Indonesia": "Emergente",
    "Saudi Arabia": "Emergente", "Turkey": "Emergente", "Chile": "Emergente", "Thailand": "Emergente",
}
COUNTRY_CURRENCY = {
    "United States": "USD", "Canada": "CAD", "Romania": "RON", **{c: "EUR" for c in _EUR_COUNTRIES},
    "United Kingdom": "GBP", "Switzerland": "CHF", "Denmark": "DKK", "Sweden": "SEK", "Norway": "NOK",
    "Poland": "PLN", "Japan": "JPY", "Australia": "AUD", "Hong Kong": "HKD", "Singapore": "SGD",
    "China": "CNY", "Taiwan": "TWD", "India": "INR", "South Korea": "KRW", "Brazil": "BRL",
}
_EUR_SUFFIXES = (".DE", ".F", ".PA", ".AS", ".MI", ".MC", ".BR", ".LS", ".VI", ".HE", ".IR")

# Sectoare: ciclic / defensiv / sensibil (gruparea Morningstar pe sectoarele Yahoo)
SECTOR_SUPER = {
    "Basic Materials": "Ciclic", "Consumer Cyclical": "Ciclic", "Financial Services": "Ciclic", "Real Estate": "Ciclic",
    "Communication Services": "Sensibil", "Energy": "Sensibil", "Industrials": "Sensibil", "Technology": "Sensibil",
    "Consumer Defensive": "Defensiv", "Healthcare": "Defensiv", "Utilities": "Defensiv",
}
SECTOR_RO = {
    "Technology": "Tehnologie", "Healthcare": "Sănătate", "Financial Services": "Servicii financiare",
    "Consumer Cyclical": "Consum ciclic", "Consumer Defensive": "Consum de bază", "Energy": "Energie",
    "Utilities": "Utilități", "Industrials": "Industrie", "Basic Materials": "Materii prime",
    "Communication Services": "Comunicații", "Real Estate": "Imobiliare",
}

# Referința neutră (portofoliul global de piață) = defalcarea lui VWCE din tabelul static
GLOBAL_REFERENCE = "VWCE.DE"


# =====================================================================================================================
# Clasificare
# =====================================================================================================================
def quote_currency(symbol, sheet_currency=None):
    """Valuta în care Yahoo cotează simbolul: '-USD' (cripto) → USD; .RO → RON; bursele zonei euro → EUR;
    fără sufix → USD; altfel valuta din foaie. Contează pentru EGLD-USD, trecut în foaie cu RON."""
    s = str(symbol or "").upper()
    if s.endswith("-USD"):
        return "USD"
    if s.endswith(".RO"):
        return "RON"
    if s.endswith(_EUR_SUFFIXES):
        return "EUR"
    if "." not in s and "-" not in s and s:
        return "USD"
    return (sheet_currency or "").upper() or None


def classify(symbol, quote_type=None, lookthrough=None):
    """Clasa unei poziții din foaia `Portofoliu`: cripto după sufixul '-USD', apoi tabelul static, apoi tipul Yahoo."""
    s = str(symbol or "").upper()
    if s.endswith("-USD"):
        return CLASS_CRYPTO
    lt = (lookthrough or {}).get(s, {}).get("Clasa")
    if lt:
        return max(lt, key=lt.get)
    if (quote_type or "").upper() in ("ETF", "MUTUALFUND"):
        return CLASS_ETF
    return CLASS_STOCK


def issuer_of(symbol, cls):
    """Emitentul, pentru concentrare: titlurile de stat RO sunt un singur emitent; altfel simbolul fără sufix."""
    if cls == CLASS_BOND:
        return ISSUER_RO_STATE
    s = str(symbol or "").upper()
    return s.split(".")[0].split("-")[0]


def load_lookthrough(frame):
    """Tabelul static (Symbol, Dimension, Category, Weight, AsOf, Source) → {simbol: {dimensiune: {categorie: pondere}}}
    cu ponderile normalizate la 1 pe fiecare dimensiune. Ponderile ≤ 0 sau lipsă sunt ignorate."""
    out = {}
    if frame is None or frame.empty:
        return out
    for rec in frame.itertuples(index=False):
        w = pd.to_numeric(rec.Weight, errors="coerce")
        if w is None or not np.isfinite(w) or w <= 0:
            continue
        dims = out.setdefault(str(rec.Symbol).upper(), {})
        cats = dims.setdefault(str(rec.Dimension), {})
        cats[str(rec.Category)] = cats.get(str(rec.Category), 0.0) + float(w)
    for dims in out.values():
        for dim, cats in dims.items():
            tot = sum(cats.values())
            dims[dim] = {k: v / tot for k, v in cats.items()}
    return out


# =====================================================================================================================
# Evaluare
# =====================================================================================================================
HOLDING_COLUMNS = ["Symbol", "Class", "Currency", "Value", "ValueRON", "Issuer", "Broker", "Country", "Sector",
                   "PriceSource"]


def value_holdings(portfolio, bonds, cash, prices, fx, profiles=None, lookthrough=None, brokers=None,
                   manual_prices=None, fixed_prices=None):
    """Pozițiile evaluate în RON: (DataFrame HOLDING_COLUMNS, listă de probleme).

    portfolio     : foaia Portofoliu (Symbol, Quantity, Currency)
    bonds         : titlurile din Preturi_manuale (Symbol, Quantity, Price, Nominal, Currency, NominalProxy)
    cash          : foaia Cash (Broker, Currency, Amount)
    prices        : dict simbol → preț în valuta de cotare (None = lipsă)
    fx            : dict valută → lei pe unitate (RON = 1 implicit)
    profiles      : dict simbol → {"sector", "country", "quote_type"} (Yahoo / harta BVB)
    brokers       : dict simbol → broker (din registrul `Tranzactii`)
    manual_prices : dict simbol → preț manual (au prioritate față de Yahoo pentru același simbol)
    fixed_prices  : dict simbol → (preț, sursă) deja stabilit în valuta din `portfolio.Currency` (registrul
                    `Tranzactii`); are prioritate peste tot, ca valoarea să fie exact cea din „Poziții și rezultate”
    """
    profiles, brokers, manual_prices = profiles or {}, brokers or {}, manual_prices or {}
    fixed_prices = fixed_prices or {}
    fx = {"RON": 1.0, **{k: v for k, v in (fx or {}).items() if v}}
    rows, problems = [], []

    def ron(value, cur):
        rate = fx.get(cur)
        return value * rate if rate and np.isfinite(value) else np.nan

    if portfolio is not None and not portfolio.empty:
        for rec in portfolio.itertuples(index=False):
            sym = str(rec.Symbol).upper()
            prof = profiles.get(sym, {})
            cls = classify(sym, prof.get("quote_type"), lookthrough)
            if sym in fixed_prices:
                price, src = fixed_prices[sym]
                cur = (rec.Currency or "").upper()
            elif sym in manual_prices and manual_prices[sym]:
                price, cur, src = float(manual_prices[sym]), (rec.Currency or "").upper(), "manual"
            else:
                price, cur, src = prices.get(sym), quote_currency(sym, rec.Currency), "Yahoo"
            if price is None or not np.isfinite(price) or price <= 0:
                problems.append(f"{sym}: fără preț; nu intră în diversificare.")
                continue
            value = float(rec.Quantity) * float(price)
            value_ron = ron(value, cur)
            if not np.isfinite(value_ron):
                problems.append(f"{sym}: fără curs {cur}/RON; nu intră în diversificare.")
                continue
            country = prof.get("country") or ("Romania" if sym.endswith(".RO") else None)
            rows.append({"Symbol": sym, "Class": cls, "Currency": cur, "Value": value, "ValueRON": value_ron,
                         "Issuer": issuer_of(sym, cls), "Broker": brokers.get(sym) or "Necunoscut",
                         "Country": country, "Sector": prof.get("sector"), "PriceSource": src})

    if bonds is not None and not bonds.empty:
        for rec in bonds.itertuples(index=False):
            value = float(rec.Quantity) * float(rec.Price) * float(rec.Nominal) / 100.0
            value_ron = ron(value, rec.Currency)
            if not np.isfinite(value_ron):
                problems.append(f"{rec.Symbol}: fără curs {rec.Currency}/RON; nu intră în diversificare.")
                continue
            if bool(rec.NominalProxy):
                problems.append(f"{rec.Symbol}: nominal lipsă în Preturi_manuale, folosit 100 (proxy).")
            rows.append({"Symbol": rec.Symbol, "Class": CLASS_BOND, "Currency": rec.Currency, "Value": value,
                         "ValueRON": value_ron, "Issuer": ISSUER_RO_STATE,
                         "Broker": brokers.get(rec.Symbol) or "Tradeville", "Country": "Romania",
                         "Sector": None, "PriceSource": "manual"})

    if cash is not None and not cash.empty:
        for rec in cash.itertuples(index=False):
            value_ron = ron(float(rec.Amount), rec.Currency)
            if not np.isfinite(value_ron):
                problems.append(f"Numerar {rec.Broker} {rec.Currency}: fără curs/RON; nu intră în diversificare.")
                continue
            rows.append({"Symbol": f"Numerar {rec.Currency} ({rec.Broker})", "Class": CLASS_CASH,
                         "Currency": rec.Currency, "Value": float(rec.Amount), "ValueRON": value_ron,
                         "Issuer": None, "Broker": rec.Broker, "Country": None, "Sector": None,
                         "PriceSource": "foaia Cash"})

    df = pd.DataFrame(rows, columns=HOLDING_COLUMNS)
    return df, problems


LEDGER_NOMINAL_CLASSES = ("Obligatiuni",)    # clasele din registru evaluate ca titluri (preț % din nominal)
BOND_INPUT_COLUMNS = ["Symbol", "Quantity", "Price", "Nominal", "Currency", "Date", "NominalProxy", "Maturity",
                      "Coupon"]


def ledger_inputs(valued, cash_balances, bond_meta=None, nominal_classes=LEDGER_NOMINAL_CLASSES):
    """Intrările pentru `value_holdings` din registrul `Tranzactii`, ca diversificarea să aibă exact totalul din
    „Poziții și rezultate”: (portfolio, bonds, cash, fixed_prices).

    valued        : `ledger.value_open_positions` (Symbol, Class, Currency, Quantity, Price, PriceSource, PriceDate)
    cash_balances : `ledger.cash_balances` (Broker, Currency, Cash)
    bond_meta     : `portfolio_sheet.parse_bond_holdings` (pentru Scadenta și Cupon; cantitatea vine din registru)
    Prețul titlurilor e procent din nominalul 100, ca în registru: valoare = cantitate × preț.
    Un preț lipsă rămâne lipsă (poziția e semnalată de `value_holdings`, nu evaluată la 0).
    """
    pf_rows, bond_rows, fixed = [], [], {}
    meta = {}
    if bond_meta is not None and not bond_meta.empty:
        meta = {str(r.Symbol).upper(): r for r in bond_meta.itertuples(index=False)}
    if valued is not None and not valued.empty:
        for rec in valued.itertuples(index=False):
            sym = str(rec.Symbol).upper()
            price = float(rec.Price) if rec.Price is not None and np.isfinite(rec.Price) else None
            if rec.Class in nominal_classes:
                m = meta.get(sym)
                if price is None:
                    continue
                pdate = getattr(rec, "PriceDate", None)
                bond_rows.append({"Symbol": sym, "Quantity": float(rec.Quantity), "Price": price, "Nominal": 100.0,
                                  "Currency": str(rec.Currency).upper(),
                                  "Date": "" if pdate is None or pd.isna(pdate) else pd.Timestamp(pdate).strftime("%Y-%m-%d"),
                                  "NominalProxy": False,
                                  "Maturity": getattr(m, "Maturity", None) if m is not None else None,
                                  "Coupon": getattr(m, "Coupon", None) if m is not None else None})
                continue
            pf_rows.append({"Symbol": sym, "Quantity": float(rec.Quantity), "Currency": str(rec.Currency).upper()})
            if price is not None:
                fixed[sym] = (price, f"registru ({rec.PriceSource})")
    cash_rows = []
    if cash_balances is not None and not cash_balances.empty:
        for rec in cash_balances.itertuples(index=False):
            if rec.Cash is not None and np.isfinite(rec.Cash) and abs(float(rec.Cash)) > 1e-9:
                cash_rows.append({"Broker": rec.Broker, "Currency": str(rec.Currency).upper(),
                                  "Amount": float(rec.Cash), "Date": ""})
    return (pd.DataFrame(pf_rows, columns=["Symbol", "Quantity", "Currency"]),
            pd.DataFrame(bond_rows, columns=BOND_INPUT_COLUMNS),
            pd.DataFrame(cash_rows, columns=["Broker", "Currency", "Amount", "Date"]),
            fixed)


def sheet_differences(ledger_pf, ledger_bonds, ledger_cash, sheet_pf=None, sheet_bonds=None, sheet_cash=None,
                      qty_tol=1e-4, cash_tol=1.0):
    """Ce diferă între registru și foile ținute de mână (Portofoliu, Preturi_manuale, Cash): listă de texte.

    Nu schimbă nicio valoare: spune doar ce foaie nu e la zi (sau ce lipsește din registru).
    cash_tol: diferențele de numerar sub 1 unitate de valută sunt rotunjiri și nu se raportează.
    """
    out = []

    def qty_map(frame):
        if frame is None or frame.empty:
            return {}
        return frame.groupby(frame["Symbol"].astype(str).str.upper())["Quantity"].sum().to_dict()

    reg = {**qty_map(ledger_pf), **qty_map(ledger_bonds)}
    sheet = {**qty_map(sheet_pf), **qty_map(sheet_bonds)}
    for sym in sorted(set(reg) | set(sheet)):
        r, f = reg.get(sym), sheet.get(sym)
        if r is None:
            out.append(f"{sym}: în foi ({format_qty(f)}), dar nu în registru; nu intră în diversificare.")
        elif f is None:
            out.append(f"{sym}: în registru ({format_qty(r)}), dar nu în foi.")
        elif abs(r - f) > qty_tol:
            out.append(f"{sym}: registru {format_qty(r)}, foi {format_qty(f)}.")

    def cash_map(frame, col):
        if frame is None or frame.empty:
            return {}
        b = frame["Broker"].astype(str).str.upper().replace({"IBRK": "IBKR"})
        return frame.groupby([b, frame["Currency"].astype(str).str.upper()])[col].sum().to_dict()

    rc, fc = cash_map(ledger_cash, "Amount"), cash_map(sheet_cash, "Amount")
    for key in sorted(set(rc) | set(fc)):
        r, f = rc.get(key, 0.0), fc.get(key, 0.0)
        if abs(r - f) >= cash_tol:
            out.append(f"Numerar {key[0]} {key[1]}: registru {format_qty(r, 2)}, foaia Cash {format_qty(f, 2)} "
                       f"(diferență {format_qty(f - r, 2)}).")
    return out


def format_qty(x, decimals=4):
    """Număr în format românesc, fără zerouri inutile la final (0,25; 1.234,5)."""
    if x is None or not np.isfinite(x):
        return "N/A"
    txt = f"{x:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if "," in txt:
        txt = txt.rstrip("0").rstrip(",")
    return txt


# =====================================================================================================================
# Expuneri
# =====================================================================================================================
def _share_table(values, total=None, label="Categorie"):
    """dict categorie → valoare RON → tabel (Categorie, ValoareRON, Pondere %) descrescător."""
    cols = [label, "ValoareRON", "Pondere %"]
    values = {k: v for k, v in values.items() if v and np.isfinite(v)}
    if not values:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame({label: list(values.keys()), "ValoareRON": list(values.values())})
    tot = float(total) if total else float(df["ValoareRON"].sum())
    df["Pondere %"] = df["ValoareRON"] / tot * 100 if tot > 0 else np.nan
    return df.sort_values(["ValoareRON", label], ascending=[False, True]).reset_index(drop=True)


def class_exposure(holdings):
    """Expunerea pe clase de active (tot portofoliul, inclusiv numerarul)."""
    vals = holdings.groupby("Class")["ValueRON"].sum().to_dict() if not holdings.empty else {}
    df = _share_table(vals, label="Clasă")
    if not df.empty:
        order = {c: i for i, c in enumerate(CLASS_ORDER)}
        df = df.assign(_o=df["Clasă"].map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)
    return df


def _row_split(rec, dimension, lookthrough):
    """Ponderile pe categorii pentru un rând, pe o dimensiune ('Regiune', 'Valuta', 'Sector'); None = exclus."""
    lt = (lookthrough or {}).get(str(rec.Symbol).upper(), {}).get(dimension)
    if dimension == "Regiune":
        if rec.Class == CLASS_CASH:
            return None
        if lt:
            return lt
        if rec.Class in (CLASS_GOLD, CLASS_CRYPTO):
            return {REGION_NONE: 1.0}
        if rec.Class == CLASS_ETF:
            return {SECTOR_ETF_UNSPLIT: 1.0}
        return {COUNTRY_REGION.get(rec.Country, NA): 1.0}
    if dimension == "Valuta":
        if rec.Class in (CLASS_CASH, CLASS_BOND):
            return {rec.Currency: 1.0}
        if lt:
            return lt
        if rec.Class == CLASS_GOLD:
            return {CURRENCY_GOLD: 1.0}
        if rec.Class == CLASS_CRYPTO:
            return {CURRENCY_CRYPTO: 1.0}
        if rec.Class == CLASS_ETF:
            return {rec.Currency: 1.0}          # fără defalcare: valuta de cotare (proxy)
        return {COUNTRY_CURRENCY.get(rec.Country, rec.Currency): 1.0}
    if dimension == "Sector":
        if rec.Class not in EQUITY_CLASSES:
            return None
        if lt:
            return lt
        if rec.Class == CLASS_ETF:
            return {SECTOR_ETF_UNSPLIT: 1.0}
        return {rec.Sector or NA: 1.0}
    raise ValueError(f"dimensiune necunoscută: {dimension}")


def exposure(holdings, dimension, lookthrough=None, classes=None):
    """Expunerea pe o dimensiune, cu defalcarea ETF-urilor: expunereₖ = Σᵢ Vᵢ · aᵢₖ.

    classes: restrânge baza (ex. doar acțiunile pentru regiuni și sectoare). Ponderile sunt față de baza inclusă.
    """
    vals = {}
    if holdings is None or holdings.empty:
        return _share_table(vals)
    base = holdings if classes is None else holdings[holdings["Class"].isin(classes)]
    for rec in base.itertuples(index=False):
        split = _row_split(rec, dimension, lookthrough)
        if split is None:
            continue
        for cat, w in split.items():
            vals[cat] = vals.get(cat, 0.0) + rec.ValueRON * w
    return _share_table(vals)


def listing_currency_exposure(holdings):
    """Valuta de cotare (în ce monedă se tranzacționează), pentru comparația cu valuta expunerii."""
    vals = holdings.groupby("Currency")["ValueRON"].sum().to_dict() if not holdings.empty else {}
    return _share_table(vals)


def sector_super_exposure(sector_table):
    """Ciclic / defensiv / sensibil, din tabelul de sectoare (ETF nedefalcat și N/A rămân separate)."""
    vals = {}
    for rec in sector_table.itertuples(index=False):
        grp = SECTOR_SUPER.get(rec.Categorie, rec.Categorie)
        vals[grp] = vals.get(grp, 0.0) + rec.ValoareRON
    return _share_table(vals)


def reference_weights(lookthrough, dimension, symbol=GLOBAL_REFERENCE):
    """Ponderile portofoliului global de piață (din defalcarea lui VWCE) pe o dimensiune; {} dacă lipsește."""
    return dict((lookthrough or {}).get(symbol, {}).get(dimension, {}))


def active_deviation(table, reference):
    """Abaterea față de referință, în puncte procentuale, pe categoriile din oricare parte.
    Categoriile din afara referinței (România, ETF nedefalcat, N/A) au referința 0."""
    cols = ["Categorie", "Portofoliu %", "Global %", "Abatere pp"]
    if table is None or table.empty or not reference:
        return pd.DataFrame(columns=cols)
    known = table[~table["Categorie"].isin([NA, SECTOR_ETF_UNSPLIT, REGION_NONE])]
    tot = known["ValoareRON"].sum()
    if tot <= 0:
        return pd.DataFrame(columns=cols)
    port = (known.set_index("Categorie")["ValoareRON"] / tot * 100).to_dict()
    cats = list(dict.fromkeys(list(port) + list(reference)))
    rows = [{"Categorie": c, "Portofoliu %": port.get(c, 0.0), "Global %": reference.get(c, 0.0) * 100} for c in cats]
    df = pd.DataFrame(rows)
    df["Abatere pp"] = df["Portofoliu %"] - df["Global %"]
    return df.sort_values("Abatere pp", key=lambda s: -s.abs()).reset_index(drop=True)


def broker_exposure(holdings):
    """Valoarea pe broker (poziții + numerar)."""
    vals = holdings.groupby("Broker")["ValueRON"].sum().to_dict() if not holdings.empty else {}
    return _share_table(vals, label="Broker")


# =====================================================================================================================
# Concentrare
# =====================================================================================================================
CONCENTRATION_EXCLUDED = (CLASS_CASH, CLASS_BOND)


def concentration(holdings):
    """HHI pe emitent, pe componenta riscantă (fără numerar și fără titlurile de stat): (dict).

    Titlurile de stat sunt excluse ca în limitele de emitent ale fondurilor UCITS (care scutesc titlurile de stat):
    riscul lor e riscul suveran, nu riscul unei companii; ponderea lor se vede la Clase. ETF-urile contează ca o linie
    (sunt diversificate în interior, deci HHI-ul le supraestimează concentrarea — efect prudent)."""
    inv = holdings[~holdings["Class"].isin(CONCENTRATION_EXCLUDED)] if not holdings.empty else holdings
    if inv is None or inv.empty or inv["ValueRON"].sum() <= 0:
        return {"hhi": None, "n_eff": None, "top5": None, "largest": None, "largest_pct": None, "n": 0,
                "weights": pd.Series(dtype="float64")}
    w = inv.groupby("Issuer")["ValueRON"].sum()
    w = (w / w.sum()).sort_values(ascending=False)
    hhi = float((w ** 2).sum())
    return {"hhi": hhi, "n_eff": 1.0 / hhi, "top5": float(w.iloc[:5].sum()), "largest": w.index[0],
            "largest_pct": float(w.iloc[0]), "n": int(len(w)), "weights": w}


def hhi_if_capped(weights, name, cap):
    """HHI dacă emitentul `name` ar fi redus la `cap`, iar diferența ar merge proporțional la ceilalți."""
    w = pd.Series(weights, dtype="float64").copy()
    if name not in w.index or w[name] <= cap:
        return float((w ** 2).sum())
    excess = w[name] - cap
    others = w.drop(index=name)
    if others.sum() <= 0:
        return float((w ** 2).sum())
    w[others.index] = others + excess * others / others.sum()
    w[name] = cap
    return float((w ** 2).sum())


# =====================================================================================================================
# Risc
# =====================================================================================================================
def ron_price_frame(closes, currencies, fx_closes):
    """Prețurile în RON: închiderea × cursul zilei pentru valuta de cotare. Doar zilele lucrătoare (cripto se
    tranzacționează și în weekend); golurile de calendar între burse se completează înainte (ffill), niciodată înapoi.

    closes    : DataFrame închideri (coloane = simboluri, în valuta de cotare)
    currencies: dict simbol → valuta de cotare
    fx_closes : DataFrame cu coloane = valute ('EUR', 'USD'), lei pe unitate
    """
    if closes is None or closes.empty:
        return pd.DataFrame()
    idx = closes.index[closes.index.dayofweek < 5]
    out = {}
    fx = fx_closes.reindex(idx).ffill() if fx_closes is not None and not fx_closes.empty else pd.DataFrame(index=idx)
    for sym in closes.columns:
        px = closes[sym].reindex(idx).ffill(limit=5)
        cur = currencies.get(sym)
        if cur == "RON":
            out[sym] = px
        elif cur in fx.columns:
            out[sym] = px * fx[cur]
    return pd.DataFrame(out, index=idx)


def risk_decomposition(returns, weights, cov_fn=None, periods=252):
    """Riscul componentei riscante: dict cu sigma anualizat, contribuțiile la risc, raportul de diversificare (DR) și
    numărul efectiv de pariuri (ENB, Meucci 2009).

    returns : DataFrame randamente zilnice (fără NaN), coloanele = simboluri
    weights : dict simbol → pondere (se normalizează pe coloanele prezente)
    cov_fn  : funcție randamente → matrice covarianță zilnică (Ledoit-Wolf în aplicație); implicit covarianța de eșantion

    RCᵢ = wᵢ(Σw)ᵢ / σₚ² (suma = 1). DR = Σwᵢσᵢ / σₚ. ENB = exp(−Σpⱼ ln pⱼ), pⱼ = (eⱼᵀw)²λⱼ / σₚ².
    """
    syms = [s for s in returns.columns if s in weights]
    n_obs = int(len(returns))
    if len(syms) < 2 or n_obs < MIN_RISK_OBS:
        return {"ok": False, "n_obs": n_obs, "n_assets": len(syms)}
    r = returns[syms].to_numpy(dtype="float64")
    w = np.array([weights[s] for s in syms], dtype="float64")
    w = w / w.sum()
    cov = np.asarray(cov_fn(r) if cov_fn else np.cov(r, rowvar=False), dtype="float64") * periods
    var_p = float(w @ cov @ w)
    if var_p <= 0:
        return {"ok": False, "n_obs": n_obs, "n_assets": len(syms)}
    sigma_p = math.sqrt(var_p)
    marginal = cov @ w
    rc = w * marginal / var_p
    vols = np.sqrt(np.diag(cov))
    dr = float(w @ vols) / sigma_p
    lam, vec = np.linalg.eigh(cov)
    lam = np.clip(lam, 0.0, None)
    p = (vec.T @ w) ** 2 * lam / var_p
    p = p[p > 1e-12]
    enb = float(np.exp(-(p * np.log(p)).sum()))
    corr = cov / np.outer(vols, vols)
    iu = np.triu_indices(len(syms), 1)
    table = pd.DataFrame({"Simbol": syms, "Pondere %": w * 100, "Contribuție risc %": rc * 100,
                          "Volatilitate %": vols * 100})
    table["Risc/Pondere"] = table["Contribuție risc %"] / table["Pondere %"]
    table = table.sort_values("Contribuție risc %", ascending=False).reset_index(drop=True)
    return {"ok": True, "n_obs": n_obs, "n_assets": len(syms), "sigma": sigma_p, "dr": dr, "enb": enb,
            "avg_corr": float(corr[iu].mean()), "table": table, "cov": cov, "weights": w, "symbols": syms}


def rc_if_scaled(cov, weights, i, factor):
    """Contribuția la risc a activului i după ce ponderea lui e înmulțită cu `factor` și restul renormalizat."""
    w = np.array(weights, dtype="float64").copy()
    w[i] *= factor
    w = w / w.sum()
    var_p = float(w @ cov @ w)
    return float(w[i] * (cov @ w)[i] / var_p) if var_p > 0 else None


# =====================================================================================================================
# Propuneri
# =====================================================================================================================
def _fmt(x, d=1):
    s = f"{x:,.{d}f}"
    return s.replace(",", " ").replace(".", ",")


def proposals(holdings, conc, sectors, regions, econ_ccy, risk, eur_ron=None, global_sector=None, global_region=None):
    """Lista propunerilor (R1–R9). Fiecare: id, dimensiune, nivel ('Concentrat'/'Atenție'/'Info'), titlu,
    observație, efect (ce s-ar schimba). Fără îndemnuri de cumpărare/vânzare: doar cifre și efectul lor."""
    out = []
    total = float(holdings["ValueRON"].sum()) if not holdings.empty else 0.0
    if total <= 0:
        return out

    # R1 — acțiune individuală peste 10%
    stocks = holdings[holdings["Class"] == CLASS_STOCK].groupby("Issuer")["ValueRON"].sum() / total
    for name, w in stocks.sort_values(ascending=False).items():
        if w > MAX_SINGLE_STOCK and conc.get("hhi"):
            w_inv = conc["weights"].get(name)
            base = total - holdings.loc[holdings["Class"].isin(CONCENTRATION_EXCLUDED), "ValueRON"].sum()
            cap_inv = MAX_SINGLE_STOCK * total / base if base > 0 else None
            new_hhi = hhi_if_capped(conc["weights"], name, cap_inv) if w_inv is not None and cap_inv else None
            eff = (f"La {_fmt(MAX_SINGLE_STOCK * 100, 0)}% din total, HHI ar scădea de la {_fmt(conc['hhi'], 3)} "
                   f"la {_fmt(new_hhi, 3)} (N efectiv de la {_fmt(conc['n_eff'])} la {_fmt(1 / new_hhi)})."
                   if new_hhi else "")
            out.append({"id": "R1", "dim": "Concentrare", "nivel": "Concentrat",
                        "titlu": f"{name}: {_fmt(w * 100)}% din portofoliu",
                        "observatie": f"O singură acțiune peste pragul de {_fmt(MAX_SINGLE_STOCK * 100, 0)}%: "
                                      "un eveniment specific companiei (rezultate, litigiu) mișcă vizibil tot portofoliul.",
                        "efect": eff})

    # R2 — sector supraponderat (pe componenta de acțiuni)
    if sectors is not None and not sectors.empty:
        eq_total = float(sectors["ValoareRON"].sum())
        for rec in sectors.itertuples(index=False):
            if rec.Categorie in (NA, SECTOR_ETF_UNSPLIT):
                continue
            share = rec.ValoareRON / eq_total
            ref = (global_sector or {}).get(rec.Categorie)
            rel = ref is not None and ref > 0 and share > SECTOR_REL_MULT * ref and share > SECTOR_REL_FLOOR
            if share > MAX_SECTOR or rel:
                need = rec.ValoareRON / MAX_SECTOR - eq_total if share > MAX_SECTOR else None
                ref_txt = f" (piața globală: {_fmt(ref * 100)}%)" if ref is not None else ""
                eff = (f"Sub {_fmt(MAX_SECTOR * 100, 0)}% s-ar ajunge cu ~{_fmt(need, 0)} RON investiți în alte sectoare, "
                       "fără vânzări." if need and need > 0 else "")
                out.append({"id": "R2", "dim": "Sectoare", "nivel": "Concentrat" if share > MAX_SECTOR else "Atenție",
                            "titlu": f"{SECTOR_RO.get(rec.Categorie, rec.Categorie)}: {_fmt(share * 100)}% din acțiuni{ref_txt}",
                            "observatie": "Un sector supraponderat leagă portofoliul de ciclul și reglementarea acelui sector.",
                            "efect": eff})

    # R3 — abatere de regiune față de piața globală
    dev = active_deviation(regions, global_region)
    for rec in dev.itertuples(index=False):
        if abs(rec[3]) > MAX_REGION_GAP_PP:
            extra = (" Preferința pentru piața de acasă e o alegere legitimă (costuri, cunoaștere, valută), "
                     "dar riscul României devine dominant." if rec.Categorie == "România" else "")
            out.append({"id": "R3", "dim": "Regiuni", "nivel": "Atenție",
                        "titlu": f"{rec.Categorie}: {_fmt(rec[1])}% față de {_fmt(rec[2])}% în piața globală",
                        "observatie": f"Abatere de {_fmt(rec[3])} puncte procentuale față de portofoliul global de piață "
                                      f"(prag {_fmt(MAX_REGION_GAP_PP, 0)} pp).{extra}",
                        "efect": ""})

    # R4 — puține pariuri independente; cauza (corelație sau concentrare) decide textul
    if risk and risk.get("ok") and (risk["enb"] < MIN_ENB or risk["dr"] < MIN_DR):
        top = risk["table"].iloc[0]
        if risk["avg_corr"] < 0.3:
            obs = (f"Corelația medie între poziții e mică ({_fmt(risk['avg_corr'], 2)}), deci cauza nu e mișcarea "
                   f"împreună, ci concentrarea: {top['Simbol']} aduce {_fmt(top['Contribuție risc %'])}% din risc.")
            eff = ("Ponderi mai echilibrate între pozițiile existente cresc numărul de pariuri; vezi R1 și R5 pentru "
                   "pozițiile care domină.")
        else:
            obs = (f"Corelația medie între poziții e {_fmt(risk['avg_corr'], 2)}: pozițiile se mișcă împreună, deci "
                   "numărul lor exagerează diversificarea reală.")
            eff = ("Un activ slab corelat cu restul (corelație sub 0,3: de exemplu aur sau o altă regiune) crește "
                   "direct raportul de diversificare.")
        out.append({"id": "R4", "dim": "Risc", "nivel": "Atenție",
                    "titlu": f"{_fmt(risk['enb'])} pariuri independente, raport de diversificare {_fmt(risk['dr'], 2)}",
                    "observatie": obs, "efect": eff})

    # R5 — poziție „scumpă” în risc
    if risk and risk.get("ok"):
        for i, rec in enumerate(risk["table"].itertuples(index=False)):
            ratio, rc = rec[4], rec[2] / 100
            if ratio > RC_RATIO and rc > RC_MIN:
                j = risk["symbols"].index(rec.Simbol)
                half = rc_if_scaled(risk["cov"], risk["weights"], j, 0.5)
                out.append({"id": "R5", "dim": "Risc", "nivel": "Atenție",
                            "titlu": f"{rec.Simbol}: {_fmt(rec[1])}% din bani, {_fmt(rec[2])}% din risc",
                            "observatie": f"Aduce de {_fmt(ratio)}× mai mult risc decât ponderea lui "
                                          f"(volatilitate {_fmt(rec[3])}% pe an).",
                            "efect": f"La jumătate din pondere, contribuția la risc ar scădea la ~{_fmt(half * 100)}%."
                            if half is not None else ""})

    # R6 — numerar
    cash = float(holdings.loc[holdings["Class"] == CLASS_CASH, "ValueRON"].sum())
    cw = cash / total
    if cw < CASH_MIN:
        out.append({"id": "R6", "dim": "Clase", "nivel": "Atenție", "titlu": f"Numerar {_fmt(cw * 100)}%",
                    "observatie": "Rezervă mică: o oportunitate sau o nevoie de bani ar cere vânzări.",
                    "efect": f"Rezerva ajunge la {_fmt(CASH_MIN * 100, 0)}% cu încă ~{_fmt(CASH_MIN * total - cash, 0)} RON."})
    elif cw > CASH_MAX:
        out.append({"id": "R6", "dim": "Clase", "nivel": "Atenție", "titlu": f"Numerar {_fmt(cw * 100)}%",
                    "observatie": "Numerarul neinvestit pierde din randament (cash drag) și din puterea de cumpărare.",
                    "efect": f"Peste pragul de {_fmt(CASH_MAX * 100, 0)}% sunt ~{_fmt(cash - CASH_MAX * total, 0)} RON."})

    # R7 — broker peste plafonul de compensare
    if eur_ron:
        limit = BROKER_LIMIT_EUR * eur_ron
        for rec in broker_exposure(holdings).itertuples(index=False):
            if rec.Broker != "Necunoscut" and rec.ValoareRON > limit:
                out.append({"id": "R7", "dim": "Brokeri", "nivel": "Atenție",
                            "titlu": f"{rec.Broker}: {_fmt(rec.ValoareRON, 0)} RON",
                            "observatie": f"Peste plafonul minim UE de compensare a investitorilor "
                                          f"({_fmt(BROKER_LIMIT_EUR, 0)} EUR ≈ {_fmt(limit, 0)} RON). Instrumentele sunt "
                                          "ținute separat de banii brokerului; plafonul contează doar dacă brokerul cade "
                                          "și lipsesc active. Schema exactă (RO, PL, IE) diferă: verifică la broker.",
                            "efect": f"Peste plafon: ~{_fmt(rec.ValoareRON - limit, 0)} RON."})

    # R8 — fragmentare
    small = holdings[(holdings["Class"] != CLASS_CASH)].groupby("Symbol")["ValueRON"].sum() / total
    small = small[small < MIN_POSITION]
    if not small.empty:
        out.append({"id": "R8", "dim": "Concentrare", "nivel": "Info",
                    "titlu": f"{len(small)} poziții sub {_fmt(MIN_POSITION * 100, 0)}%: {', '.join(sorted(small.index))}",
                    "observatie": "Pozițiile foarte mici nu schimbă rezultatul portofoliului, dar cer urmărire.",
                    "efect": f"Împreună: {_fmt(small.sum() * 100)}% din total."})

    # R9 — o valută străină dominantă (expunere economică)
    if econ_ccy is not None and not econ_ccy.empty:
        for rec in econ_ccy.itertuples(index=False):
            if rec.Categorie in HOME_BLOC + (CURRENCY_GOLD, CURRENCY_CRYPTO):
                continue
            if rec[2] / 100 > MAX_FOREIGN_CCY:
                out.append({"id": "R9", "dim": "Valută", "nivel": "Concentrat",
                            "titlu": f"{rec.Categorie}: {_fmt(rec[2])}% din expunerea economică",
                            "observatie": "Cursul acestei valute față de leu ajunge să conteze cât o clasă de active.",
                            "efect": ""})
    return out


DIMENSIONS = ["Clase", "Valută", "Regiuni", "Sectoare", "Concentrare", "Risc", "Brokeri"]
_LEVEL_RANK = {"Bine": 0, "Info": 0, "Atenție": 1, "Concentrat": 2}


def dimension_status(props, conc=None, risk=None):
    """Starea pe dimensiune: cea mai severă propunere; concentrarea ia în calcul și N efectiv
    (< 5 Concentrat, < 10 Atenție); riscul fără date suficiente e N/A."""
    status = {d: "Bine" for d in DIMENSIONS}
    for p in props:
        if _LEVEL_RANK[p["nivel"]] > _LEVEL_RANK[status[p["dim"]]]:
            status[p["dim"]] = p["nivel"]
    if conc and conc.get("n_eff") is not None:
        lvl = "Concentrat" if conc["n_eff"] < 5 else ("Atenție" if conc["n_eff"] < 10 else "Bine")
        if _LEVEL_RANK[lvl] > _LEVEL_RANK[status["Concentrare"]]:
            status["Concentrare"] = lvl
    if not (risk and risk.get("ok")):
        status["Risc"] = NA
    return status


# =====================================================================================================================
# Profil din SEC (rezervă când Yahoo nu trimite sectorul / țara; Yahoo refuză des `info` de pe Streamlit Cloud)
# =====================================================================================================================
_US_STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC "
                 "ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR".split())
_SEC_COUNTRY_FIX = {"Korea, Republic Of": "South Korea", "Taiwan, Province Of China": "Taiwan",
                    "Netherlands": "Netherlands", "United Kingdom": "United Kingdom", "Hong Kong": "Hong Kong"}


def sec_country(submissions):
    """Țara sediului (adresa „business” din `submissions` SEC): cod de stat american → United States; altfel
    descrierea țării (ex. „DENMARK” → Denmark). None dacă lipsește."""
    addr = ((submissions or {}).get("addresses") or {}).get("business") or {}
    code = str(addr.get("stateOrCountry") or "").upper().strip()
    if code in _US_STATES:
        return "United States"
    desc = str(addr.get("stateOrCountryDescription") or "").strip()
    if not desc or desc.upper() == code:
        return None
    name = desc.title()
    return _SEC_COUNTRY_FIX.get(name, name)


def sec_profile(submissions, sic_to_sector):
    """(sector în vocabularul Yahoo, țară) din `submissions` SEC; sic_to_sector = analytics.sic_sector.sic_sector."""
    sic = (submissions or {}).get("sic")
    sector = sic_to_sector(sic) if sic not in (None, "") else None
    return sector, sec_country(submissions)


# =====================================================================================================================
# Risc explicat: istoric (VaR, CVaR, scădere maximă), pe grupe, perechi corelate, text
# =====================================================================================================================
VAR_LEVEL = 0.95


def historical_risk(returns, weights, level=VAR_LEVEL):
    """Indicatori istorici pe randamentele zilnice ale componentei riscante, la ponderile de azi (dict).

    VaR istoric 1 zi = −cuantila (1 − nivel) a randamentelor; CVaR = −media randamentelor sub acea cuantilă;
    scăderea maximă = cea mai mare cădere de la un vârf, pe valoarea cumulată; cea mai slabă zi / săptămână (5 zile)
    / lună (21 de zile) pe ferestre glisante. Toate în fracții (0,02 = 2%). Ponderile constante (rebalansare zilnică):
    o aproximare a portofoliului de azi ținut un an, nu performanța ta realizată.
    """
    syms = [s for s in returns.columns if s in weights]
    if not syms or len(returns) < MIN_RISK_OBS:
        return None
    w = pd.Series({s: weights[s] for s in syms}, dtype="float64")
    w = w / w.sum()
    r = returns[syms].mul(w, axis=1).sum(axis=1)
    q = float(r.quantile(1 - level))
    tail = r[r <= q]
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    roll = lambda n: float(((1 + r).rolling(n).apply(np.prod, raw=True) - 1).min()) if len(r) >= n else None
    return {"var": -q, "cvar": float(-tail.mean()) if not tail.empty else None, "max_dd": float(-dd.min()),
            "dd_date": dd.idxmin(), "worst_day": float(r.min()), "worst_day_date": r.idxmin(),
            "worst_week": roll(5), "worst_month": roll(21), "n_obs": int(len(r)), "series": r}


def group_of(symbol, cls, region_split):
    """Grupa de piață pentru riscul pe grupe: aur și cripto separat; altfel regiunea (ETF: defalcarea lui)."""
    if cls == CLASS_GOLD:
        return {"Aur": 1.0}
    if cls == CLASS_CRYPTO:
        return {"Cripto": 1.0}
    return region_split or {NA: 1.0}


def risk_by_group(risk, splits):
    """Contribuția la risc și ponderea, adunate pe grupe (dict simbol → {grupă: fracție}). Un ETF se împarte pe
    grupe proporțional cu defalcarea lui (proxy: presupune aceeași volatilitate în toate părțile)."""
    cols = ["Grupă", "Pondere %", "Contribuție risc %"]
    if not risk or not risk.get("ok"):
        return pd.DataFrame(columns=cols)
    acc = {}
    for rec in risk["table"].itertuples(index=False):
        for grp, f in (splits.get(rec.Simbol) or {NA: 1.0}).items():
            a = acc.setdefault(grp, [0.0, 0.0])
            a[0] += rec[1] * f
            a[1] += rec[2] * f
    df = pd.DataFrame([{"Grupă": g, "Pondere %": v[0], "Contribuție risc %": v[1]} for g, v in acc.items()])
    return df.sort_values("Contribuție risc %", ascending=False).reset_index(drop=True)[cols]


def top_correlated_pairs(risk, n=5):
    """Cele mai corelate `n` perechi (din covarianța folosită la risc)."""
    if not risk or not risk.get("ok"):
        return pd.DataFrame(columns=["Pereche", "Corelație"])
    cov, syms = risk["cov"], risk["symbols"]
    vol = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vol, vol)
    rows = [{"Pereche": f"{syms[i]} – {syms[j]}", "Corelație": float(corr[i, j])}
            for i in range(len(syms)) for j in range(i + 1, len(syms))]
    return pd.DataFrame(rows).sort_values("Corelație", ascending=False).head(n).reset_index(drop=True)


def risk_story(risk, hist, risky_ron, total_ron):
    """Interpretarea în cuvinte, cu cifrele portofoliului (listă de fraze). Banii: componenta riscantă în lei; partea
    din tot portofoliul presupune titlurile și numerarul fără variație zilnică (proxy: le subestimează riscul)."""
    out = []
    if not risk or not risk.get("ok"):
        return out
    share = risky_ron / total_ron if total_ron else None
    sig = risk["sigma"]
    out.append(f"**Cât oscilează.** Partea riscantă ({_fmt(risky_ron, 0)} RON"
               + (f", {_fmt(share * 100)}% din total" if share else "") + f") are o volatilitate de {_fmt(sig * 100)}% "
               f"pe an: într-un an obișnuit (±1σ, ~2 ani din 3) valoarea ei se abate cu până la ~{_fmt(sig * risky_ron, 0)} "
               f"RON de la medie; într-un an slab (−2σ, ~1 an din 40) cu ~{_fmt(2 * sig * risky_ron, 0)} RON.")
    if share:
        out.append(f"**Pe tot portofoliul** asta înseamnă ~{_fmt(sig * share * 100)}% pe an, pentru că titlurile de stat "
                   "și numerarul nu au variație zilnică în calcul (proxy: au totuși risc de dobândă și de inflație).")
    if hist:
        out.append(f"**Într-o zi proastă.** În 1 zi din 20, pierderea a depășit {_fmt(hist['var'] * 100, 2)}% "
                   f"(~{_fmt(hist['var'] * risky_ron, 0)} RON; VaR istoric 95%); în acele zile, media a fost "
                   f"{_fmt((hist['cvar'] or 0) * 100, 2)}% (~{_fmt((hist['cvar'] or 0) * risky_ron, 0)} RON; CVaR).")
        out.append(f"**Cel mai rău episod din ultimul an** (ponderile de azi aplicate pe trecut): scădere maximă "
                   f"{_fmt(hist['max_dd'] * 100)}% (~{_fmt(hist['max_dd'] * risky_ron, 0)} RON), cea mai slabă zi "
                   f"{_fmt(hist['worst_day'] * 100)}%" + (f", cea mai slabă lună {_fmt(hist['worst_month'] * 100)}%"
                                                          if hist.get("worst_month") is not None else "") + ".")
    top = risk["table"].iloc[0]
    corr = risk["avg_corr"]
    if corr < 0.3:
        why = (f"Corelația medie e mică ({_fmt(corr, 2)}): pozițiile nu se mișcă împreună. Numărul mic de pariuri "
               f"independente ({_fmt(risk['enb'])}) vine din concentrare: {top['Simbol']} singură aduce "
               f"{_fmt(top['Contribuție risc %'])}% din risc.")
    else:
        why = (f"Corelația medie e {_fmt(corr, 2)}: pozițiile tind să se miște împreună, deci numărul lor exagerează "
               f"diversificarea ({_fmt(risk['enb'])} pariuri independente).")
    out.append(f"**De ce.** {why} Raportul de diversificare {_fmt(risk['dr'], 2)} înseamnă că riscul portofoliului e "
               f"cu ~{_fmt((1 - 1 / risk['dr']) * 100, 0)}% mai mic decât suma riscurilor pozițiilor luate separat.")
    return out
