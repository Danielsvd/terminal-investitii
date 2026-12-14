"""Foaia `Portofoliu` din `portofoliu_db`: sursa pozițiilor deschise (acțiuni și ETF-uri).

Daniel o actualizează manual după fiecare tranzacție: Symbol, Date, Quantity, AvgPrice, Currency.
Registrul `Tranzactii` rămâne sursa pentru ce foaia nu are: realizat, dividende, impozite,
comisioane, numerar, XIRR, TWR și titlurile de stat (care nu se trec în `Portofoliu`).

Funcții pure: fără Streamlit, fără rețea. O celulă lipsă sau invalidă nu devine 0.
"""
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from data.helpers import smart_to_float

PORTFOLIO_COLUMNS = ["Symbol", "Date", "Quantity", "AvgPrice", "Currency"]


def _norm(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", "", text).lower()


def cell_number(value):
    """Număr dintr-o celulă: valorile numerice (citite cu UNFORMATTED_VALUE) trec neschimbate;
    textul trece prin smart_to_float. Gol, eroare de foaie sau text fără cifre → None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    s = str(value).strip()
    if not s or s.startswith("#") or not re.search(r"\d", s):
        return None
    return smart_to_float(s)


def parse_portfolio_values(values):
    """Rândurile foii `Portofoliu` (antet + rânduri, ca din get_all_values) → (DataFrame, probleme).

    Coloane: Symbol, Date, Quantity, AvgPrice, Currency. Simbolurile și monedele sunt cu majuscule.
    Rândurile fără simbol sunt ignorate. Cantitate lipsă sau ≤ 0 → rândul e sărit și semnalat.
    Preț mediu lipsă → AvgPrice NaN (costul necunoscut, nu 0), semnalat.
    Un simbol trecut de mai multe ori e adunat: cantitățile se însumează, prețul mediu e ponderat.
    """
    problems = []
    empty = pd.DataFrame(columns=PORTFOLIO_COLUMNS)
    if not values:
        return empty, ["Foaia Portofoliu e goală."]
    header = [_norm(h) for h in values[0]]
    idx = {}
    for col in PORTFOLIO_COLUMNS:
        if _norm(col) in header:
            idx[col] = header.index(_norm(col))
    missing = [c for c in ("Symbol", "Quantity", "AvgPrice", "Currency") if c not in idx]
    if missing:
        return empty, [f"Foaia Portofoliu nu are coloanele: {', '.join(missing)}."]

    def cell(row, col):
        i = idx.get(col)
        return row[i] if i is not None and i < len(row) else None

    rows = []
    for n, row in enumerate(values[1:], start=2):
        sym = str(cell(row, "Symbol") or "").strip().upper()
        if not sym:
            continue
        qty = cell_number(cell(row, "Quantity"))
        avg = cell_number(cell(row, "AvgPrice"))
        cur = str(cell(row, "Currency") or "").strip().upper()
        if qty is None or qty <= 0:
            problems.append(f"Portofoliu, rândul {n} ({sym}): cantitate lipsă sau ≤ 0; rândul nu intră în calcul.")
            continue
        if not cur:
            problems.append(f"Portofoliu, rândul {n} ({sym}): moneda lipsește; rândul nu intră în calcul.")
            continue
        if avg is None or avg <= 0:
            problems.append(f"Portofoliu, rândul {n} ({sym}): preț mediu lipsă; costul și nerealizatul rămân N/A.")
            avg = np.nan
        date = cell(row, "Date")
        rows.append({"Symbol": sym, "Date": "" if date is None else str(date).strip(),
                     "Quantity": float(qty), "AvgPrice": float(avg), "Currency": cur})
    if not rows:
        return empty, problems or ["Foaia Portofoliu nu are poziții."]

    merged = {}
    for r in rows:
        m = merged.get(r["Symbol"])
        if m is None:
            merged[r["Symbol"]] = dict(r, _cost=r["Quantity"] * r["AvgPrice"], _n=1)
            continue
        m["_n"] += 1
        m["Quantity"] += r["Quantity"]
        m["_cost"] += r["Quantity"] * r["AvgPrice"]    # NaN dacă oricare preț lipsește
        m["Date"] = r["Date"] or m["Date"]
    dups = sorted(s for s, m in merged.items() if m["_n"] > 1)
    if dups:
        problems.append(f"Simboluri trecute de mai multe ori în Portofoliu (adunate): {', '.join(dups)}.")
    df = pd.DataFrame([{**{k: v for k, v in m.items() if not k.startswith("_")},
                        "AvgPrice": m["_cost"] / m["Quantity"]} for m in merged.values()])
    return df[PORTFOLIO_COLUMNS].reset_index(drop=True), problems


def infer_class(symbol, currency, known=None):
    """Clasa unui simbol: din registru dacă e cunoscut, altfel dedusă (.RO → Actiuni RO,
    USD → Actiuni SUA, restul → Actiuni UE). Întoarce (clasă, dedusă: bool)."""
    if known and symbol in known and known[symbol]:
        return known[symbol], False
    if symbol.endswith(".RO"):
        return "Actiuni RO", True
    if currency == "USD":
        return "Actiuni SUA", True
    return "Actiuni UE", True



# --- Foile `Cash` și `Preturi_manuale` pentru secțiunea „Diversificare” (14.12.2026) ------------------------------
CASH_COLUMNS = ["Broker", "Currency", "Amount", "Date"]
BOND_COLUMNS = ["Symbol", "Quantity", "Price", "Nominal", "Currency", "Date", "NominalProxy", "Maturity", "Coupon"]
DEFAULT_NOMINAL = 100.0


def _header_index(header_row, columns):
    header = [_norm(h) for h in header_row]
    return {c: header.index(_norm(c)) for c in columns if _norm(c) in header}


def _cell(row, idx, col):
    i = idx.get(col)
    return row[i] if i is not None and i < len(row) else None


def parse_cash_values(values):
    """Foaia `Cash` (Broker, Currency, Amount, Date) → (DataFrame, probleme).

    Sumele pot fi text în format RO („4.710,00 lei”, „187,00 $”). Rândul fără sumă sau fără monedă e sărit
    și semnalat (o sumă lipsă nu devine 0). Numele brokerului e păstrat; „IBRK” e normalizat la „IBKR”.
    """
    empty = pd.DataFrame(columns=CASH_COLUMNS)
    if not values:
        return empty, ["Foaia Cash e goală sau nu a putut fi citită."]
    idx = _header_index(values[0], CASH_COLUMNS)
    missing = [c for c in ("Broker", "Currency", "Amount") if c not in idx]
    if missing:
        return empty, [f"Foaia Cash nu are coloanele: {', '.join(missing)}."]
    rows, problems = [], []
    for n, row in enumerate(values[1:], start=2):
        broker = str(_cell(row, idx, "Broker") or "").strip()
        cur = str(_cell(row, idx, "Currency") or "").strip().upper()
        amount = cell_number(_cell(row, idx, "Amount"))
        if not broker and not cur and amount is None:
            continue
        if amount is None or not cur:
            problems.append(f"Cash, rândul {n}: sumă sau monedă lipsă; rândul nu intră în calcul.")
            continue
        if broker.upper() == "IBRK":
            broker = "IBKR"
        date = _cell(row, idx, "Date")
        rows.append({"Broker": broker or "Necunoscut", "Currency": cur, "Amount": float(amount),
                     "Date": "" if date is None else str(date).strip()})
    if not rows:
        return empty, problems
    return pd.DataFrame(rows, columns=CASH_COLUMNS), problems


def parse_sheet_date(value):
    """Data dintr-o celulă: AAAA-LL-ZZ (ISO) sau ZZ.LL.AAAA (format românesc; ziua întâi, nu luna).
    Gol sau necitibil → NaT (nu o dată ghicită)."""
    s = str(value or "").strip()
    if not s:
        return pd.NaT
    if re.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{4}", s):
        return pd.to_datetime(s.replace("/", "."), format="%d.%m.%Y", errors="coerce")
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def parse_bond_holdings(values):
    """Titlurile deținute din foaia `Preturi_manuale` (Symbol, Price, Date, Quantity, Currency, Nominal).

    Doar rândurile cu Quantity > 0 sunt dețineri; celelalte sunt simple prețuri manuale și se ignoră.
    Price = procent din nominal (ex. 103,78). Nominal lipsă → 100, marcat NominalProxy=True.
    Opțional: Scadenta (AAAA-LL-ZZ) și Cupon (% pe an), pentru durată; lipsă → None (fără test de dobândă).
    Preț sau monedă lipsă pe un rând cu cantitate → rândul e sărit și semnalat.
    """
    empty = pd.DataFrame(columns=BOND_COLUMNS)
    if not values:
        return empty, []
    idx = _header_index(values[0], ["Symbol", "Price", "Date", "Quantity", "Currency", "Nominal", "Scadenta", "Cupon"])
    if "Quantity" not in idx or "Symbol" not in idx or "Price" not in idx:
        return empty, []
    rows, problems = [], []
    for n, row in enumerate(values[1:], start=2):
        sym = str(_cell(row, idx, "Symbol") or "").strip().upper()
        qty = cell_number(_cell(row, idx, "Quantity"))
        if not sym or qty is None or qty <= 0:
            continue
        price = cell_number(_cell(row, idx, "Price"))
        cur = str(_cell(row, idx, "Currency") or "").strip().upper()
        if price is None or price <= 0 or not cur:
            problems.append(f"Preturi_manuale, rândul {n} ({sym}): preț sau monedă lipsă; titlul nu intră în calcul.")
            continue
        nominal = cell_number(_cell(row, idx, "Nominal"))
        proxy = nominal is None or nominal <= 0
        date = _cell(row, idx, "Date")
        # Coloane opționale (14.12.2026): Scadenta (AAAA-LL-ZZ) și Cupon (% pe an) → durata pentru testele de stres
        mat = parse_sheet_date(_cell(row, idx, "Scadenta"))
        coupon = cell_number(_cell(row, idx, "Cupon"))
        rows.append({"Symbol": sym, "Quantity": float(qty), "Price": float(price),
                     "Nominal": DEFAULT_NOMINAL if proxy else float(nominal), "Currency": cur,
                     "Date": "" if date is None else str(date).strip(), "NominalProxy": proxy,
                     "Maturity": None if pd.isna(mat) else mat, "Coupon": coupon})
    if not rows:
        return empty, problems
    return pd.DataFrame(rows, columns=BOND_COLUMNS), problems
