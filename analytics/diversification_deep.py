"""Diversificare — vederea în adâncime (14.12.2026, la cererea lui Daniel): expunerea totală la România, teste de stres
în lei, simulatorul „ce-ar fi dacă”, diversificarea veniturilor și istoricul lunar. Funcții pure: fără Streamlit, fără
rețea. Se sprijină pe `analytics.diversification` (pozițiile evaluate în RON, HOLDING_COLUMNS).

Toate scenariile de stres sunt IPOTETICE (șocuri alese, calibrate aproximativ pe episoade reale), nu predicții.
"""
from datetime import date

import numpy as np
import pandas as pd

from analytics import diversification as dv

# =====================================================================================================================
# 1. Expunerea totală la riscul România
# =====================================================================================================================
RO_EXPOSURE_LIMIT = 0.50     # R10: peste jumătate din avere legată de aceeași țară (regulă de bună practică, netestată)


def romania_exposure(holdings):
    """Riscul de țară adunat peste clase: acțiuni românești + titluri de stat RO + numerar în lei (dict).

    Numerarul în EUR/USD ținut la un broker român nu intră (riscul lui e valutar și de contrapartidă, nu de țară).
    """
    if holdings is None or holdings.empty:
        return {"total": 0.0, "pct": None, "parts": {}}
    total = float(holdings["ValueRON"].sum())
    stocks = holdings[(holdings["Class"] == dv.CLASS_STOCK) & (holdings["Country"] == "Romania")]["ValueRON"].sum()
    bonds = holdings[holdings["Class"] == dv.CLASS_BOND]["ValueRON"].sum()
    cash = holdings[(holdings["Class"] == dv.CLASS_CASH) & (holdings["Currency"] == "RON")]["ValueRON"].sum()
    parts = {"Acțiuni românești": float(stocks), "Titluri de stat RO": float(bonds), "Numerar în lei": float(cash)}
    ro = sum(parts.values())
    return {"total": ro, "pct": ro / total if total > 0 else None, "parts": parts}


# =====================================================================================================================
# 2. Titluri de stat: randament la maturitate și durata modificată
# =====================================================================================================================
def bond_metrics(price, coupon_pct, maturity, asof, freq=1):
    """Randamentul la maturitate (YTM) și durata modificată pentru un titlu cu cupon fix, preț în % din nominal.

    Fluxuri: cupon/freq la fiecare dată de cupon (înapoi de la scadență, cât timp e după azi) + 100 la scadență; timpul
    în ani = zile / 365,25. Prețul din foaie e curat: se adaugă cuponul acumulat de la ultima plată (proporțional cu
    timpul scurs din perioadă), apoi se rezolvă randamentul pe prețul plătit.
    Întoarce {"ytm", "mod_duration", "years"} sau None dacă datele lipsesc sau scadența a trecut.
    """
    if any(v is None or pd.isna(v) for v in (price, coupon_pct, maturity)) or price <= 0 or coupon_pct < 0:
        return None
    mat, now = pd.Timestamp(maturity), pd.Timestamp(asof)
    years = (mat - now).days / 365.25
    if years <= 0:
        return None
    dates, d = [], mat                                                        # datele cupoanelor, înapoi de la scadență
    while d > now:
        dates.append(d)
        d = d - pd.DateOffset(months=12 // freq)
    times = np.array(sorted((x - now).days / 365.25 for x in dates))
    n = len(times)
    cf = np.full(n, coupon_pct / freq)
    cf[-1] += 100.0
    # Prețul din foaie e curat (fără dobânda acumulată): prețul plătit = curat + cuponul acumulat de la ultima plată.
    accrued = coupon_pct / freq * max(0.0, 1.0 - float(times[0]) * freq)
    price = price + accrued

    def pv(y):
        return float((cf / (1 + y / freq) ** (times * freq)).sum())

    lo, hi = -0.5, 1.0
    if not (pv(lo) - price) * (pv(hi) - price) < 0:
        return None
    for _ in range(200):                                                      # bisecție: robustă, fără scipy
        mid = (lo + hi) / 2
        if (pv(lo) - price) * (pv(mid) - price) <= 0:
            hi = mid
        else:
            lo = mid
    y = (lo + hi) / 2
    disc = cf / (1 + y / freq) ** (times * freq)
    macaulay = float((times * disc).sum() / disc.sum())
    return {"ytm": y, "mod_duration": macaulay / (1 + y / freq), "years": years, "accrued": accrued}


# =====================================================================================================================
# 3. Teste de stres (ipotetice)
# =====================================================================================================================
SCENARIOS = [
    {"name": "Criză în România", "bet": -0.25, "sp": -0.05, "global": -0.05, "gold": 0.05, "crypto": -0.20,
     "ro_rates_pp": 2.0, "fx": {"EUR": 0.08, "USD": 0.08},
     "desc": "BET −25%, dobânzile RO +2 pp, leul −8% față de EUR și USD (ca în 2008–2009, mai blând)."},
    {"name": "Recesiune globală", "bet": -0.15, "sp": -0.25, "global": -0.22, "gold": 0.08, "crypto": -0.50,
     "ro_rates_pp": -0.5, "fx": {"EUR": 0.0, "USD": 0.03},
     "desc": "S&P 500 −25%, piața globală −22%, BET −15%, aur +8%, cripto −50%, dolarul +3% (ca în 2020 / 2008)."},
    {"name": "Șoc de dobânzi", "bet": -0.10, "sp": -0.15, "global": -0.15, "gold": -0.05, "crypto": -0.40,
     "ro_rates_pp": 2.0, "fx": {"EUR": 0.0, "USD": 0.0},
     "desc": "Dobânzile RO +2 pp, acțiunile −10…−15%, aur −5% (ca în 2022)."},
    {"name": "Leu mai puternic", "bet": 0.0, "sp": 0.0, "global": 0.0, "gold": 0.0, "crypto": 0.0,
     "ro_rates_pp": 0.0, "fx": {"EUR": -0.05, "USD": -0.08},
     "desc": "EUR −5% și USD −8% față de leu; restul neschimbat."},
    {"name": "Aur și cripto în cădere", "bet": 0.0, "sp": 0.0, "global": 0.0, "gold": -0.20, "crypto": -0.60,
     "ro_rates_pp": 0.0, "fx": {"EUR": 0.0, "USD": 0.0},
     "desc": "Aurul −20%, cripto −60%; restul neschimbat."},
]


def _local_shock(rec, sc, betas, durations, lookthrough):
    """Variația în moneda locală pentru o poziție (fracție) sau None dacă nu se poate estima (titlu fără durată)."""
    if rec.Class == dv.CLASS_CASH:
        return 0.0
    if rec.Class == dv.CLASS_GOLD:
        return sc["gold"]
    if rec.Class == dv.CLASS_CRYPTO:
        return sc["crypto"]
    if rec.Class == dv.CLASS_BOND:
        d = durations.get(rec.Symbol)
        if d is None:
            return None if sc["ro_rates_pp"] else 0.0
        return -d * sc["ro_rates_pp"] / 100.0
    beta = betas.get(rec.Symbol, 1.0)
    if rec.Class == dv.CLASS_ETF:
        reg = (lookthrough or {}).get(str(rec.Symbol).upper(), {}).get("Regiune") or {}
        us = reg.get("SUA", 0.0)
        return us * sc["sp"] + (1 - us) * sc["global"] if reg else sc["global"]
    if rec.Country == "Romania":
        return beta * sc["bet"]
    if rec.Country == "United States":
        return beta * sc["sp"]
    return beta * sc["global"]


def blume_beta(raw):
    """Beta ajustat Blume (1971): 2/3 × beta estimat + 1/3 × 1. Corectează revenirea spre 1 și atenuarea beta
    estimat pe un benchmark zgomotos (TVBETETF, ETF puțin lichid) sau pe un eșantion scurt (~52 de săptămâni)."""
    return None if raw is None or not np.isfinite(raw) else 2 / 3 * float(raw) + 1 / 3


# Valutele fără șoc propriu în scenarii urmează EUR sau USD (proxy): coroana daneză e legată de euro; aurul și cripto
# se prețuiesc în dolari; restul valutelor europene urmează euro, celelalte dolarul.
FX_PROXY = {"DKK": "EUR", "CHF": "EUR", "GBP": "EUR", "SEK": "EUR", "NOK": "EUR", "PLN": "EUR", "CZK": "EUR",
            "HUF": "EUR", dv.CURRENCY_GOLD: "USD", dv.CURRENCY_CRYPTO: "USD"}


def fx_shock(split, fx):
    """Șocul de curs față de leu pentru o poziție, ponderat pe valuta ECONOMICĂ a expunerii (nu pe valuta de cotare):
    VWCE cotat în EUR depinde ~60% de dolar; aurul cotat în EUR depinde de dolar. RON = 0."""
    out = 0.0
    for ccy, w in (split or {}).items():
        if ccy == "RON":
            continue
        key = ccy if ccy in fx else FX_PROXY.get(ccy, "USD")
        out += w * fx.get(key, 0.0)
    return out


def stress_test(holdings, scenarios=SCENARIOS, betas=None, durations=None, lookthrough=None):
    """Pierderea/câștigul în lei pe scenariu, pe clase și total: (DataFrame, titluri fără efectul dobânzii).

    Valoarea nouă = V_RON × (1 + șoc local) × (1 + șoc valutar al valutei expunerii față de leu). Acțiunile se
    mișcă cu beta × piața lor (beta lipsă = 1, proxy); ETF-urile după regiunea din defalcare; titlurile
    −durata modificată × Δdobândă (fără durată: doar efectul cursului, iar titlul e raportat); numerarul în valută
    doar prin curs.
    """
    betas, durations = betas or {}, durations or {}
    rows, skipped = [], set()
    total = float(holdings["ValueRON"].sum()) if not holdings.empty else 0.0
    for sc in scenarios:
        by_class, missing_ron = {}, 0.0
        for rec in holdings.itertuples(index=False):
            local = _local_shock(rec, sc, betas, durations, lookthrough)
            if local is None:                       # titlu fără durată: efectul dobânzii lipsește, cursul rămâne
                skipped.add(rec.Symbol)
                missing_ron += rec.ValueRON
                local = 0.0
            fx = fx_shock(dv._row_split(rec, "Valuta", lookthrough), sc["fx"])
            delta = rec.ValueRON * ((1 + local) * (1 + fx) - 1)
            by_class[rec.Class] = by_class.get(rec.Class, 0.0) + delta
        tot = sum(by_class.values())
        row = {"Scenariu": sc["name"], "Total RON": tot, "Total %": tot / total * 100 if total else np.nan,
               "Descriere": sc["desc"], "Fără dobândă RON": missing_ron}
        for cls in dv.CLASS_ORDER:
            row[cls] = by_class.get(cls, 0.0)
        rows.append(row)
    return pd.DataFrame(rows), sorted(skipped)


# =====================================================================================================================
# 4. Simulator „ce-ar fi dacă”
# =====================================================================================================================
SIM_TARGETS = {
    "VWCE.DE": {"label": "ETF global (VWCE)", "class": dv.CLASS_ETF, "currency": "EUR", "broker": "IBKR"},
    "SXR8.DE": {"label": "ETF S&P 500 (SXR8)", "class": dv.CLASS_ETF, "currency": "EUR", "broker": "IBKR"},
    "PPFB.DE": {"label": "Aur fizic (PPFB)", "class": dv.CLASS_GOLD, "currency": "EUR", "broker": "IBKR"},
    "TITLURI_RO": {"label": "Titluri de stat RO (EUR)", "class": dv.CLASS_BOND, "currency": "EUR",
                   "broker": "Tradeville"},
}


def simulate(holdings, allocations):
    """Mută bani din numerar în țintele din SIM_TARGETS: (pozițiile noi, mesaj sau None).

    allocations: dict țintă → sumă în RON. Numerarul scade proporțional pe toate rândurile lui. Suma peste numerarul
    disponibil e refuzată (fără vânzări simulate). O țintă deținută deja crește; altfel apare o poziție nouă.

    Numerarul folosit, pentru fiecare țintă: întâi în valuta țintei la brokerul ei, apoi în aceeași valută la alți
    brokeri, apoi în alte valute străine, iar leii la urmă (o cumpărare reală în EUR se face din EUR; schimbul
    valutar ar cere comision). Ce s-a folosit e în `attrs["cash_used"]` (broker, valută, RON).
    """
    alloc = {k: float(v) for k, v in (allocations or {}).items() if v and v > 0 and k in SIM_TARGETS}
    h = holdings.copy()
    if not alloc:
        return h, None
    amount = sum(alloc.values())
    cash_mask = h["Class"] == dv.CLASS_CASH
    cash = float(h.loc[cash_mask, "ValueRON"].sum())
    if amount > cash + 1e-6:
        return holdings.copy(), f"Suma ({dv._fmt(amount, 0)} RON) depășește numerarul ({dv._fmt(cash, 0)} RON)."
    used = {}
    for sym, ron in alloc.items():
        spec = SIM_TARGETS[sym]
        cash_rows = h.index[h["Class"] == dv.CLASS_CASH]
        order = sorted(cash_rows, key=lambda i: (
            0 if (h.at[i, "Currency"] == spec["currency"] and h.at[i, "Broker"] == spec["broker"]) else
            1 if h.at[i, "Currency"] == spec["currency"] else 3 if h.at[i, "Currency"] == "RON" else 2,
            -h.at[i, "ValueRON"]))
        need = ron
        for i in order:
            if need <= 1e-9:
                break
            take = min(need, float(h.at[i, "ValueRON"]))
            if take <= 0:
                continue
            share = take / h.at[i, "ValueRON"]
            h.at[i, "Value"] = h.at[i, "Value"] * (1 - share)
            h.at[i, "ValueRON"] = h.at[i, "ValueRON"] - take
            key = (h.at[i, "Broker"], h.at[i, "Currency"])
            used[key] = used.get(key, 0.0) + take
            need -= take
        mask = (h["Symbol"] == sym) if sym != "TITLURI_RO" else pd.Series(False, index=h.index)
        if mask.any():
            i = h.index[mask][0]
            h.loc[i, "ValueRON"] += ron
            continue
        h = pd.concat([h, pd.DataFrame([{
            "Symbol": sym if sym != "TITLURI_RO" else "Titluri RO (simulat)", "Class": spec["class"],
            "Currency": spec["currency"], "Value": np.nan, "ValueRON": ron,
            "Issuer": dv.issuer_of(sym, spec["class"]), "Broker": spec["broker"],
            "Country": "Romania" if spec["class"] == dv.CLASS_BOND else None, "Sector": None,
            "PriceSource": "simulat"}])], ignore_index=True)
    h.attrs["cash_used"] = [(b, c, v) for (b, c), v in used.items()]
    return h, None


def summary_metrics(holdings, lookthrough, returns=None, cov_fn=None):
    """Indicatorii de comparat înainte/după (dict). `returns` (randamente zilnice în RON) dă și riscul."""
    total = float(holdings["ValueRON"].sum())
    cls = holdings.groupby("Class")["ValueRON"].sum() / total
    conc = dv.concentration(holdings)
    ro = romania_exposure(holdings)
    sectors = dv.exposure(holdings, "Sector", lookthrough, classes=dv.EQUITY_CLASSES)
    known = sectors[~sectors["Categorie"].isin([dv.NA, dv.SECTOR_ETF_UNSPLIT])] if not sectors.empty else sectors
    top_sector = (known.iloc[0]["Categorie"], float(known.iloc[0]["ValoareRON"] / sectors["ValoareRON"].sum())) \
        if not known.empty else (None, None)
    econ = dv.exposure(holdings, "Valuta", lookthrough).set_index("Categorie")["ValoareRON"] / total
    out = {"total": total, "cash_pct": float(cls.get(dv.CLASS_CASH, 0.0)),
           "stocks_pct": float(cls.get(dv.CLASS_STOCK, 0.0) + cls.get(dv.CLASS_ETF, 0.0)),
           "bonds_pct": float(cls.get(dv.CLASS_BOND, 0.0)), "gold_pct": float(cls.get(dv.CLASS_GOLD, 0.0)),
           "ro_pct": ro["pct"], "hhi": conc["hhi"], "n_eff": conc["n_eff"], "top_sector": top_sector[0],
           "top_sector_pct": top_sector[1], "usd_pct": float(econ.get("USD", 0.0)),
           "sigma": None, "sigma_total": None, "dr": None, "enb": None}
    if returns is not None and not returns.empty:
        risky = holdings[holdings["Class"].isin(dv.RISKY_CLASSES)]
        w = {s: v for s, v in risky.groupby("Symbol")["ValueRON"].sum().items() if s in returns.columns}
        cols = [c for c in returns.columns if c in w]
        r = dv.risk_decomposition(returns[cols].dropna(), w, cov_fn=cov_fn) if len(cols) >= 2 else {"ok": False}
        if r.get("ok"):
            risky_ron = sum(w.values())
            out.update(sigma=r["sigma"], sigma_total=r["sigma"] * risky_ron / total, dr=r["dr"], enb=r["enb"])
    return out


# =====================================================================================================================
# 5. Diversificarea veniturilor (dividende și cupoane, din registrul `Tranzactii`)
# =====================================================================================================================
INCOME_TYPES = ("DIV", "COUPON")


def income_by_source(ledger, fx, asof, months=12, held=None):
    """Venitul pe sursă în ultimele `months` luni, în lei la cursul de azi (proxy): (DataFrame, dict sumar).

    Încasat = DIV + COUPON (sumele din registru, după comisioane; la BVB, Tradeville raportează dividendul deja net de
    impozitul reținut la sursă, deci acolo Impozit = 0); impozitul = rândurile TAX ale aceluiași simbol; net = încasat +
    impozit (TAX e negativ). `held` = simbolurile deținute azi (venitul care se poate repeta). Moneda fără curs →
    rândul e sărit și raportat.
    """
    cols = ["Sursă", "Încasat RON", "Impozit RON", "Net RON", "Pondere %", "Deținut azi"]
    empty = (pd.DataFrame(columns=cols), {"net": 0.0, "hhi": None, "n_eff": None, "top": None, "missing_fx": [],
                                          "net_held": 0.0, "bonds_pct": None})
    if ledger is None or ledger.empty:
        return empty
    start = pd.Timestamp(asof) - pd.DateOffset(months=months)
    led = ledger[(pd.to_datetime(ledger["Date"], errors="coerce") >= start) & ledger["Symbol"].ne("")
                 & ledger["Type"].isin(INCOME_TYPES + ("TAX",))]
    fx = {"RON": 1.0, **{k: v for k, v in (fx or {}).items() if v}}
    acc, missing = {}, set()
    for rec in led.itertuples(index=False):
        rate = fx.get(str(rec.Currency).upper())
        if rate is None or rec.Amount is None or not np.isfinite(rec.Amount):
            missing.add(str(rec.Currency))
            continue
        a = acc.setdefault(rec.Symbol, [0.0, 0.0])
        a[0 if rec.Type in INCOME_TYPES else 1] += float(rec.Amount) * rate
    acc = {s: v for s, v in acc.items() if v[0] > 0}           # TAX fără venit în fereastră nu e o sursă
    if not acc:
        return empty[0], {**empty[1], "missing_fx": sorted(missing)}
    held = set(held or [])
    df = pd.DataFrame([{"Sursă": s, "Încasat RON": v[0], "Impozit RON": v[1], "Net RON": v[0] + v[1],
                        "Deținut azi": "da" if s in held else "nu"} for s, v in acc.items()])
    net = float(df["Net RON"].sum())
    df["Pondere %"] = df["Net RON"] / net * 100 if net > 0 else np.nan
    df = df.sort_values("Net RON", ascending=False).reset_index(drop=True)
    w = df["Net RON"].clip(lower=0) / df["Net RON"].clip(lower=0).sum()
    hhi = float((w ** 2).sum()) if w.sum() > 0 else None
    coupons = set(led.loc[led["Type"] == "COUPON", "Symbol"])
    return df[cols], {"net": net, "hhi": hhi, "n_eff": 1 / hhi if hhi else None, "top": df.iloc[0]["Sursă"],
                      "top_pct": float(df.iloc[0]["Pondere %"]), "missing_fx": sorted(missing),
                      "top_is_coupon": df.iloc[0]["Sursă"] in coupons,
                      "net_held": float(df.loc[df["Deținut azi"] == "da", "Net RON"].sum()),
                      "bonds_pct": float(df.loc[df["Sursă"].isin(coupons), "Net RON"].sum() / net) if net > 0 else None}


# =====================================================================================================================
# 6. Istoricul lunar (foaia `Diversificare_istoric`)
# =====================================================================================================================
HISTORY_SHEET = "Diversificare_istoric"
HISTORY_COLUMNS = ["Date", "Total_RON", "Romania_pct", "Numerar_pct", "Actiuni_pct", "Titluri_pct", "Aur_pct",
                   "USD_pct", "HHI", "N_eff", "Vol_pct", "DR", "ENB"]


def snapshot_row(day, m):
    """Rândul de scris (numere brute, procente ca procente)."""
    pct = lambda v: None if v is None else round(v * 100, 2)
    num = lambda v, d=4: None if v is None else round(float(v), d)
    vals = [day.isoformat(), num(m["total"], 0), pct(m["ro_pct"]), pct(m["cash_pct"]), pct(m["stocks_pct"]),
            pct(m["bonds_pct"]), pct(m["gold_pct"]), pct(m["usd_pct"]), num(m["hhi"]), num(m["n_eff"], 2),
            pct(m["sigma"]), num(m["dr"], 3), num(m["enb"], 2)]
    return ["" if v is None else v for v in vals]


def parse_history(values, to_number):
    """Foaia `Diversificare_istoric` → DataFrame (Date ca Timestamp, restul numere sau NaN), sortat."""
    if not values or len(values) < 2:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    head = [str(h).strip() for h in values[0]]
    rows = []
    for r in values[1:]:
        rec = {c: (r[head.index(c)] if c in head and head.index(c) < len(r) else None) for c in HISTORY_COLUMNS}
        d = pd.to_datetime(rec["Date"], errors="coerce")
        if pd.isna(d):
            continue
        out = {"Date": d}
        for c in HISTORY_COLUMNS[1:]:
            v = to_number(rec[c])
            out[c] = np.nan if v is None else v
        rows.append(out)
    if not rows:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)


def month_logged(history, day):
    """True dacă există deja un rând în luna lui `day`."""
    if history is None or history.empty:
        return False
    d = pd.Timestamp(day)
    return bool(((history["Date"].dt.year == d.year) & (history["Date"].dt.month == d.month)).any())


# =====================================================================================================================
# Propuneri suplimentare (R10, R11)
# =====================================================================================================================
BROKER_NEAR = 0.80           # R11: un broker peste 80% din plafonul de compensare (avertizare din timp)


def deep_proposals(holdings, eur_ron=None):
    """R10 (expunerea totală la România) și R11 (broker aproape de plafonul de compensare), în formatul R1–R9."""
    out = []
    ro = romania_exposure(holdings)
    if ro["pct"] is not None and ro["pct"] > RO_EXPOSURE_LIMIT:
        parts = ", ".join(f"{k.lower()} {dv._fmt(v / ro['total'] * 100, 0)}%" for k, v in ro["parts"].items() if v)
        excess = ro["total"] - RO_EXPOSURE_LIMIT * float(holdings["ValueRON"].sum())
        ron_cash = ro["parts"]["Numerar în lei"]
        how = (f"leii disponibili ({dv._fmt(ron_cash, 0)} RON) acoperă doar o parte; restul ar veni din sumele "
               "eliberate la scadența titlurilor sau din vânzări de acțiuni românești" if excess > ron_cash
               else "de exemplu din leii disponibili")
        out.append({"id": "R10", "dim": "Regiuni", "nivel": "Atenție",
                    "titlu": f"România: {dv._fmt(ro['pct'] * 100)}% din toată averea din portofoliu",
                    "observatie": f"Acțiunile, titlurile de stat și leii depind de același risc de țară ({parts}). "
                                  "O criză locală (rating, curs, dobânzi) le lovește pe toate odată.",
                    "efect": f"Sub {dv._fmt(RO_EXPOSURE_LIMIT * 100, 0)}% s-ar ajunge mutând ~{dv._fmt(excess, 0)} "
                             f"RON spre active din afara României ({how}). Numerarul în EUR/USD nu ajută: nu e "
                             "risc România."})
    if eur_ron:
        limit = dv.BROKER_LIMIT_EUR * eur_ron
        for rec in dv.broker_exposure(holdings).itertuples(index=False):
            if rec.Broker != "Necunoscut" and BROKER_NEAR * limit < rec.ValoareRON <= limit:
                out.append({"id": "R11", "dim": "Brokeri", "nivel": "Info",
                            "titlu": f"{rec.Broker}: {dv._fmt(rec.ValoareRON / limit * 100, 0)}% din plafonul de "
                                     "compensare",
                            "observatie": f"{dv._fmt(rec.ValoareRON, 0)} RON din {dv._fmt(limit, 0)} RON "
                                          f"({dv._fmt(dv.BROKER_LIMIT_EUR, 0)} EUR). Următoarele depuneri îl pot "
                                          "trece peste.",
                            "efect": f"Mai sunt ~{dv._fmt(limit - rec.ValoareRON, 0)} RON până la plafon."})
    return out
