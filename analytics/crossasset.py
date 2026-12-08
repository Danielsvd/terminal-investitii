"""Legături între piețe (Piață globală, blocul „🔗 Legături între piețe”). Funcții pure, fără rețea.

Propunerea aprobată de Daniel pe 08.12.2026 (claude/propunere_grafice_macro_2026-12-08.md, D1–D7).
Grafice descriptive: nicio funcție de aici nu dă semnal, scor sau verdict.

Statistica e aceeași ca la lichiditate (analytics/liquidity.py): corelația Pearson pe ferestre de 13 săptămâni care
nu se suprapun, numărate înapoi de la ultima dată comună a celor două serii. Schimbările se măsoară în puncte
procentuale (`"pp"`) pentru rate și ca randament logaritmic în % (`"log"`) pentru prețuri și indici. Cardurile arată
randamentul simplu în % (`"pct"`), comparabil cu ce afișează brokerul. Nu se calculează
corelații pe niveluri: două serii cu trend dau corelații mari fără legătură reală.
"""
import numpy as np
import pandas as pd

from analytics.rates import to_daily

CORR_WEEKS = 13            # lungimea unei ferestre
CORR_MIN_OBS = 20          # sub 20 de ferestre: „eșantion mic”, fără interpretare
ASOF_DAYS = 7              # la capătul unei ferestre: ultima observație din ziua aceea sau din cele 7 zile dinainte
KINDS = ("pp", "log", "pct")
LOG_TICK_STEPS = (1, 2, 5)  # etichetele scării logaritmice: 1, 2, 5 × 10^k

# §1: dobânda reală față de aur și Nasdaq. Împărțirea la 2022: după 2022 aurul a urcat odată cu dobânda reală.
REAL_RATE_START = pd.Timestamp("2007-01-01")
REAL_RATE_PERIODS = (("2007–2021", "2007-01-01", "2021-12-31"), ("2022–azi", "2022-01-01", None),
                     ("Tot eșantionul", "2007-01-01", None))

# §2: dolarul larg față de piețele emergente și leu. Împărțirea la 2020: înainte / după pandemie (regim de dobânzi
# zero, apoi înăsprirea Fed); aceeași logică de perioade ca la lichiditate.
DOLLAR_START = pd.Timestamp("2006-01-01")
DOLLAR_PERIODS = (("2006–2019", "2006-01-01", "2019-12-31"), ("2020–azi", "2020-01-01", None),
                  ("Tot eșantionul", "2006-01-01", None))

# §3: NFCI pe istoric (Chicago Fed, săptămânal, din 1971). Fără pereche, deci fără corelații: doar poziția pe istoric.
NFCI_START = pd.Timestamp("1971-01-01")
NFCI_WINDOW_WEEKS = 52
# NFCI față de S&P 500: perioade pe decenii (regimuri de dobânzi diferite), plus după 2020.
NFCI_SP_PERIODS = (("1971–1999", "1971-01-01", "1999-12-31"), ("2000–2019", "2000-01-01", "2019-12-31"),
                   ("2020–azi", "2020-01-01", None), ("Tot eșantionul", "1971-01-01", None))

# §4: raportul cupru/aur față de randamentul pe 10 ani. Împărțirea la 2022, ca la §1: aurul urcat de cumpărările
# băncilor centrale a tras raportul în jos fără ca randamentele să scadă.
COPPER_GOLD_START = pd.Timestamp("2000-09-01")
COPPER_GOLD_SCALE = 1000.0     # raportul USD/livră ÷ USD/uncie e un număr mic; ×1.000 doar pentru citire
COPPER_GOLD_PERIODS = (("2000–2021", "2000-01-01", "2021-12-31"), ("2022–azi", "2022-01-01", None),
                       ("Tot eșantionul", "2000-01-01", None))

# §5: spread-ul de credit față de S&P 500. FRED dă ICE BofA HY (BAMLH0A0HYM2) doar pe ultimii 3 ani, deci istoricul
# folosește proxy-ul Moody's Baa − titlul SUA 10 ani (BAA10Y, din 1986). Decizia lui Daniel, 08.12.2026 (varianta A).
CREDIT_START = pd.Timestamp("1986-01-01")
CREDIT_PERIODS = (("1986–2007", "1986-01-01", "2007-12-31"), ("2008–2019", "2008-01-01", "2019-12-31"),
                  ("2020–azi", "2020-01-01", None), ("Tot eșantionul", "1986-01-01", None))

# §6: petrolul Brent (spot, FRED DCOILBRENTEU, din 1987) față de inflația așteptată, S&P 500 și OMV Petrom (SNP.RO).
# Spot în loc de futures: fără salturi la schimbarea contractelor și fără prețul negativ al WTI din aprilie 2020.
OIL_START = pd.Timestamp("1988-01-01")
OIL_PERIODS = (("1988–2007", "1988-01-01", "2007-12-31"), ("2008–2019", "2008-01-01", "2019-12-31"),
               ("2020–azi", "2020-01-01", None), ("Tot eșantionul", "1988-01-01", None))


def weekly(series):
    """Ultima valoare din fiecare săptămână încheiată vineri (W-FRI). Săptămânile fără observații lipsesc:
    nu se umple nimic înainte (ffill) sau înapoi (bfill)."""
    s = to_daily(series)
    if s.empty:
        return s
    return s.resample("W-FRI").last().dropna()


def _asof(s, dates):
    """Valoarea lui `s` la fiecare dată din `dates` (ultima observație din ziua aceea sau din 7 zile dinainte); altfel NaN."""
    if s.empty:
        return np.full(len(dates), np.nan)
    left = pd.DataFrame({"d": pd.DatetimeIndex(dates)})
    right = pd.DataFrame({"d": s.index, "v": s.to_numpy()})
    m = pd.merge_asof(left, right, on="d", direction="backward", tolerance=pd.Timedelta(days=ASOF_DAYS))
    return m["v"].to_numpy(dtype="float64")


def change(kind, end_value, start_value):
    """Schimbarea dintre două valori (scalari sau vectori numpy): `"pp"` = diferența; `"log"` = 100 × ln(final ÷ inițial);
    `"pct"` = 100 × (final ÷ inițial − 1). La `"log"` și `"pct"`, o valoare ≤ 0 dă NaN (un preț ≤ 0 e o eroare de date,
    nu un randament)."""
    if kind not in KINDS:
        raise ValueError(f"tip de schimbare necunoscut: {kind}")
    a1 = np.asarray(end_value, dtype="float64")
    a0 = np.asarray(start_value, dtype="float64")
    if kind == "pp":
        return a1 - a0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 * np.log(a1 / a0) if kind == "log" else 100.0 * (a1 / a0 - 1.0)
    return np.where((a1 > 0) & (a0 > 0), out, np.nan)


def window_changes(x, y, kind_x, kind_y, weeks=CORR_WEEKS):
    """Ferestre de `weeks` săptămâni care nu se suprapun, numărate înapoi de la ultima dată comună a lui x și y.
    DataFrame cu start, end, dx, dy. Ferestrele fără date la ambele capete (pentru oricare serie) se scot."""
    empty = pd.DataFrame(columns=["start", "end", "dx", "dy"])
    if kind_x not in KINDS or kind_y not in KINDS:
        raise ValueError(f"tip de schimbare necunoscut: {kind_x}, {kind_y}")
    x, y = to_daily(x), to_daily(y)
    if x.empty or y.empty:
        return empty
    last = min(x.index[-1], y.index[-1])
    first = max(x.index[0], y.index[0])
    ends = []
    d = last
    while d - pd.DateOffset(weeks=weeks) >= first:
        ends.append(d)
        d = d - pd.DateOffset(weeks=weeks)
    if not ends:
        return empty
    ends = pd.DatetimeIndex(sorted(ends))
    starts = pd.DatetimeIndex([e - pd.DateOffset(weeks=weeks) for e in ends])
    out = pd.DataFrame({
        "start": starts, "end": ends,
        "dx": change(kind_x, _asof(x, ends), _asof(x, starts)),
        "dy": change(kind_y, _asof(y, ends), _asof(y, starts)),
    })
    return out.dropna().reset_index(drop=True)


def _varies(values):
    """True dacă valorile nu sunt toate egale (cu toleranță pentru erorile de rotunjire ale scăderilor)."""
    v = np.asarray(values, dtype="float64")
    return bool(np.ptp(v) > 1e-9 * max(1.0, float(np.abs(v).max())))


def correlations(x, y, kind_x, kind_y, periods, weeks=CORR_WEEKS):
    """Corelația Pearson dintre schimbările lui x și y pe ferestre fără suprapunere, pe fiecare perioadă din `periods`
    ((eticheta, început, sfârșit sau None), ...). O fereastră aparține perioadei în care se termină.
    Listă de dict: Perioada, corr (None sub 3 ferestre sau la variație zero), n."""
    w = window_changes(x, y, kind_x, kind_y, weeks)
    rows = []
    for label, start, end in periods:
        sel = w[w["end"] >= pd.Timestamp(start)] if len(w) else w
        if end is not None and len(sel):
            sel = sel[sel["end"] <= pd.Timestamp(end)]
        n = len(sel)
        corr = None
        if n >= 3 and _varies(sel["dx"]) and _varies(sel["dy"]):
            corr = float(np.corrcoef(sel["dx"].to_numpy(float), sel["dy"].to_numpy(float))[0, 1])
        rows.append({"Perioada": label, "corr": corr, "n": n})
    return rows


def change_offset(series, kind, offset):
    """Schimbarea (în `kind`) dintre ultima valoare și observația din ziua `ultima dată − offset` (un pd.DateOffset)
    sau din cele 7 zile dinainte. None dacă lipsește un capăt."""
    s = to_daily(series)
    if s.empty:
        return None
    base = _asof(s, [s.index[-1] - offset])[0]
    v = float(change(kind, s.iloc[-1], base))
    return None if np.isnan(v) else v


def change_weeks(series, kind, weeks=CORR_WEEKS):
    """Schimbarea pe ultimele `weeks` săptămâni (în `kind`); vezi change_offset."""
    return change_offset(series, kind, pd.DateOffset(weeks=weeks))


def cross_rate(eur_ron, eur_usd):
    """USD/RON = (RON pentru 1 EUR) ÷ (USD pentru 1 EUR), din cursurile de referință BCE, doar în zilele în care
    există ambele cotații (fără umplere). Valorile ≤ 0 sunt erori de date și se scot."""
    r, u = to_daily(eur_ron), to_daily(eur_usd)
    if r.empty or u.empty:
        return pd.Series(dtype="float64")
    df = pd.concat([r.rename("ron"), u.rename("usd")], axis=1, join="inner")
    df = df[(df["ron"] > 0) & (df["usd"] > 0)]
    return (df["ron"] / df["usd"]).astype("float64")


def log_ticks(vmin, vmax, steps=LOG_TICK_STEPS):
    """Etichetele unei axe pe scară logaritmică între vmin și vmax: valorile 1, 2, 5 × 10^k din interval.
    Sub 3 etichete se adaugă și 3 × 10^k, ca axa să aibă repere. Listă goală dacă intervalul nu e valid (≤ 0, NaN)."""
    try:
        lo, hi = float(vmin), float(vmax)
    except (TypeError, ValueError):
        return []
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 or hi < lo:
        return []

    def _pick(st):
        out = []
        for k in range(int(np.floor(np.log10(lo))), int(np.floor(np.log10(hi))) + 1):
            out += [m * 10.0 ** k for m in st if lo <= m * 10.0 ** k <= hi]
        return out

    ticks = _pick(steps)
    if len(ticks) < 3:
        ticks = _pick(sorted(set(steps) | {3}))
    return ticks


def history_position(series, window_weeks=NFCI_WINDOW_WEEKS):
    """Poziția ultimei valori pe tot istoricul seriei: dict cu
    last, date, n (observații), percentile (% din observații ≤ ultima, inclusiv ea), max, max_date,
    above0 (observații > 0 în ultimele `window_weeks` săptămâni, ultima inclusă) și n_window (observațiile din fereastră).
    Seria goală → toate valorile None și n = 0."""
    s = to_daily(series)
    out = {"last": None, "date": None, "n": len(s), "percentile": None, "max": None, "max_date": None,
           "above0": None, "n_window": 0}
    if s.empty:
        return out
    last = float(s.iloc[-1])
    win = s[s.index > s.index[-1] - pd.DateOffset(weeks=window_weeks)]
    out.update(last=last, date=s.index[-1], percentile=100.0 * float((s <= last).sum()) / len(s),
               max=float(s.max()), max_date=s.idxmax(), above0=int((win > 0).sum()), n_window=len(win))
    return out


def ratio(numerator, denominator, scale=1.0):
    """numerator ÷ denominator × scale, doar în zilele în care există ambele valori (fără umplere).
    Valorile ≤ 0 sunt erori de date și se scot."""
    a, b = to_daily(numerator), to_daily(denominator)
    if a.empty or b.empty:
        return pd.Series(dtype="float64")
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    df = df[(df["a"] > 0) & (df["b"] > 0)]
    return (df["a"] / df["b"] * float(scale)).astype("float64")
