"""Cât de des s-ar fi aprins alerta de stagflație pe istoricul SUA, după regula folosită (P5).
Pur (fără `st.*`, fără rețea). Folosit doar de `tools/stagflatie.py`; aplicația NU importă acest modul.

Regulile folosite până la 29.12.2026, diferite între ele:
- „sinteza” (ai_engine): CPI peste +0,2% pe lună și șomaj în creștere față de luna precedentă;
- „barometru” (analytics/macro.interpret_fred): șomaj peste 4,2% și Core PCE peste +0,25% pe lună.
Candidatele cer inflație de bază mare pe 12 luni și șomaj în urcare pe media de 3 luni, deci nu depind de o singură lună.
Aleasă: Core PCE ≥ 3,5% și ≥ 0,3 pp, în analytics/macro.stagflation_alert (acolo cu regula Sahm în timp real).
Se numără aprinderile; nu se măsoară ce au făcut piețele după.
"""
import numpy as np
import pandas as pd

CODES = ("CPIAUCSL", "PCEPILFE", "UNRATE", "USREC")
INFLATION_LEVELS = (3.0, 3.5, 4.0)       # Core PCE pe 12 luni, %
UNEMPLOYMENT_RISES = (0.2, 0.3, 0.5)     # pp peste minimul din ultimele 12 luni (0,5 = pragul regulii Sahm)
PERIODS = (("1960–1969", "1960-01", "1969-12"), ("1970–1982", "1970-01", "1982-12"),
           ("1983–2019", "1983-01", "2019-12"), ("2020–azi", "2020-01", None))
_EPS = 1e-9                              # 4,3 − 4,2 = 0,0999… rămâne 0,1


def monthly(series):
    """Seria pe calendar lunar complet: o lună nepublicată rămâne NaN (oct. 2025), nu se sare peste ea."""
    s = pd.Series(series, dtype="float64").dropna()
    s.index = pd.DatetimeIndex(s.index).to_period("M")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s if s.empty else s.reindex(pd.period_range(s.index[0], s.index[-1], freq="M"))


def measures(data):
    """Mărimile din spatele regulilor, pe luni. `data`: dict cod FRED → serie. Lipsă = NaN."""
    s = {c: monthly(data[c]) for c in CODES}
    u3 = s["UNRATE"].rolling(3, min_periods=2).mean()
    df = pd.DataFrame({
        "cpi_luna": s["CPIAUCSL"].pct_change(fill_method=None) * 100,
        "core_pce_luna": s["PCEPILFE"].pct_change(fill_method=None) * 100,
        "core_pce_12l": s["PCEPILFE"].pct_change(12, fill_method=None) * 100,
        "somaj": s["UNRATE"], "somaj_luna": s["UNRATE"].diff(),
        "somaj_urcare": u3 - u3.shift(1).rolling(12, min_periods=10).min(),   # ca regula Sahm, pe datele revizuite
        "recesiune": s["USREC"]})
    return df


def _both(a, b):
    """1 / 0 / NaN: NaN dacă lipsește oricare dintre mărimi."""
    (x, cond_x), (y, cond_y) = a, b
    return (cond_x & cond_y).astype("float64").where(x.notna() & y.notna())


def candidate_name(level, rise):
    return f"core{level:g}_somaj{rise:g}"


def signals(m):
    """DataFrame lunar, câte o coloană pe regulă: 1 = aprinsă, 0 = stinsă, NaN = fără date."""
    out = {"sinteza": _both((m["cpi_luna"], m["cpi_luna"] > 0.2), (m["somaj_luna"], m["somaj_luna"] > _EPS)),
           "barometru": _both((m["somaj"], m["somaj"] > 4.2 + _EPS), (m["core_pce_luna"], m["core_pce_luna"] > 0.25))}
    for lv in INFLATION_LEVELS:
        for r in UNEMPLOYMENT_RISES:
            out[candidate_name(lv, r)] = _both((m["core_pce_12l"], m["core_pce_12l"] >= lv - _EPS),
                                               (m["somaj_urcare"], m["somaj_urcare"] >= r - _EPS))
    return pd.DataFrame(out)


def episodes(sig):
    """[(prima lună, ultima lună, durata)] ale aprinderilor consecutive. O lună fără date întrerupe episodul."""
    out, start, prev = [], None, None
    for month, v in sig.items():
        if v == 1:
            start = month if start is None else start
            prev = month
        elif start is not None:
            out.append((start, prev, (prev - start).n + 1))
            start = None
    if start is not None:
        out.append((start, prev, (prev - start).n + 1))
    return out


def summary(sig, recession):
    """Cifrele unei reguli pe intervalul dat: luni cu date, aprinse, %, episoade, episoade de o lună, luni în recesiune."""
    known = sig.dropna()
    eps = episodes(sig)
    on = known[known == 1].index
    return {"luni": len(known), "aprinse": len(on), "pct": 100.0 * len(on) / len(known) if len(known) else np.nan,
            "episoade": len(eps), "de_o_luna": sum(n == 1 for *_, n in eps), "maxim": max((n for *_, n in eps), default=0),
            "in_recesiune": int((recession.reindex(on) == 1).sum())}


def in_period(obj, start, end):
    return obj.loc[pd.Period(start, "M"):(pd.Period(end, "M") if end else None)]
