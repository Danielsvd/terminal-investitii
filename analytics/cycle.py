"""Ciclul economic SUA: datele graficului „Ciclul economic” din Piață globală. Funcții pure, fără rețea.

Patru serii FRED, toate descriptive (aplicația nu dă un verdict de fază, pentru că nu l-a testat):
- CFNAIMA3: indicele Chicago Fed al activității naționale, media pe 3 luni (0 = creștere în ritmul trendului).
- SAHMREALTIME: regula Sahm în timp real, în puncte procentuale.
- DGS10 − DGS3MO: panta curbei randamentelor SUA (10 ani minus 3 luni), zilnic.
- USREC: lunile pe care NBER le-a datat ca recesiune (1) sau expansiune (0).
"""
import pandas as pd

from analytics.ideas import GROWTH_BORDER
from analytics.macro import SAHM_TRIGGER, SAHM_WATCH
from analytics.rates import to_daily, to_monthly

CFNAI_BORDER = GROWTH_BORDER   # ±0,10: aceeași bandă „la graniță” ca în cadranul din Idei și strategii (netestat)
CFNAI_RECESSION = -0.70        # pragul Chicago Fed: sub −0,70 după o expansiune = probabilitate mare de recesiune
INVERSION_LOOKBACK_MONTHS = 24  # „după o inversare”: panta a fost negativă în ultimele 24 de luni calendaristice


def monthly_last(series):
    """Ultima observație din fiecare lună, indexată pe prima zi a lunii (DatetimeIndex)."""
    m = to_monthly(series)
    if m.empty:
        return pd.Series(dtype="float64")
    return pd.Series(m.to_numpy(), index=m.index.to_timestamp(how="start"), dtype="float64")


def monthly_mean(series):
    """Media zilelor din fiecare lună, indexată pe prima zi a lunii (DatetimeIndex). Pentru panta zilnică."""
    d = to_daily(series)
    if d.empty:
        return pd.Series(dtype="float64")
    out = d.groupby(d.index.to_period("M")).mean()
    return pd.Series(out.to_numpy(), index=out.index.to_timestamp(how="start"), dtype="float64")


def recession_spans(usrec):
    """Intervalele de recesiune NBER: listă de (început, sfârșit), cu începutul = prima zi a primei luni marcate și
    sfârșitul = prima zi a lunii de după ultima lună marcată (banda acoperă luna întreagă). Golurile din serie
    închid intervalul; o valoare lipsă nu devine nici 0, nici 1."""
    m = monthly_last(usrec)
    spans, start, prev = [], None, None
    for month, v in m.items():
        contiguous = prev is not None and month == prev + pd.DateOffset(months=1)
        if start is not None and (v < 0.5 or not contiguous):
            spans.append((start, prev + pd.DateOffset(months=1)))
            start = None
        if v >= 0.5 and start is None:
            start = month
        prev = month
    if start is not None:
        spans.append((start, prev + pd.DateOffset(months=1)))
    return spans


def cfnai_status(value):
    """Eticheta descriptivă a CFNAI-MA3. None → None."""
    if value is None or pd.isna(value):
        return None
    if value <= CFNAI_RECESSION:
        return "sub −0,70: zona care a însoțit istoric recesiunile"
    if value <= -CFNAI_BORDER:
        return "sub trend"
    if value < CFNAI_BORDER:
        return "la trend (banda ±0,10, la graniță)"
    return "peste trend"


def sahm_status(value):
    """Eticheta descriptivă a regulii Sahm. None → None."""
    if value is None or pd.isna(value):
        return None
    if value >= SAHM_TRIGGER:
        return "declanșată (≥ 0,50 pp)"
    if value >= SAHM_WATCH:
        return "aproape de prag (0,30–0,50 pp, zonă netestată)"
    return "nedeclanșată"


def slope_status(slope_daily):
    """Eticheta pantei 10 ani − 3 luni din ultima zi, cu istoricul ultimelor 24 de luni. Serie goală → None."""
    d = to_daily(slope_daily)
    if d.empty:
        return None
    last_day, last = d.index[-1], float(d.iloc[-1])
    if last < 0:
        return "inversată (sub 0)"
    window = d[d.index >= last_day - pd.DateOffset(months=INVERSION_LOOKBACK_MONTHS)]
    if (window < 0).any():
        return "pozitivă, după o inversare în ultimele 24 de luni"
    return "pozitivă"


def _last(series):
    """(ultima valoare, data ei) sau (None, None)."""
    s = to_daily(series)
    if s.empty:
        return None, None
    return float(s.iloc[-1]), s.index[-1]


def cycle_snapshot(cfnai, sahm, slope_daily, usrec):
    """Valorile curente pentru cardurile graficului. Fiecare cheie are valoarea, data și eticheta; lipsă → None.

    cfnai, sahm, usrec: serii lunare FRED; slope_daily: DGS10 − DGS3MO pe zile."""
    g, g_date = _last(cfnai)
    s, s_date = _last(sahm)
    sl, sl_date = _last(slope_daily)
    spans = recession_spans(usrec)
    rec = monthly_last(usrec)
    return {
        "cfnai": g, "cfnai_date": g_date, "cfnai_status": cfnai_status(g),
        "sahm": s, "sahm_date": s_date, "sahm_status": sahm_status(s),
        "slope": sl, "slope_date": sl_date, "slope_status": slope_status(slope_daily),
        "usrec_date": rec.index[-1] if len(rec) else None,
        "usrec_now": bool(rec.iloc[-1] >= 0.5) if len(rec) else None,
        "last_recession": spans[-1] if spans else None,
    }
