"""Lichiditatea netă a Fed: bilanțul Fed − contul general al Trezoreriei (TGA) − reverse repo overnight (RRP).

Identitate contabilă folosită de analiști ca proxy pentru banii disponibili în piețe; nu o relație cauzală dovedită.
Unitățile FRED (verificate pe 08.12.2026 pe paginile seriilor): WALCL și WTREGEN în milioane USD, săptămânal
(miercuri); RRPONTSYD în miliarde USD, zilnic. Totul se aduce la trilioane USD. Funcții pure, fără rețea.
"""
import numpy as np
import pandas as pd

from analytics.rates import to_daily

TO_TRILLIONS = {"WALCL": 1e-6, "WTREGEN": 1e-6, "RRPONTSYD": 1e-3}
ASOF_DAYS = 7              # TGA / RRP: ultima observație din ziua bilanțului sau din cele 7 zile dinainte
CORR_WEEKS = 13            # schimbări pe 13 săptămâni, ferestre care nu se suprapun
CORR_MIN_OBS = 20          # sub 20 de ferestre: corelația se afișează fără interpretare
PERIODS = (("2015–2019", "2015-01-01", "2019-12-31"), ("2020–azi", "2020-01-01", None), ("Tot eșantionul", "2015-01-01", None))


def _asof(s, dates):
    """Valoarea lui `s` la fiecare dată din `dates` (ultima observație din ziua aceea sau din 7 zile dinainte); altfel NaN."""
    if s.empty:
        return pd.Series(np.nan, index=dates)
    left = pd.DataFrame({"d": dates})
    right = pd.DataFrame({"d": s.index, "v": s.to_numpy()})
    m = pd.merge_asof(left, right, on="d", direction="backward", tolerance=pd.Timedelta(days=ASOF_DAYS))
    return pd.Series(m["v"].to_numpy(), index=dates)


def net_liquidity(walcl, tga, rrp):
    """Seria săptămânală (datele bilanțului Fed) a lichidității nete, în trilioane USD.
    O săptămână fără TGA sau fără RRP în ultimele 7 zile lipsește (nu se presupune 0)."""
    w = to_daily(walcl) * TO_TRILLIONS["WALCL"]
    if w.empty:
        return pd.Series(dtype="float64")
    t = _asof(to_daily(tga) * TO_TRILLIONS["WTREGEN"], w.index)
    r = _asof(to_daily(rrp) * TO_TRILLIONS["RRPONTSYD"], w.index)
    return (w - t - r).dropna().astype("float64")


def change_weeks(s, weeks):
    """Ultima valoare minus valoarea de acum `weeks` săptămâni (observația din ziua aceea sau din 7 zile dinainte)."""
    if s is None or len(s) == 0:
        return None
    base = _asof(s, pd.DatetimeIndex([s.index[-1] - pd.DateOffset(weeks=weeks)])).iloc[0]
    return None if pd.isna(base) else float(s.iloc[-1] - base)


def window_changes(liq, spx):
    """Ferestre de 13 săptămâni care nu se suprapun, numărate înapoi de la ultima dată a lichidității:
    DataFrame cu end, d_liq (trilioane) și r_spx (randamentul S&P 500, %). S&P 500 la fiecare capăt: ultima
    închidere din ziua aceea sau din 7 zile dinainte. Ferestrele fără date la ambele capete se scot."""
    liq, spx = to_daily(liq), to_daily(spx)
    if liq.empty or spx.empty:
        return pd.DataFrame(columns=["end", "d_liq", "r_spx"])
    ends = []
    d = liq.index[-1]
    while d >= liq.index[0] + pd.DateOffset(weeks=CORR_WEEKS):
        ends.append(d)
        d = d - pd.DateOffset(weeks=CORR_WEEKS)
    ends = pd.DatetimeIndex(sorted(ends))
    starts = pd.DatetimeIndex([e - pd.DateOffset(weeks=CORR_WEEKS) for e in ends])
    l1, l0 = _asof(liq, ends).to_numpy(), _asof(liq, starts).to_numpy()
    s1, s0 = _asof(spx, ends).to_numpy(), _asof(spx, starts).to_numpy()
    out = pd.DataFrame({"end": ends, "d_liq": l1 - l0, "r_spx": (s1 / s0 - 1.0) * 100.0})
    return out.dropna().reset_index(drop=True)


def correlations(liq, spx):
    """Corelația Pearson dintre schimbările pe 13 săptămâni (ferestre fără suprapunere) ale lichidității și
    randamentele S&P 500, pe perioadele din PERIODS: listă de dict (perioada, corr sau None, n)."""
    w = window_changes(liq, spx)
    rows = []
    for label, start, end in PERIODS:
        sel = w[w["end"] >= pd.Timestamp(start)]
        if end is not None:
            sel = sel[sel["end"] <= pd.Timestamp(end)]
        n = len(sel)
        corr = float(sel["d_liq"].corr(sel["r_spx"])) if n >= 3 else None
        rows.append({"Perioada": label, "corr": None if corr is None or np.isnan(corr) else corr, "n": n})
    return rows
