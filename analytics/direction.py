"""Tabloul „Direcția economiei și a piețelor (SUA)” din Piață globală. Funcții pure, fără rețea.

Pentru fiecare indicator: valoarea curentă, schimbarea pe 3 și pe 6 luni calendaristice, o săgeată și, doar unde
sensul e unic pentru economie, efectul (favorabil / nefavorabil). Propunerea: claude/propunere_directia_lichiditate_2026-12-08.md.
Pragul „≈” (0,25 × σ robust al schimbărilor pe 3 luni din ultimii 10 ani) e netestat.
σ robust = 1,4826 × MAD (abaterea absolută mediană): nu se umflă din cauza câtorva luni extreme (2020).
"""
import pandas as pd

from analytics.liquidity import net_liquidity
from analytics.rates import daily_diff, to_daily, yoy_monthly

FLAT_SIGMA = 0.25          # |Δ3l| < 0,25σ → „≈” (netestat)
MAD_TO_SIGMA = 1.4826      # σ robust = 1,4826 × MAD (egal cu σ pentru o distribuție normală)
SIGMA_YEARS = 10           # istoricul pe care se calculează σ
SIGMA_MIN_OBS = 24         # sub 24 de schimbări lunare pe 3 luni: fără „≈”, doar semnul
WINDOW_TOLERANCE_DAYS = 40  # observația de la capătul ferestrei poate fi cu cel mult 40 de zile mai veche

# key, pilon, eticheta, transformarea, unitatea afișată, zecimale, sensul „bun” (up / down / None = fără culoare), sursa
INDICATORS = (
    ("cfnai", "Creștere", "Activitate CFNAI-MA3 (0 = trend)", "level:CFNAIMA3", "", 2, "up", "FRED CFNAIMA3, lunar"),
    ("indpro", "Creștere", "Producția industrială, an/an", "yoy:INDPRO", "%", 2, "up", "FRED INDPRO, lunar"),
    ("retail", "Consum", "Vânzări de retail, an/an (nominal)", "yoy:RSAFS", "%", 2, "up", "FRED RSAFS, lunar"),
    ("unrate", "Muncă", "Rata șomajului", "level:UNRATE", "%", 1, "down", "FRED UNRATE, lunar"),
    ("claims", "Muncă", "Cereri inițiale de șomaj, media pe 4 săptămâni (mii)", "claims:ICSA", "", 0, "down",
     "FRED ICSA, săptămânal"),
    ("pce", "Inflație", "Core PCE, an/an", "yoy:PCEPILFE", "%", 2, None, "FRED PCEPILFE, lunar"),
    ("breakeven", "Inflație", "Inflația așteptată 5y5y", "level:T5YIFR", "%", 2, None, "FRED T5YIFR, zilnic"),
    ("dgs2", "Dobânzi", "Titluri SUA 2 ani (așteptările pentru Fed)", "level:DGS2", "%", 2, None, "FRED DGS2, zilnic"),
    ("real10", "Dobânzi", "Dobânda reală 10 ani (TIPS)", "level:DFII10", "%", 2, None, "FRED DFII10, zilnic"),
    ("slope", "Curbă", "Panta 10 ani − 3 luni", "slope:DGS10-DGS3MO", " pp", 2, None, "FRED DGS10 − DGS3MO, zilnic"),
    ("hy", "Credit", "Spread high yield", "level:BAMLH0A0HYM2", " pp", 2, "down", "FRED BAMLH0A0HYM2, zilnic"),
    ("nfci", "Condiții financiare", "Chicago Fed NFCI (peste 0 = mai strânse)", "level:NFCI", "", 2, "down",
     "FRED NFCI, săptămânal"),
    ("dollar", "Dolar", "Dolarul larg (indicele Fed)", "level:DTWEXBGS", "", 2, None, "FRED DTWEXBGS, zilnic"),
    ("liquidity", "Lichiditate", "Lichiditatea netă a Fed (bilanț − TGA − RRP)", "liquidity:WALCL-WTREGEN-RRPONTSYD",
     " tril. USD", 2, "up", "FRED WALCL − WTREGEN − RRPONTSYD, săptămânal"),
)

FRED_CODES = tuple(dict.fromkeys(c for ind in INDICATORS for c in ind[3].split(":", 1)[1].split("-")))


def _as_daily(s):
    """Serie cu DatetimeIndex (zile sau prima zi a lunii), sortată, fără lipsuri."""
    if s is None:
        return pd.Series(dtype="float64")
    if isinstance(s.index, pd.PeriodIndex):
        return pd.Series(s.to_numpy(), index=s.index.to_timestamp(how="start"), dtype="float64").dropna()
    return to_daily(s)


def build_series(spec, data):
    """Seria afișată pentru un indicator, din seriile brute FRED (`data`: cod → serie sau None).
    level: nivelul; yoy: rata an/an (%) din nivelul lunar; claims: media pe 28 de zile calendaristice, în mii;
    slope: a − b pe zilele comune; liquidity: analytics/liquidity.net_liquidity. Lipsa oricărei serii brute → serie goală."""
    kind, codes = spec.split(":", 1)
    raw = [data.get(c) for c in codes.split("-")]
    if any(r is None for r in raw):
        return pd.Series(dtype="float64")
    if kind == "level":
        return _as_daily(raw[0])
    if kind == "yoy":
        return _as_daily(yoy_monthly(raw[0]))
    if kind == "claims":
        d = _as_daily(raw[0])
        return (d.rolling("28D").mean() / 1000.0).dropna() if len(d) else d
    if kind == "slope":
        return daily_diff(raw[0], raw[1])
    if kind == "liquidity":
        return net_liquidity(*raw)
    raise ValueError(f"transformare necunoscută: {kind}")


def value_at_or_before(s, when):
    """(valoarea, data) ultimei observații din ziua `when` sau dinainte; None dacă e mai veche de 40 de zile."""
    past = s[s.index <= when]
    if past.empty or (when - past.index[-1]).days > WINDOW_TOLERANCE_DAYS:
        return None
    return float(past.iloc[-1])


def change(s, months):
    """Ultima valoare minus valoarea de acum `months` luni calendaristice (pd.DateOffset); None fără date."""
    if s is None or len(s) == 0:
        return None
    base = value_at_or_before(s, s.index[-1] - pd.DateOffset(months=months))
    return None if base is None else float(s.iloc[-1]) - base


def sigma_3m(s):
    """(σ robust al schimbărilor pe 3 luni, numărul lor) din ultimii 10 ani, pe ultima valoare a fiecărei luni;
    schimbarea cere exact luna de acum 3 luni. σ robust = 1,4826 × mediana |d − mediana(d)|, ca lunile extreme
    (2020: șomaj +10 pp) să nu lărgească banda „≈”. Sub 24 de schimbări → (None, n)."""
    if s is None or len(s) == 0:
        return None, 0
    s = s[s.index >= s.index[-1] - pd.DateOffset(years=SIGMA_YEARS)]
    m = s.groupby(s.index.to_period("M")).last()
    full = m.reindex(pd.period_range(m.index[0], m.index[-1], freq="M"))
    d = (full - full.shift(3)).dropna()
    if len(d) < SIGMA_MIN_OBS:
        return None, len(d)
    mad = float((d - d.median()).abs().median())
    return MAD_TO_SIGMA * mad, len(d)


def arrow(delta, sigma):
    """„↑” / „↓” după semnul lui Δ3l; „≈” când |Δ3l| < 0,25σ (doar cu σ calculat); None fără Δ."""
    if delta is None:
        return None
    if sigma is not None and abs(delta) < FLAT_SIGMA * sigma:
        return "≈"
    return "↑" if delta > 0 else ("↓" if delta < 0 else "≈")


def effect(arr, good):
    """„favorabil” / „nefavorabil” doar pentru rândurile cu sens unic; None pentru „≈”, fără săgeată sau fără sens."""
    if good is None or arr not in ("↑", "↓"):
        return None
    return "favorabil" if (arr == "↑") == (good == "up") else "nefavorabil"


def direction_table(data):
    """DataFrame cu un rând pe indicator: Pilon, Indicator, Valoare, Unitate, Zecimale, Data, Δ 3 luni, Δ 6 luni,
    Direcție, Efect, Colorat (sens unic), σ obs., Sursa. Valorile lipsă rămân None."""
    rows = []
    for key, pillar, label, spec, unit, dec, good, src in INDICATORS:
        s = build_series(spec, data)
        d3, d6 = change(s, 3), change(s, 6)
        sig, n_sig = sigma_3m(s)
        arr = arrow(d3, sig)
        rows.append({"key": key, "Pilon": pillar, "Indicator": label,
                     "Valoare": float(s.iloc[-1]) if len(s) else None, "Unitate": unit, "Zecimale": dec,
                     "Data": s.index[-1] if len(s) else None, "Δ 3 luni": d3, "Δ 6 luni": d6,
                     "Direcție": arr, "Efect": effect(arr, good), "Colorat": good is not None,
                     "σ obs.": n_sig, "Sursa": src})
    return pd.DataFrame(rows)


def summary(table):
    """(se îmbunătățesc, se deteriorează, rânduri colorate cu date) pe rândurile cu sens unic."""
    col = table[table["Colorat"]]
    better = int((col["Efect"] == "favorabil").sum())
    worse = int((col["Efect"] == "nefavorabil").sum())
    with_data = int(col["Direcție"].notna().sum())
    return better, worse, with_data
