"""Calcule macroeconomice. Funcții pure."""
import numpy as np
import pandas as pd

from data.helpers import ro, score_ro


# Serii FRED publicate în persoane, aduse la mii ca să fie comparabile cu PAYEMS (mii) și cu pragurile din
# interpret_fred. ADPMNUSNERSA (ADP, nivel lunar, ajustat sezonier) înlocuiește ADPCHGS, scoasă din FRED (404, nov. 2026).
FRED_ADP = "ADPMNUSNERSA"
FRED_PERSONS_TO_THOUSANDS = frozenset({FRED_ADP})


# Serii FRED care sunt numărători (mii de persoane, mii de locuințe, milioane USD): afișate fără zecimale.
# Celelalte (indici de prețuri, producție, rate în %, sentiment) rămân cu 2 zecimale.
FRED_COUNT_CODES = frozenset({"PAYEMS", FRED_ADP, "JTSJOL", "RSAFS", "HOUST"})

# Regula Sahm (Claudia Sahm, 2019): media pe 3 luni a șomajului SUA minus minimul mediilor pe 3 luni din ultimele
# 12 luni. FRED SAHMREALTIME o publică gata calculată, pe datele disponibile la momentul fiecărei publicări.
# Pragul 0,50 pp e cel din lucrarea originală (a însoțit toate recesiunile SUA din 1970; în 2024 a dat o alarmă
# fără recesiune). Sub prag, 0,30 pp e doar o zonă de atenție aleasă de noi, netestată.
FRED_SAHM = "SAHMREALTIME"
SAHM_TRIGGER = 0.50
SAHM_WATCH = 0.30

# Alerta de stagflație (P5, aleasă de Daniel la 29.12.2026 din tools/stagflatie.py): Core PCE pe 12 luni ≥ 3,5% și regula
# Sahm ≥ SAHM_WATCH. Din 1983: aprinsă 16 luni din 527, în 3 episoade; regulile vechi, 86 și 123 de luni. Pragurile
# sunt alese după ce s-au văzut datele, iar randamentele de după alertă nu au fost măsurate.
STAGFLATION_CORE_PCE = 3.5


def stagflation_alert(core_pce_yoy, sahm):
    """Textul alertei, același în Sinteză și în Barometru, sau None (sub prag ori valoare lipsă).
    core_pce_yoy: Core PCE pe 12 luni, în %. sahm: SAHMREALTIME, în pp."""
    if core_pce_yoy is None or sahm is None or not (core_pce_yoy >= STAGFLATION_CORE_PCE and sahm >= SAHM_WATCH):
        return None                                        # NaN: comparația e falsă, deci tot None
    return (f"Inflația de bază (Core PCE) e {ro(core_pce_yoy):.2f}% pe 12 luni (prag {ro(STAGFLATION_CORE_PCE):.1f}%), iar media pe 3 luni "
            f"a șomajului e cu {ro(sahm):.2f} pp peste minimul din ultimele 12 luni (prag {ro(SAHM_WATCH):.2f} pp). "
            "Inflație mare și piața muncii în slăbire, în același timp. Regulă netestată pe randamente.")


def fred_decimals(code):
    """Zecimalele afișate pentru valoarea unei serii FRED: 0 la numărători, 2 în rest."""
    return 0 if code in FRED_COUNT_CODES else 2


def fred_in_thousands(code, series):
    """Seria FRED în unitatea folosită de aplicație: persoane → mii pentru codurile din FRED_PERSONS_TO_THOUSANDS.

    Celelalte serii rămân neschimbate. Exemplu: ADP 132.885.000 → 132.885,0 (mii); variația lunară
    132.971.000 − 132.885.000 = 86.000 persoane devine +86,0K, comparabilă cu NFP."""
    s = pd.Series(series, dtype="float64")
    return s / 1000.0 if code in FRED_PERSONS_TO_THOUSANDS else s


def yoy_pct(series, max_gap_days=45):
    """Variația procentuală an/an a unei serii lunare (ex. indicele CPI).

    Compară ultima observație cu observația de acum 12 luni. Întoarce None dacă
    seria nu acoperă 12 luni sau dacă observația de referință e mai veche cu
    peste `max_gap_days` față de data-țintă.

    Inflația se calculează din NIVELUL indicelui: CPI_t / CPI_{t-12} - 1.
    Nivelul indicelui (ex. 320) nu este o rată a inflației.
    """
    if series is None:
        return None
    s = pd.Series(series).dropna()
    if len(s) < 2:
        return None
    last_date = s.index[-1]
    target = last_date - pd.DateOffset(years=1)
    base = s[s.index <= target]
    if base.empty:
        return None
    base_date = base.index[-1]
    if (target - base_date).days > max_gap_days:
        return None
    base_val = float(base.iloc[-1])
    if base_val == 0:
        return None
    return (float(s.iloc[-1]) / base_val - 1) * 100


def real_rate(policy_rate_pct, inflation_yoy_pct):
    """Rata reală a dobânzii = dobânda de politică monetară - inflația an/an (ambele în %)."""
    if policy_rate_pct is None or inflation_yoy_pct is None:
        return None
    return float(policy_rate_pct) - float(inflation_yoy_pct)


# --- Curba randamentelor pe piața acțiunii -------------------------------------

EUROZONE_SUFFIXES = (".DE", ".F", ".PA", ".AS", ".MI", ".MC", ".BR", ".LS", ".HE", ".VI", ".IR", ".AT")


def market_of(symbol, currency=None):
    """Piața pentru curba randamentelor: "RO" (.RO), "EU" (bursă din zona euro sau acțiune în EUR),
    "US" (acțiune în USD fără sufix de bursă străină, inclusiv ADR-urile din SUA) sau None (altă piață:
    Londra, Elveția etc., pentru care nu există încă o curbă în aplicație)."""
    sym = str(symbol or "").upper()
    cur = str(currency or "").upper()
    if sym.endswith(".RO"):
        return "RO"
    if sym.endswith(EUROZONE_SUFFIXES) or cur == "EUR":
        return "EU"
    if cur == "USD" and "." not in sym.replace("-", ""):
        return "US"
    return None


def monthly_spread(long_rate, short_rate):
    """Dobânda lungă − dobânda scurtă pe ultima lună prezentă în ambele serii lunare (procente, indexate
    pe perioadă „AAAA-LL” sau pe dată). Nu amestecă luni diferite. {"spread", "long", "short", "month"}
    (month = "AAAA-LL") sau None dacă nu există nicio lună comună."""
    def _monthly(series):
        s = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
        if s.empty:
            return s
        s.index = pd.PeriodIndex([pd.Period(str(i)[:7], "M") for i in s.index])
        return s[~s.index.duplicated(keep="last")]

    if long_rate is None or short_rate is None:
        return None
    both = pd.concat([_monthly(long_rate).rename("l"), _monthly(short_rate).rename("s")], axis=1, join="inner").dropna()
    if both.empty:
        return None
    month = both.index.max()
    lv, sv = float(both.loc[month, "l"]), float(both.loc[month, "s"])
    return {"spread": lv - sv, "long": lv, "short": sv, "month": str(month)}


TBILL_13W_DAYS = 91


def tbill_discount_to_bey(discount_pct, days=TBILL_13W_DAYS):
    """Randamentul de discount al unui titlu de stat SUA pe termen scurt (ex. ^IRX, în procente) → randament echivalent
    de obligațiune (bond-equivalent yield), convenția în care sunt ^TNX și FRED DGS3MO:
    BEY = 365 × d ÷ (360 − d × t), cu d zecimal și t = zilele până la scadență (≤ 182; 13 săptămâni = 91).
    Exemplu: d = 4,00% → 365 × 0,04 ÷ (360 − 0,04 × 91) = 4,097%.
    Primește un număr sau o serie; lipsă/neinterpretabil → None (număr) sau NaN (serie)."""
    if isinstance(discount_pct, pd.Series):
        d = pd.to_numeric(discount_pct, errors="coerce") / 100.0
        return 100.0 * 365.0 * d / (360.0 - d * days)
    v = _finite(discount_pct)
    if v is None:
        return None
    d = v / 100.0
    return 100.0 * 365.0 * d / (360.0 - d * days)


def same_day_spread(long_close, short_close):
    """10 ani − 3 luni din închideri zilnice (ex. ^TNX, ^IRX, în procente), pe ultima zi prezentă în ambele.
    {"spread", "long", "short", "date"} sau None."""
    if long_close is None or short_close is None:
        return None
    def _clean(s):
        s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
        idx = pd.DatetimeIndex(s.index)
        s.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        return s[~s.index.duplicated(keep="last")]
    both = pd.concat([_clean(long_close).rename("l"), _clean(short_close).rename("s")], axis=1, join="inner").dropna()
    if both.empty:
        return None
    d = both.index.max()
    lv, sv = float(both.loc[d, "l"]), float(both.loc[d, "s"])
    return {"spread": lv - sv, "long": lv, "short": sv, "date": d}


# ---------------------------------------------------------------------------
# Verdictul macro din „Piață Globală”: piloni cu scor 0–100, ponderi fixe, lipsă = exclus.
# Pragurile pilonilor și ale verdictului sunt orientative, netestate (nu există încă un test istoric).
# ---------------------------------------------------------------------------
MACRO_WEIGHTS = {"credit": 30, "vix": 20, "dolar": 15, "sectoare": 15, "curba": 10, "sentiment": 10}
MACRO_NAMES = {"credit": "Piața de credit (HYG/IEF)", "vix": "Volatilitate (VIX)",
               "dolar": "Dolar vs acțiuni (corelație SPY/UUP)", "sectoare": "Rotația sectorială (1 lună)",
               "curba": "Curba randamentelor (10A − 3L)", "sentiment": "Sentimentul știrilor"}
MACRO_MIN_WEIGHT = 50          # sub atâta pondere cu date, fără verdict
MACRO_FAVORABLE, MACRO_ADVERSE = 60.0, 40.0
CREDIT_SMA_DAYS, CREDIT_BAND = 50, 0.01
VIX_CALM, VIX_PANIC = 15.0, 25.0
DOLLAR_CORR_SEVERE = -0.70
SECTOR_CYCLICAL = ("Tehnologie", "Consum Discreționar", "Financiar", "Comunicații")
SECTOR_DEFENSIVE = ("Utilități", "Consum de Bază")
# Credit, sectoare și curbă sunt liniare din 24.12.2026 (înainte, în trepte de 50 de puncte): măsurat cu
# tools/macro_salturi.py pe 23.12.2021–23.12.2026, salturile de ≥ 10 puncte de la o zi la alta scad de la 282 la 169.
# ±4 pp: în ~20% din zile pilonul e la fiecare capăt. S-a măsurat stabilitatea, nu puterea de predicție.
SECTOR_GAP_BAND = 0.04
CURVE_FULL_PP = 0.5
SENTIMENT_BAND = 0.15


def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _pillar(score, value, detail):
    return {"score": None if score is None else float(np.clip(score, 0.0, 100.0)), "value": value, "detail": detail}


def pillar_credit(ratio):
    """HYG/IEF față de media lui pe 50 de ședințe, liniar: ≤ −1% = 0, 0% = 50, ≥ +1% = 100."""
    s = pd.to_numeric(pd.Series(ratio, dtype="float64"), errors="coerce").dropna() if ratio is not None else pd.Series(dtype="float64")
    if len(s) < CREDIT_SMA_DAYS:
        return _pillar(None, None, f"sub {CREDIT_SMA_DAYS} de ședințe de istoric HYG/IEF")
    sma = float(s.iloc[-CREDIT_SMA_DAYS:].mean())
    dev = float(s.iloc[-1]) / sma - 1.0
    score = 50.0 + 50.0 * dev / CREDIT_BAND
    return _pillar(score, dev, f"HYG/IEF la {ro(dev * 100):+.2f}% față de media pe {CREDIT_SMA_DAYS} de ședințe")


def credit_sentence(pillar):
    """Propoziția despre piața de credit din Sinteza AI, din pilonul `pillar_credit` (aceeași bandă): semnal numai la
    capete (scor 0 sau 100), „fără semnal clar” în interiorul benzii, unde scorul e liniar.
    None dacă pilonul n-are date: Sinteza nu afirmă nimic despre credit."""
    if not pillar or pillar.get("score") is None or pillar.get("value") is None:
        return None
    dev = f"HYG/IEF {ro(pillar['value'] * 100):+.2f}% față de media pe {CREDIT_SMA_DAYS} de ședințe"
    if pillar["score"] >= 100:
        return f"Piața de credit: apetit pentru risc ({dev}, peste banda de ±{CREDIT_BAND * 100:.0f}%)."
    if pillar["score"] <= 0:
        return f"Piața de credit: retragere din risc ({dev}, sub banda de ±{CREDIT_BAND * 100:.0f}%)."
    return f"Piața de credit: fără semnal clar ({dev}, în interiorul benzii de ±{CREDIT_BAND * 100:.0f}%)."


def credit_band_frame(ratio):
    """Graficul pilonului „Piața de credit”: seria HYG/IEF, media ei pe CREDIT_SMA_DAYS ședințe (aceeași ca în
    `pillar_credit`) și banda ±CREDIT_BAND în jurul mediei. Coloane ratio, sma, upper, lower; media e NaN până la
    prima fereastră completă (nu se completează). DataFrame gol pe serie goală."""
    s = pd.to_numeric(pd.Series(ratio, dtype="float64"), errors="coerce").dropna() if ratio is not None else pd.Series(dtype="float64")
    if s.empty:
        return pd.DataFrame(columns=["ratio", "sma", "upper", "lower"], dtype="float64")
    sma = s.rolling(CREDIT_SMA_DAYS, min_periods=CREDIT_SMA_DAYS).mean()
    return pd.DataFrame({"ratio": s, "sma": sma, "upper": sma * (1 + CREDIT_BAND), "lower": sma * (1 - CREDIT_BAND)})


def pillar_vix(vix):
    """VIX ≤ 15 = 100, ≥ 25 = 0, liniar între (20 = 50)."""
    v = _finite(vix)
    if v is None or v <= 0:
        return _pillar(None, None, "VIX indisponibil")
    score = (VIX_PANIC - v) / (VIX_PANIC - VIX_CALM) * 100.0
    return _pillar(score, v, f"VIX {ro(v):.1f}")


def pillar_dollar(corr):
    """Corelația SPY/UUP pe 3 luni: ≤ −0,70 = 0, ≥ 0 = 100, liniar între."""
    c = _finite(corr)
    if c is None:
        return _pillar(None, None, "corelația SPY/UUP indisponibilă")
    score = (c - DOLLAR_CORR_SEVERE) / (0.0 - DOLLAR_CORR_SEVERE) * 100.0
    return _pillar(score, c, f"corelație {ro(c):+.2f}")


def _sector_means(month_returns):
    """(media celor 4 sectoare ciclice, media celor 2 defensive) sau None dacă lipsește oricare dintre cele 6:
    o medie pe alte sectoare ar fi altă mărime."""
    clean = {k: _finite(v) for k, v in (month_returns or {}).items()}
    cyc, dfn = [clean.get(k) for k in SECTOR_CYCLICAL], [clean.get(k) for k in SECTOR_DEFENSIVE]
    if any(v is None for v in cyc + dfn):
        return None
    return sum(cyc) / len(cyc), sum(dfn) / len(dfn)


def sector_gap(month_returns):
    """Ciclice − defensive: diferența mediilor randamentelor pe o lună (fracție) sau None."""
    means = _sector_means(month_returns)
    return None if means is None else means[0] - means[1]


def pillar_sectors(month_returns, half_width=SECTOR_GAP_BAND):
    """Media sectoarelor ciclice − media celor defensive pe o lună, liniar: ≤ −4 pp = 0, 0 = 50, ≥ +4 pp = 100.
    `month_returns`: dict sector -> randament (fracție); `half_width`: capătul intervalului (fracție)."""
    means = _sector_means(month_returns)
    if means is None:
        return _pillar(None, None, "lipsește un sector ciclic sau defensiv cu randament pe o lună")
    gap = means[0] - means[1]
    return _pillar(50.0 + 50.0 * gap / half_width, gap,
                   f"ciclice {ro(means[0] * 100):+.2f}% − defensive {ro(means[1] * 100):+.2f}% pe o lună "
                   f"= {ro(gap * 100):+.2f} pp")


# Harta sectoarelor: eticheta folosește aceeași diferență ca pilonul. 1 lună: ±0,8 pp = pilonul la 60 / 40.
# „Azi”: ±0,2 pp, același prag redus cu raportul volatilităților (1,19 pp pe zi față de 5,18 pp pe lună; ETF-urile
# XL*, 23.12.2021–23.12.2026). Schimbări de etichetă, regula veche → nouă: 278 → 202 pe o lună, 872 → 760 pe zi.
# S-a măsurat stabilitatea, nu puterea de predicție.
SECTOR_MAP_BAND_MONTH, SECTOR_MAP_BAND_DAY = 0.008, 0.002
ENERGY_LEAD_MIN, ENERGY_MAX_POSITIVE = 0.01, 3


def sector_map_reading(returns, band):
    """Eticheta hărții sectoarelor din media ciclicelor − media defensivelor (aceleași 6 sectoare ca pilonul).

    `returns`: dict sector -> randament (fracție) pe orizontul ales; `band`: pragul (fracție).
    Întoarce dict: state 'risk_on' (≥ +band) / 'risk_off' (< −band) / 'echilibru' / None (lipsește unul din cele 6),
    gap (fracție sau None), detail (calculul sau ce lipsește), notes (observații separate, care nu schimbă eticheta)."""
    clean = {k: v for k, v in ((k, _finite(v)) for k, v in (returns or {}).items()) if v is not None}
    notes = []
    if clean:
        leader, positive = max(clean, key=clean.get), sum(v > 0 for v in clean.values())
        if positive == 0:
            notes.append("Niciun sector nu e pe plus.")
        elif leader == "Energie" and clean[leader] > ENERGY_LEAD_MIN and positive <= ENERGY_MAX_POSITIVE:
            notes.append(f"Energia conduce ({ro(clean[leader] * 100):+.2f}%), sectoare pe plus: {positive} din {len(clean)}.")
    means = _sector_means(clean)
    if means is None:
        missing = [k for k in SECTOR_CYCLICAL + SECTOR_DEFENSIVE if k not in clean]
        return {"state": None, "gap": None, "detail": "fără date: " + ", ".join(missing), "notes": notes}
    gap = means[0] - means[1]
    state = "risk_on" if gap >= band else "risk_off" if gap < -band else "echilibru"
    return {"state": state, "gap": gap, "notes": notes,
            "detail": f"ciclice {ro(means[0] * 100):+.2f}% − defensive {ro(means[1] * 100):+.2f}% = {ro(gap * 100):+.2f} pp"}


def pillar_curve(spread):
    """10A − 3L, aceeași zi, liniar: ≤ 0 pp (plată sau inversată) = 0, 0,25 pp = 50, ≥ 0,5 pp = 100."""
    s = _finite(spread)
    if s is None:
        return _pillar(None, None, "spread 10A − 3L indisponibil")
    return _pillar(100.0 * s / CURVE_FULL_PP, s, f"spread {ro(s):+.2f} pp")


def pillar_sentiment(sentiment):
    """Media FinBERT pe titluri (−1…+1): > 0,15 = 100, < −0,15 = 0, între = 50."""
    s = _finite(sentiment)
    if s is None:
        return _pillar(None, None, "fără știri analizate")
    score = 100.0 if s > SENTIMENT_BAND else 0.0 if s < -SENTIMENT_BAND else 50.0
    return _pillar(score, s, f"sentiment mediu {ro(s):+.2f}")


def macro_verdict(pillars):
    """Scorul agregat = media ponderată a pilonilor cu date (`MACRO_WEIGHTS`), renormalizată pe ponderea
    disponibilă. Fără verdict dacă ponderea cu date e sub `MACRO_MIN_WEIGHT`.

    `pillars`: dict cheie -> rezultatul `pillar_*`. Întoarce dict: score (None = N/A), label
    ('FAVORABIL'/'MIXT'/'DEFAVORABIL'/None), weight_used, missing (chei fără date)."""
    used = {k: p for k, p in pillars.items() if k in MACRO_WEIGHTS and p and p.get("score") is not None}
    missing = [k for k in MACRO_WEIGHTS if k not in used]
    w = sum(MACRO_WEIGHTS[k] for k in used)
    if w < MACRO_MIN_WEIGHT:
        return {"score": None, "label": None, "weight_used": w, "missing": missing}
    score = sum(MACRO_WEIGHTS[k] * used[k]["score"] for k in used) / w
    label = "FAVORABIL" if score >= MACRO_FAVORABLE else "DEFAVORABIL" if score < MACRO_ADVERSE else "MIXT"
    return {"score": score, "label": label, "weight_used": w, "missing": missing}


MACRO_SHORT = {"credit": "Credit", "vix": "VIX", "dolar": "Dolar", "sectoare": "Sectoare",
               "curba": "Curba", "sentiment": "Sentiment"}


def macro_explanation(pillars, verdict):
    """Explicația scorului macro, afișată în pagină (text simplu, fără HTML).

    Pentru fiecare pilon cu date: abaterea față de neutru = (scor − 50) × pondere ÷ ponderea cu date.
    Suma abaterilor + 50 = scorul. Întoarce dict: lines (listă de propoziții), pulls (listă
    (cheie, scor, abatere) sortată crescător după abatere), missing (chei fără date)."""
    w = verdict.get("weight_used") or 0
    missing = list(verdict.get("missing") or [])
    score = verdict.get("score")
    lines = []
    if score is None:
        lines.append(f"Fără scor: doar {w}% din ponderi au date (minimum {MACRO_MIN_WEIGHT}%).")
        if missing:
            lines.append("Fără date: " + ", ".join(MACRO_SHORT[k] for k in missing) + ".")
        return {"lines": lines, "pulls": [], "missing": missing}
    pulls = sorted(((k, pillars[k]["score"], (pillars[k]["score"] - 50.0) * MACRO_WEIGHTS[k] / w)
                    for k in MACRO_WEIGHTS if k not in missing), key=lambda t: t[2])
    lines.append(f"Scorul {score_ro(score)} din 100 = media ponderată a pilonilor cu date ({w}% din ponderi): "
                 "0 = mediu nefavorabil, 50 = neutru, 100 = favorabil. "
                 f"FAVORABIL de la {MACRO_FAVORABLE:.0f}, DEFAVORABIL sub {MACRO_ADVERSE:.0f}, între ele MIXT.")
    parts = [f"{MACRO_SHORT[k]} {ro(sc):.0f} → {ro(d):+.1f}" for k, sc, d in pulls]
    lines.append(f"Pornind de la neutru (50), fiecare pilon adaugă (scor − 50) × pondere ÷ {w}: "
                 + "; ".join(parts) + f". Total {'+' if score >= 50 else ''}{score_ro(score - 50)} → {score_ro(score)}.")
    neg = [t for t in pulls if t[2] < 0]
    pos = [t for t in pulls if t[2] > 0]
    tail = []
    if neg:
        tail.append(f"a tras cel mai mult în jos {MACRO_NAMES[neg[0][0]]} ({ro(neg[0][2]):+.1f})")
    if pos:
        tail.append(f"a ajutat cel mai mult {MACRO_NAMES[pos[-1][0]]} ({ro(pos[-1][2]):+.1f})")
    if tail:
        lines.append("Azi " + ", ".join(tail) + ".")
    if missing:
        lines.append("Fără date acum: " + ", ".join(MACRO_SHORT[k] for k in missing)
                     + " — ponderea lor se reîmparte la ceilalți piloni (nu contează ca neutri).")
    return {"lines": lines, "pulls": pulls, "missing": missing}


def period_return(close, months=1):
    """Randamentul pe ultimele `months` luni calendaristice: ultima închidere ÷ ultima închidere
    de la sau înainte de (ultima dată − months) − 1. None dacă istoricul nu acoperă perioada."""
    s = pd.to_numeric(pd.Series(close, dtype="float64"), errors="coerce").dropna() if close is not None else pd.Series(dtype="float64")
    if len(s) < 2:
        return None
    s = s.sort_index()
    cutoff = s.index[-1] - pd.DateOffset(months=months)
    before = s[s.index <= cutoff]
    if before.empty or before.iloc[-1] <= 0:
        return None
    return float(s.iloc[-1] / before.iloc[-1] - 1.0)


# ---------------------------------------------------------------------------
# „Indicatori Macroeconomici” și „Ghidul macro” din Piață Globală: variații pe ultimele două ședințe valide
# ale fiecărei serii (piețele au calendare diferite), randamentele în puncte procentuale, lipsă = None.
# Pragurile sunt orientative, netestate.
# ---------------------------------------------------------------------------
YIELD_MOVE_PP = 0.25          # variația randamentului pe 10 ani într-o lună care contează (25 de puncte de bază)


def last_change(close):
    """Ultima valoare și variația față de ședința precedentă cu valoare: dict last, prev, abs, pct (%), date.
    None pe serie cu mai puțin de două valori."""
    s = pd.to_numeric(pd.Series(close, dtype="float64"), errors="coerce").dropna() if close is not None else pd.Series(dtype="float64")
    if len(s) < 2:
        return None
    last, prev = float(s.iloc[-1]), float(s.iloc[-2])
    return {"last": last, "prev": prev, "abs": last - prev, "pct": (last / prev - 1.0) * 100.0 if prev != 0 else None,
            "date": s.index[-1]}


def change_over(close, months):
    """Variația absolută față de ultima valoare de la sau înainte de aceeași zi de acum `months` luni; None dacă seria nu acoperă."""
    s = pd.to_numeric(pd.Series(close, dtype="float64"), errors="coerce").dropna() if close is not None else pd.Series(dtype="float64")
    if len(s) < 2:
        return None
    cutoff = s.index[-1] - pd.DateOffset(months=months)
    before = s[s.index <= cutoff]
    if before.empty:
        return None
    return float(s.iloc[-1] - before.iloc[-1])


FED_TARGET_MONTHS = 3        # ca „Δ 3 luni” din tabelul dobânzilor; ședințele FOMC sunt la ~6 săptămâni


def fed_target_change(lower, upper, months=FED_TARGET_MONTHS):
    """Intervalul țintă al Fed acum și schimbarea lui față de acum `months` luni: {"low", "high", "change", "months"}
    sau None. Zilnic, nu media lunară FEDFUNDS: aceasta vine cu o lună întârziere și nu vedea o decizie din luna în
    curs („Dobânda menținută” după majorarea din dec. 2026)."""
    def dated(s):
        if s is None or len(s) == 0:
            return None
        s = pd.Series(s).copy()
        s.index = pd.to_datetime(s.index)
        return s.dropna().sort_index()
    lo, hi = dated(lower), dated(upper)
    if lo is None or hi is None or lo.empty or hi.empty:
        return None
    change = change_over(hi, months)
    if change is None:
        return None
    return {"low": float(lo.iloc[-1]), "high": float(hi.iloc[-1]), "change": change, "months": months}


def yield_trend(month_change_pp):
    """'creste' / 'scade' / 'stabil' după variația randamentului pe 10 ani într-o lună (± 0,25 pp), sau None."""
    v = _finite(month_change_pp)
    if v is None:
        return None
    return "creste" if v > YIELD_MOVE_PP else "scade" if v < -YIELD_MOVE_PP else "stabil"


ROTATION_BAND_PCT = 1.5       # variația raportului Nasdaq / Dow într-o lună sub care niciunul nu conduce clar


def rotation_state(change_pct):
    """'nasdaq' / 'dow' / 'echilibru' după variația raportului Nasdaq / Dow într-o lună (±1,5%, netestat)."""
    return "nasdaq" if change_pct > ROTATION_BAND_PCT else "dow" if change_pct < -ROTATION_BAND_PCT else "echilibru"


def daily_cross_asset_signals(pct, tnx_pp=None, vix_pct=None):
    """Semnalele zilei din „Ghidul macro”, pe variațiile de azi (procente; randamentul 10 ani în puncte procentuale).

    `pct`: dict cheie -> variația % a zilei pentru 'usd' (DX-Y.NYB), 'gold', 'oil', 'copper'; lipsă = None (regula se sare).
    Întoarce lista de chei de semnal (texte în interfață). Pragurile (0,3%, 0,5%, 1%, 10 pb, VIX +10%) sunt cele vechi,
    exprimate corect, netestate."""
    g = lambda k: _finite((pct or {}).get(k))
    usd, gold, oil, copper = g("usd"), g("gold"), g("oil"), g("copper")
    tnx, vix = _finite(tnx_pp), _finite(vix_pct)
    out = []
    if usd is not None and gold is not None and usd < -0.3 and gold > 0.3:
        out.append("aur_refugiu")
    if usd is not None and oil is not None and usd > 0.3 and oil < -0.5:
        out.append("petrol_dolar")
    if copper is not None and copper > 1.0:
        out.append("cupru_expansiune")
    if tnx is not None and tnx > 0.10:
        out.append("dobanzi_cresc")
    elif tnx is not None and tnx < -0.10:
        out.append("dobanzi_scad")
    if gold is not None and usd is not None and vix is not None and gold > 1.0 and usd > 0.5 and vix > 10.0:
        out.append("fuga_siguranta")
    return out


# Barometrul FED din Piață Globală
# Barometrul FRED: ce înseamnă o creștere (P13, 27.12.2026). Dobânda Fed nu e în nicio listă: sensul depinde de context.
FRED_RISE_GOOD = frozenset({"PAYEMS", FRED_ADP, "JTSJOL", "RSAFS", "INDPRO", "HOUST", "UMCSENT"})
FRED_RISE_BAD = frozenset({"UNRATE", FRED_SAHM})
# Prețurile cresc aproape în fiecare lună: contează doar peste pragul lunar (%), același ca în Sinteză și în interpret_fred.
FRED_PRICE_LIMITS = {"CPIAUCSL": 0.2, "CPILFESL": 0.3, "PCEPILFE": 0.2}
FRED_CHANGE_K = frozenset({"PAYEMS", FRED_ADP, "JTSJOL"})      # variația în mii
FRED_CHANGE_PP = frozenset({"UNRATE", "FEDFUNDS", FRED_SAHM})  # serii în procente: variația în puncte procentuale


def fred_change_text(code, change):
    """Variația lunară cu unitatea ei: K (mii), pp, „pct.” (puncte de indice, UMCSENT) sau % (restul)."""
    if code in FRED_CHANGE_K:
        return f"{ro(change):+.0f}K"
    unit = " pp" if code in FRED_CHANGE_PP else " pct." if code == "UMCSENT" else "%"
    return f"{ro(change):+.2f}{unit}"


def fred_change_tone(code, change):
    """'bun' / 'slab' / 'neutru' după sensul economic al variației lunare; lipsă sau variație afișată ca 0 → 'neutru'."""
    v = _finite(change)
    if v is None or round(v, 0 if code in FRED_CHANGE_K else 2) == 0:
        return "neutru"
    if code in FRED_PRICE_LIMITS:
        return "slab" if v > FRED_PRICE_LIMITS[code] else "neutru"
    if code in FRED_RISE_GOOD:
        return "bun" if v > 0 else "slab"
    if code in FRED_RISE_BAD:
        return "slab" if v > 0 else "bun"
    return "neutru"


def interpret_fred(df_macro):
    """Interpretarea Barometrului FED: reguli pe variațiile lunare din `get_fred_macro_data`.
    Un indicator lipsă nu mai e 0: regulile care au nevoie de el se sar (înainte, șomajul lipsă = 0 declanșa „Goldilocks”).
    Pragurile sunt orientative, netestate."""
    if df_macro.empty: return []
    
    bullets = []
    m = {row['_simbol']: row for _, row in df_macro.iterrows()}

    def _f(x):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return None
        return v if np.isfinite(v) else None

    def gv(sym): return _f(m[sym].get('Valoare Curentă')) if sym in m else None
    def gc(sym): return _f(m[sym].get('_change_raw')) if sym in m else None
    def has(*vals): return all(v is not None for v in vals)

    # 1. INFLAȚIA (variația lunară a indicilor de bază) și dobânda reală (Fed − CPI an/an)
    pce, cpi_core, fed_rate = gc('PCEPILFE'), gc('CPILFESL'), gv('FEDFUNDS')
    cpi_yoy = _f(m['CPIAUCSL'].get('_yoy')) if 'CPIAUCSL' in m else None
    real_rate_pct = real_rate(fed_rate, cpi_yoy) if has(fed_rate, cpi_yoy) else None

    if (pce is not None and pce > 0.2) or (cpi_core is not None and cpi_core > 0.3):
        parts = [f"{name} {ro(v):+.2f}% pe lună (prag {lim})" for name, v, lim in
                 (("Core PCE", pce, "+0,2%"), ("Core CPI", cpi_core, "+0,3%")) if v is not None]
        bullets.append(f"🔥 **INFLAȚIE REZISTENTĂ:** {', '.join(parts)}. "
                       "Reper: ținta Fed de 2% pe an înseamnă circa +0,17% pe lună.")
    elif pce is not None and pce <= 0.15 and real_rate_pct is not None and real_rate_pct > 2:
        bullets.append(f"❄️ **DEZINFLAȚIE CU DOBÂNZI REALE MARI:** inflația de bază încetinește, iar dobânda reală e {ro(real_rate_pct):.1f}%. "
                       "Dobânda reală = dobânda Fed − inflația CPI pe 12 luni.")

    # 2. PIAȚA MUNCII
    nfp, adp, unrate, unrate_chg, jolts_chg = gc('PAYEMS'), gc(FRED_ADP), gv('UNRATE'), gc('UNRATE'), gc('JTSJOL')
    if has(nfp, adp) and nfp > 200 and adp < 100:
        bullets.append("🔄 **DIVERGENȚĂ PRIVAT-STAT:** NFP (total, oficial) peste +200 de mii, ADP (doar sectorul privat) sub +100 de mii în aceeași lună. Sunt sondaje diferite, deci o parte din diferență poate fi de metodă.")
    if has(unrate, unrate_chg) and unrate_chg > 0.1 and unrate > 4.0:
        bullets.append("🚨 **ȘOMAJ ÎN CREȘTERE:** Rata șomajului e peste 4% și a urcat cu peste 0,1 pp față de luna precedentă. "
                       "E o atenționare pe o singură lună, mai sensibilă decât regula Sahm (rândul de mai jos).")
    sahm = gv(FRED_SAHM)
    if sahm is not None:
        sahm_txt = f"{ro(sahm):.2f} pp"
        if sahm >= SAHM_TRIGGER:
            bullets.append(f"🚨 **REGULA SAHM DECLANȘATĂ:** {sahm_txt} (prag {ro(SAHM_TRIGGER):.2f} pp). Media pe 3 luni a șomajului "
                           "e cu cel puțin 0,5 pp peste minimul din ultimele 12 luni. Semnalul a însoțit toate recesiunile SUA "
                           "din 1970; în 2024 a dat o alarmă fără recesiune.")
        elif sahm >= SAHM_WATCH:
            bullets.append(f"⚠️ **REGULA SAHM SE APROPIE DE PRAG:** {sahm_txt}, pragul e {ro(SAHM_TRIGGER):.2f} pp. "
                           f"Zona {ro(SAHM_WATCH):.2f}–{ro(SAHM_TRIGGER):.2f} pp e aleasă de noi ca atenționare, netestată.")
    if jolts_chg is not None and jolts_chg < -400:
        bullets.append("📉 **SCĂDERE A LOCURILOR DE MUNCĂ VACANTE:** Peste 400 de mii de posturi vacante mai puțin (JOLTS) într-o lună. "
                       "Seria e volatilă și se revizuiește: o singură lună nu arată o tendință.")

    # 3. CONSUMUL ȘI SENTIMENTUL
    retail, sentiment = gc('RSAFS'), gc('UMCSENT')
    if has(retail, sentiment) and retail < 0 and sentiment < 0:
        bullets.append("⚠️ **STAGNARE CONSUM:** Vânzările de retail și încrederea consumatorilor scad în aceeași lună. Consumul e ~70% din PIB-ul SUA.")
    elif has(retail, sentiment) and retail > 0.5 and sentiment < -2.0:
        bullets.append("💸 **CONSUM ȘI ÎNCREDERE ÎN SENS OPUS:** Vânzările de retail cresc cu peste 0,5% într-o lună, iar încrederea scade cu peste 2 puncte. Vânzările sunt nominale: includ și creșterea prețurilor.")

    # 4. INDICATORI AVANSAȚI
    housing, ind_prod = gc('HOUST'), gc('INDPRO')
    if has(housing, ind_prod) and housing < -3.0 and ind_prod < -0.3:
        bullets.append("🏗️ **FRÂNĂ INDUSTRIALĂ ȘI IMOBILIARĂ:** Construcțiile noi scad cu peste 3%, iar producția industrială cu peste 0,3% în aceeași lună.")
    elif housing is not None and housing > 2.0:
        bullets.append("🏠 **CONSTRUCȚII ÎN CREȘTERE:** Construcțiile noi cresc cu peste 2% într-o lună. Seria e volatilă de la o lună la alta.")

    # 5. SINTEZA (doar cu toate datele necesare)
    pce_yoy = _f(m['PCEPILFE'].get('_yoy')) if 'PCEPILFE' in m else None
    stagflation = stagflation_alert(pce_yoy, sahm)
    if stagflation:
        bullets.append(f"🌪️ **ALERTĂ STAGFLAȚIE:** {stagflation}")
    elif has(unrate, pce, retail) and unrate < 4.0 and pce < 0.2 and retail > 0:
        bullets.append("🌟 **REGIM GOLDILOCKS:** Șomaj sub 4%, inflație de bază sub +0,2% pe lună, consum în creștere.")

    missing = [n for n, v in (("Core PCE", pce), ("Core CPI", cpi_core), ("șomaj", unrate), ("NFP", nfp), ("ADP", adp),
                               ("JOLTS", jolts_chg), ("retail", retail), ("sentiment", sentiment), ("construcții", housing),
                               ("producție industrială", ind_prod), ("regula Sahm", sahm)) if v is None]
    if pce is not None and pce_yoy is None:
        missing.append("Core PCE pe 12 luni")
    if bullets or missing:
        bullets.append("ℹ️ Reguli orientative, netestate, pe ultima lună publicată."
                       + (f" Fără date: {', '.join(missing)} (regulile lor nu s-au evaluat)." if missing else ""))
    return bullets
