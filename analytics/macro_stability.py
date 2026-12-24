"""Stabilitatea scorului macro din „4. Piață Globală”: cât sare de la o zi la alta și din cauza cărui pilon.
Pur (fără `st.*`, fără rețea). Folosit doar de `tools/macro_salturi.py`; aplicația NU importă acest modul.

Compară regulile de acum (`analytics/macro.py`) cu variante treptate ale celor trei piloni în trepte măsurabili pe
istoric (credit, sectoare, curbă). Variantele sunt propuneri, netestate ca putere de predicție: aici se măsoară numai
stabilitatea. Sentimentul nu are istoric, deci scorul istoric stă pe 90 din 100 de puncte de pondere, iar o treaptă
cântărește aici de 100/90 ori mai mult decât în aplicație (sectoare 50 de puncte: 8,33 aici, 7,5 în aplicație).
"""
import numpy as np
import pandas as pd

from analytics import macro as m
from analytics.risk import common_day_correlation

PILLARS = ("credit", "vix", "dolar", "sectoare", "curba")     # fără sentiment: nu are istoric
CURVE_FULL_PP = 0.5             # capetele de azi ale curbei: 0 și 0,5 pp
JUMP_LEVELS = (5.0, 7.5, 10.0)  # puncte de scor, de la o ședință la următoarea
CALM_MARKET = 0.005             # |S&P 500| sub 0,5% în ziua saltului
REVERSAL_SESSIONS = 3
LABELS = ("FAVORABIL", "MIXT", "DEFAVORABIL")
QUOTE_SESSIONS = 10             # aplicația cere „10d” la ^VIX, ^TNX, ^IRX
_EPS = 1e-9                     # 5,00 calculat ca 4,9999999999 rămâne 5,00


# --- Pilonii treptați (propuneri) -------------------------------------------------------------------------------

def pillar_credit_graded(ratio):
    """HYG/IEF față de SMA 50, liniar: −1% sau mai puțin = 0, 0% = 50, +1% sau mai mult = 100."""
    base = m.pillar_credit(ratio)
    if base["score"] is None:
        return base
    return m._pillar(50.0 + 50.0 * base["value"] / m.CREDIT_BAND, base["value"], base["detail"])


def pillar_curve_graded(spread):
    """10A − 3L, liniar: 0 pp sau mai puțin = 0, 0,5 pp sau mai mult = 100."""
    base = m.pillar_curve(spread)
    if base["score"] is None:
        return base
    return m._pillar(100.0 * base["value"] / CURVE_FULL_PP, base["value"], base["detail"])


def sector_gap(month_returns):
    """Media randamentelor pe o lună ale celor 4 sectoare ciclice minus media celor 2 defensive (fracție).
    None dacă lipsește oricare dintre cele 6: o medie pe alte sectoare ar fi altă mărime."""
    clean = {k: m._finite(v) for k, v in (month_returns or {}).items()}
    cyc = [clean.get(k) for k in m.SECTOR_CYCLICAL]
    dfn = [clean.get(k) for k in m.SECTOR_DEFENSIVE]
    if any(v is None for v in cyc + dfn):
        return None
    return sum(cyc) / len(cyc) - sum(dfn) / len(dfn)


def pillar_sectors_graded(month_returns, half_width):
    """Ciclice − defensive pe o lună, liniar: −`half_width` sau mai puțin = 0, 0 = 50, +`half_width` sau mai mult = 100."""
    gap = sector_gap(month_returns)
    if gap is None:
        return m._pillar(None, None, "lipsește un sector ciclic sau defensiv")
    return m._pillar(50.0 + 50.0 * gap / half_width, gap, f"ciclice − defensive {gap * 100:+.2f} pp")


def _width_key(width):
    return f"sectoare_{width * 100:g}pp"


def variants(widths):
    """{variantă: {pilon: coloana din `pillar_table`}}: regulile de acum, fiecare schimbare singură, apoi toate trei."""
    now = {k: k for k in PILLARS}
    out = {"acum": now, "credit": {**now, "credit": "credit_t"}, "curba": {**now, "curba": "curba_t"}}
    for w in widths:
        out[_width_key(w)] = {**now, "sectoare": _width_key(w)}
    for w in widths:
        out[_width_key(w).replace("sectoare", "toate")] = {**now, "credit": "credit_t", "curba": "curba_t",
                                                           "sectoare": _width_key(w)}
    return out


# --- Pilonii zi de zi -------------------------------------------------------------------------------------------

def _pillars_on(day, adj, raw, sector_names, widths):
    """Pilonii la închiderea din `day`, din aceleași ferestre pe care le cere aplicația de la Yahoo."""
    a, r = adj.loc[:day], raw.loc[:day].iloc[-QUOTE_SESSIONS:]
    year, quarter = a.loc[a.index >= day - pd.DateOffset(years=1)], a.loc[a.index >= day - pd.DateOffset(months=3)]
    ratio = (year["HYG"] / year["IEF"]).dropna()
    vix = r["^VIX"].dropna()
    corr, _ = common_day_correlation(quarter[["SPY", "UUP"]], min_obs=30)
    curve = m.same_day_spread(r["^TNX"], m.tbill_discount_to_bey(r["^IRX"]))
    spread = None if curve is None else curve["spread"]
    rets = {name: m.period_return(quarter[tk], months=1) for tk, name in sector_names.items()}
    p = {"credit": m.pillar_credit(ratio), "vix": m.pillar_vix(None if vix.empty else vix.iloc[-1]),
         "dolar": m.pillar_dollar(None if corr.empty else corr.loc["SPY", "UUP"]),
         "sectoare": m.pillar_sectors(rets), "curba": m.pillar_curve(spread),
         "credit_t": pillar_credit_graded(ratio), "curba_t": pillar_curve_graded(spread)}
    p.update({_width_key(w): pillar_sectors_graded(rets, w) for w in widths})
    row = {k: v["score"] for k, v in p.items()}
    row.update({"v_credit": p["credit"]["value"], "v_vix": p["vix"]["value"], "v_dolar": p["dolar"]["value"],
                "v_curba": spread, "v_sectoare": sector_gap(rets)})
    return row, ", ".join(p["sectoare"]["value"] or [])


def pillar_table(adj, raw, sessions, sector_names, widths):
    """Scorurile pilonilor (regulile de acum și variantele treptate) la fiecare ședință, doar din datele de până atunci.

    `adj`: închideri ajustate (HYG, IEF, SPY, UUP, sectoarele); `raw`: ^VIX, ^TNX, ^IRX. Ajustarea ulterioară pentru
    dividende nu aduce date din viitor: pilonii folosesc doar rapoarte între prețuri ale aceleiași serii.
    Lipsă = NaN. Coloanele `v_*` sunt valorile din spatele scorurilor, `top3` primele trei sectoare."""
    rows = [_pillars_on(d, adj, raw, sector_names, widths) for d in sessions]
    out = pd.DataFrame([r for r, _ in rows], index=pd.DatetimeIndex(sessions)).astype("float64")
    out["top3"] = [t for _, t in rows]
    return out


# --- Scorul și salturile ----------------------------------------------------------------------------------------

def score_table(pillars, mapping):
    """Scorul și eticheta pe zi, prin `macro_verdict`, plus contribuțiile `c_<pilon>` = (scor − 50) × pondere ÷
    ponderea cu date (însumate cu 50 dau scorul). Contribuția unui pilon fără date e NaN."""
    rows = []
    for _, line in pillars[list(mapping.values())].iterrows():
        p = {k: {"score": m._finite(line[col])} for k, col in mapping.items()}
        v = m.macro_verdict(p)
        w = v["weight_used"]
        row = {"score": v["score"], "label": v["label"], "weight_used": w}
        for k in mapping:
            s = p[k]["score"]
            row[f"c_{k}"] = None if s is None or not w else (s - 50.0) * m.MACRO_WEIGHTS[k] / w
        rows.append(row)
    out = pd.DataFrame(rows, index=pillars.index)
    num = [c for c in out.columns if c != "label"]
    out[num] = out[num].astype("float64")
    return out


def _comparable(scores):
    """Ședințele comparabile cu precedenta: ambele cu scor și cu aceiași piloni cu date."""
    contrib = scores[[c for c in scores.columns if c.startswith("c_")]]
    same = (contrib.notna() == contrib.notna().shift(1)).all(axis=1)
    return same & scores["score"].notna() & scores["score"].shift(1).notna()


def score_changes(scores):
    """Variația scorului față de ședința precedentă și pilonul care a contribuit cel mai mult în sensul ei.
    Zilele în care s-a schimbat lista pilonilor cu date se sar (diferența ar fi din lipsa datelor)."""
    cols = [c for c in scores.columns if c.startswith("c_")]
    ok = _comparable(scores)
    delta = scores["score"].diff()[ok]
    parts = scores[cols].diff()[ok].mul(np.sign(delta), axis=0).fillna(-np.inf)
    culprit = parts.idxmax(axis=1).str[2:] if len(parts) else pd.Series(dtype=object)
    return pd.DataFrame({"delta": delta, "culprit": culprit})


def stability(scores, market_returns):
    """Cifrele de stabilitate ale unei variante. `market_returns`: randamentul zilnic S&P 500 (fracție), pe dată."""
    ch = score_changes(scores)
    mkt = pd.Series(market_returns, dtype="float64").reindex(ch.index)
    jumps = {}
    for level in JUMP_LEVELS:
        hit = ch["delta"].abs() >= level - _EPS
        jumps[level] = {"n": int(hit.sum()), "calm": int((hit & (mkt.abs() < CALM_MARKET)).sum()),
                        "calm_unknown": int((hit & mkt.isna()).sum()),
                        "culprits": {k: int(v) for k, v in ch.loc[hit, "culprit"].value_counts().sort_index().items()}}
    labels = scores["label"].dropna()
    lab = labels.tolist()
    changes = [i for i in range(1, len(lab)) if lab[i] != lab[i - 1]]
    reversed_ = sum(1 for i in changes if lab[i - 1] in lab[i + 1:i + 1 + REVERSAL_SESSIONS])
    return {"n_days": len(lab), "n_changes": len(ch), "jumps": jumps,
            "coverage_changes": max(len(scores) - 1, 0) - len(ch),
            "mean_abs": float(ch["delta"].abs().mean()) if len(ch) else None,
            "score_std": float(scores["score"].std()) if len(lab) > 1 else None,
            "label_changes": len(changes), "label_reversed": reversed_,
            "label_share": {k: 100.0 * lab.count(k) / len(lab) if lab else None for k in LABELS}}


def label_differences(reference, other):
    """(zile cu etichetă diferită, zile cu etichetă în ambele)."""
    both = pd.concat([reference["label"].rename("a"), other["label"].rename("b")], axis=1).dropna()
    return int((both["a"] != both["b"]).sum()), len(both)
