"""Stabilitatea scorului macro din „4. Piață Globală”: cât sare de la o zi la alta și din cauza cărui pilon.
Pur (fără `st.*`, fără rețea). Folosit doar de `tools/macro_salturi.py`; aplicația NU importă acest modul.

Compară regulile din aplicație (`analytics/macro.py`, liniare din 24.12.2026) cu regulile vechi, în trepte, păstrate
aici doar pentru comparație. Se măsoară numai stabilitatea, nu puterea de predicție. Sentimentul nu are istoric, deci
scorul istoric stă pe 90 din 100 de puncte de pondere, iar o mișcare a unui pilon cântărește aici de 100/90 ori mai
mult decât în aplicație (sectoare 50 de puncte: 8,33 aici, 7,5 în aplicație).
"""
import numpy as np
import pandas as pd

from analytics import macro as m
from analytics.risk import common_day_correlation

PILLARS = ("credit", "vix", "dolar", "sectoare", "curba")     # fără sentiment: nu are istoric
JUMP_LEVELS = (5.0, 7.5, 10.0)  # puncte de scor, de la o ședință la următoarea
CALM_MARKET = 0.005             # |S&P 500| sub 0,5% în ziua saltului
REVERSAL_SESSIONS = 3
LABELS = ("FAVORABIL", "MIXT", "DEFAVORABIL")
QUOTE_SESSIONS = 10             # aplicația cere „10d” la ^VIX, ^TNX, ^IRX
_EPS = 1e-9                     # 5,00 calculat ca 4,9999999999 rămâne 5,00


# --- Regulile vechi, în trepte (în aplicație până la 24.12.2026) --------------------------------------------------

def old_pillar_credit(ratio):
    """HYG/IEF față de SMA 50: > +1% = 100, < −1% = 0, între = 50."""
    base = m.pillar_credit(ratio)
    if base["score"] is None:
        return base
    dev = base["value"]
    return m._pillar(100.0 if dev > m.CREDIT_BAND else 0.0 if dev < -m.CREDIT_BAND else 50.0, dev, base["detail"])


def old_pillar_curve(spread):
    """10A − 3L: < 0 = 0; 0–0,5 pp = 50; ≥ 0,5 pp = 100."""
    base = m.pillar_curve(spread)
    if base["score"] is None:
        return base
    v = base["value"]
    return m._pillar(0.0 if v < 0 else 50.0 if v < m.CURVE_FULL_PP else 100.0, v, base["detail"])


def old_pillar_sectors(month_returns):
    """Primele 3 sectoare pe o lună: ≥ 2 ciclice = 100; altfel un defensiv = 0; altfel 50. `value` = primele 3."""
    clean = {k: m._finite(v) for k, v in (month_returns or {}).items()}
    clean = {k: v for k, v in clean.items() if v is not None}
    if len(clean) < 6:
        return m._pillar(None, None, "sub 6 sectoare cu randament pe o lună")
    top = [k for k, _ in sorted(clean.items(), key=lambda kv: kv[1], reverse=True)[:3]]
    cyc = sum(k in m.SECTOR_CYCLICAL for k in top)
    score = 100.0 if cyc >= 2 else 0.0 if any(k in m.SECTOR_DEFENSIVE for k in top) else 50.0
    return m._pillar(score, top, "primele 3 pe o lună: " + ", ".join(top))


def _width_key(width):
    return f"sectoare_{width * 100:g}pp"


def variants(widths):
    """{variantă: {pilon: coloana din `pillar_table`}}: „acum” = regulile din aplicație; „vechi” = cele în trepte;
    credit / curba / sectoare_Npp = „vechi” cu un singur pilon liniar; toate_Npp = „acum” cu alt interval la sectoare."""
    now = {k: k for k in PILLARS}
    old = {**now, "credit": "credit_v", "curba": "curba_v", "sectoare": "sectoare_v"}
    out = {"acum": now, "vechi": old, "credit": {**old, "credit": "credit"}, "curba": {**old, "curba": "curba"}}
    for w in widths:
        out[_width_key(w)] = {**old, "sectoare": _width_key(w)}
    for w in widths:
        out[_width_key(w).replace("sectoare", "toate")] = {**now, "sectoare": _width_key(w)}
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
         "credit_v": old_pillar_credit(ratio), "curba_v": old_pillar_curve(spread), "sectoare_v": old_pillar_sectors(rets)}
    p.update({_width_key(w): m.pillar_sectors(rets, w) for w in widths})
    row = {k: v["score"] for k, v in p.items()}
    row.update({"v_credit": p["credit"]["value"], "v_vix": p["vix"]["value"], "v_dolar": p["dolar"]["value"],
                "v_curba": spread, "v_sectoare": m.sector_gap(rets)})
    return row, ", ".join(p["sectoare_v"]["value"] or [])


def pillar_table(adj, raw, sessions, sector_names, widths):
    """Scorurile pilonilor (regulile din aplicație, cele vechi și alte intervale la sectoare) la fiecare ședință, doar din datele de până atunci.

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
