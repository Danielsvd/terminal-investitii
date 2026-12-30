"""Ce a făcut S&P 500 în următoarele 6 luni după zile asemănătoare cu cea de azi: frecvențe istorice pentru scenarii.
Pur. Metoda aprobată de Daniel, 30.12.2026 (`claude/propunere_llm_analiza_verdict_2026-12-30.md`).

Starea unei zile = câte semne de slăbiciune sunt aprinse din trei, fiecare cunoscut la închiderea acelei zile:
- trendul slab: cel mult 1 din 3 (închidere > SMA 50, închidere > SMA 200, SMA 50 > SMA 200), ca pe pagină;
- VIX ≥ 20 (banda „tensiune” a paginii);
- spread-ul Baa − 10 ani mai mare decât acum 3 luni. HY are în FRED doar ~3 ani, de aceea proxy-ul Moody's.
Grupele: 0, 1, 2–3 semne. Nu s-au căutat praguri: sunt cele de pe pagină, iar numărul grupelor e mic ca fiecare să
aibă destule ferestre.

Rezultatul: randamentul de preț (fără dividende) până la ultima închidere de la sau înainte de aceeași zi peste 6 luni:
nefavorabil < −5%, favorabil > +10%, altfel de bază.

Zilele vecine au aproape aceeași fereastră de 6 luni, deci numărul de zile nu e mărimea eșantionului. Se raportează
ferestrele care nu se suprapun și un interval din bootstrap pe blocuri. Verificarea pe date nevăzute: la fiecare sfârșit
de lună se folosesc doar ferestrele deja încheiate, iar frecvențele grupei se compară cu frecvențele tuturor zilelor
(scorul Brier). Fără câștig față de ele, grupa nu spune nimic în plus.
"""
import numpy as np
import pandas as pd

HORIZON_MONTHS = 6
LOW, HIGH = -0.05, 0.10
OUTCOMES = ("nefavorabil", "de bază", "favorabil")
GROUPS = ("0 semne", "1 semn", "2–3 semne")
VIX_TENSION = 20.0
CREDIT_MONTHS = 3
MAX_STALE_DAYS = 10          # un capăt de fereastră poate fi cu cel mult 10 zile mai vechi (sărbători, weekend)
MIN_WINDOWS = 20             # sub atâtea ferestre independente nu se afișează procente
BLOCK_DAYS, BOOTSTRAPS = 126, 2000
FIRST_TEST = "2000-01-01"


# Rezultatul măsurat de Daniel pe Mac, 30.12.2026 (tools/scenarii_istoric.py; zile 02.01.1990 – 30.06.2026):
# grupa → (ferestre, ((procent, jos, sus) pentru nefavorabil, de bază, favorabil)). Pe date nevăzute (318 luni, din
# 2000) grupele au bătut procentele obișnuite cu 6,3% la scorul Brier (interval 1,9 … 10,8%). Se remăsoară anual.
USUAL = "toate zilele"
FREQUENCIES = {
    USUAL: (73, ((15, 10, 20), (56, 50, 62), (29, 24, 35))),
    "0 semne": (55, ((8, 4, 12), (70, 64, 77), (22, 15, 28))),
    "1 semn": (59, ((11, 6, 16), (60, 52, 69), (29, 20, 38))),
    "2–3 semne": (49, ((28, 17, 38), (32, 26, 39), (40, 30, 51))),
}
RANGES = {"nefavorabil": "S&P 500 sub −5%", "de bază": "S&P 500 între −5% și +10%", "favorabil": "S&P 500 peste +10%"}


def current_state(spx, vix, credit):
    """Starea ultimei zile cu toate cele trei semne: {"data", "grupa", "aprinse"} sau None."""
    if any(s is None or len(s) == 0 for s in (spx, vix, credit)):
        return None
    c = spx.dropna().sort_index()
    s = signs(c[c.index >= c.index[-1] - pd.DateOffset(years=2)], vix, credit)
    s = s[s["semne"].notna()]
    if s.empty:
        return None
    row = s.iloc[-1]
    names = (("trend slab", "trend_slab"), (f"VIX cel puțin {VIX_TENSION:.0f}", "vix"), ("spread de credit în lărgire pe 3 luni", "credit"))
    return {"data": s.index[-1], "grupa": group_of(row["semne"]), "aprinse": [n for n, k in names if row[k] == 1]}


def chance_facts(state):
    """`{eticheta: text}` pentru pagină și pentru model: șansele istorice ale grupei de azi, lângă cele obișnuite."""
    if not state:
        return {}
    windows, group = FREQUENCIES[state["grupa"]]
    usual = FREQUENCIES[USUAL][1]
    out = {"Starea de azi": f"{state['grupa']} de slăbiciune din 3 ({', '.join(state['aprinse']) or 'niciunul aprins'}), "
                            f"la {state['data']:%d.%m.%Y}",
           "Eșantion": f"{windows} perioade de 6 luni care nu se suprapun, din 1990; doar S&P 500, fără dividende"}
    for name, (p, lo, hi), (u, _, _) in zip(OUTCOMES, group, usual):
        out[name] = f"{RANGES[name]} după 6 luni: {p}% din cazuri (interval {lo}–{hi}%), față de {u}% în mod obișnuit"
    return out


def _asof(series, dates):
    """Ultima valoare de la sau înainte de fiecare dată; NaN dacă e mai veche de MAX_STALE_DAYS."""
    s = series.dropna().sort_index()
    pos = s.index.searchsorted(dates, side="right") - 1
    ok = pos >= 0
    out = np.full(len(dates), np.nan)
    age = np.array([(d - s.index[p]).days if g else 10 ** 6 for d, p, g in zip(dates, pos, ok)])
    good = ok & (age <= MAX_STALE_DAYS)
    out[good] = s.to_numpy(float)[pos[good]]
    return out


def signs(spx, vix, credit):
    """Tabel pe zilele S&P 500: `trend_slab`, `vix`, `credit` (0/1, NaN la lipsă) și `semne` (NaN dacă lipsește unul)."""
    c = spx.dropna().sort_index()
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    count = (c > s50).astype(float) + (c > s200) + (s50 > s200)
    out = pd.DataFrame(index=c.index)
    out["trend_slab"] = (count <= 1).astype(float).where(s200.notna())
    v = pd.Series(_asof(vix, c.index), index=c.index)
    out["vix"] = (v >= VIX_TENSION).astype(float).where(v.notna())
    now = pd.Series(_asof(credit, c.index), index=c.index)
    then = pd.Series(_asof(credit, c.index - pd.DateOffset(months=CREDIT_MONTHS)), index=c.index)
    out["credit"] = (now > then).astype(float).where(now.notna() & then.notna())
    out["semne"] = out.sum(axis=1, skipna=False)
    return out


def group_of(n):
    return None if n is None or pd.isna(n) else GROUPS[min(int(n), 2)]


def forward_returns(spx, months=HORIZON_MONTHS):
    """Randamentul peste `months` luni; NaN cât timp fereastra nu s-a încheiat."""
    c = spx.dropna().sort_index()
    ends = c.index + pd.DateOffset(months=months)
    end = pd.Series(_asof(c, ends), index=c.index).where(ends <= c.index[-1])
    return end / c - 1.0


def outcome_index(ret):
    """0 / 1 / 2 după OUTCOMES; NaN rămâne NaN."""
    r = pd.Series(ret, dtype="float64")
    return pd.Series(np.select([r < LOW, r > HIGH], [0.0, 2.0], 1.0), index=r.index).where(r.notna())


def build(spx, vix, credit):
    """Tabelul de lucru: grupa, randamentul și rezultatul fiecărei zile care le are pe toate, plus starea ultimei zile."""
    s = signs(spx, vix, credit)
    s["grupa"] = s["semne"].map(group_of)
    s["randament"] = forward_returns(spx)
    s["rezultat"] = outcome_index(s["randament"])
    known = s[s["grupa"].notna()]
    last = None if known.empty else {"data": known.index[-1], **known.iloc[-1][["trend_slab", "vix", "credit", "semne", "grupa"]]}
    return known.dropna(subset=["rezultat"]), last


def shares(outcomes):
    """Frecvențele celor trei rezultate; NaN pentru o serie goală."""
    o = np.asarray(outcomes, dtype=float)
    return np.array([np.mean(o == k) if len(o) else np.nan for k in range(3)])


def independent_windows(dates, months=HORIZON_MONTHS):
    """Câte ferestre de 6 luni care nu se suprapun încap, luate pe rând de la prima dată."""
    n, free = 0, None
    for d in dates:
        if free is None or d >= free:
            n, free = n + 1, d + pd.DateOffset(months=months)
    return n


def bootstrap_interval(table, group=None, n=BOOTSTRAPS, block=BLOCK_DAYS, seed=0):
    """Intervalul 5–95% al frecvențelor, cu blocuri circulare de `block` ședințe din toată istoria: (jos, sus)."""
    o = table["rezultat"].to_numpy(float)
    keep = np.ones(len(o), bool) if group is None else (table["grupa"] == group).to_numpy()
    size, rng, out = len(o), np.random.default_rng(seed), []
    blocks = int(np.ceil(size / block))
    for _ in range(n):
        idx = ((rng.integers(0, size, blocks)[:, None] + np.arange(block)) % size).ravel()[:size]
        sel = o[idx][keep[idx]]
        if len(sel):
            out.append(shares(sel))
    return (np.full(3, np.nan),) * 2 if not out else tuple(np.percentile(out, (5, 95), axis=0))


def frequency_table(table):
    """Rândurile raportului: toate zilele, apoi fiecare grupă."""
    rows = []
    for name in ("toate zilele",) + GROUPS:
        part = table if name == "toate zilele" else table[table["grupa"] == name]
        lo, hi = bootstrap_interval(table, None if name == "toate zilele" else name) if len(part) else (np.full(3, np.nan),) * 2
        rows.append({"grupa": name, "zile": len(part), "ferestre": independent_windows(part.index),
                     "median": float(part["randament"].median()) if len(part) else np.nan,
                     "p": shares(part["rezultat"]), "jos": lo, "sus": hi})
    return rows


def walk_forward(table, first=FIRST_TEST):
    """La fiecare sfârșit de lună din `first` încoace: scorul Brier al frecvențelor grupei și al tuturor zilelor, ambele
    calculate doar din ferestrele încheiate până atunci. O grupă cu sub 20 de ferestre independente e sărită."""
    dates = pd.Series(table.index, index=table.index)
    tests = dates[dates >= pd.Timestamp(first)].groupby(lambda d: (d.year, d.month)).max()
    rows = []
    for d in tests:
        past = table[table.index <= d - pd.DateOffset(months=HORIZON_MONTHS)]
        group = table.at[d, "grupa"]
        same = past[past["grupa"] == group]
        # pragul de 20 de ferestre ar cere zeci de ani: în test ajunge jumătate, altfel primii ani nu pot fi verificați
        if independent_windows(same.index) < MIN_WINDOWS // 2:
            continue
        real = np.eye(3)[int(table.at[d, "rezultat"])]
        rows.append({"data": d, "grupa": group, "brier_grupa": float(((shares(same["rezultat"]) - real) ** 2).sum()),
                     "brier_toate": float(((shares(past["rezultat"]) - real) ** 2).sum())})
    return pd.DataFrame(rows, columns=["data", "grupa", "brier_grupa", "brier_toate"])


def skill(test, n=BOOTSTRAPS, block=HORIZON_MONTHS, seed=0):
    """Câștigul față de frecvențele obișnuite: 1 − Brier(grupă) ÷ Brier(toate), cu intervalul 5–95% (blocuri de 6 luni).
    None sub 60 de luni de test. Peste 0 = grupa ajută."""
    if len(test) < 60:
        return None
    a, b = test["brier_grupa"].to_numpy(float), test["brier_toate"].to_numpy(float)
    rng, size, out = np.random.default_rng(seed), len(a), []
    blocks = int(np.ceil(size / block))
    for _ in range(n):
        idx = ((rng.integers(0, size, blocks)[:, None] + np.arange(block)) % size).ravel()[:size]
        out.append(1 - a[idx].sum() / b[idx].sum())
    lo, hi = np.percentile(out, (5, 95))
    return {"castig": float(1 - a.sum() / b.sum()), "jos": float(lo), "sus": float(hi), "luni": size}


def conclusion(sk):
    if sk is None:
        return "Prea puține luni pentru verificare: procentele grupei nu se folosesc."
    if sk["jos"] > 0:
        return "Grupa a bătut procentele obișnuite pe date nevăzute: procentele ei se pot afișa, cu intervalul lor."
    if sk["castig"] > 0:
        return ("Câștigul e pozitiv, dar nu se deosebește sigur de zero: procentele grupei se pot arăta doar ca istoric, "
                "lângă cele obișnuite, nu ca semnal.")
    return "Grupa NU a bătut procentele obișnuite: în pagină se pot arăta doar procentele tuturor zilelor."
