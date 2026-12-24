"""Cât sare scorul macro din „4. Piață Globală” și din cauza cărui pilon. Se rulează local (Yahoo blochează cloudul).

Exemplu (din rădăcina repo-ului):
    python -m tools.macro_salturi --out "<folder în afara repo-ului>"

Ce face:
  1. Descarcă din Yahoo ~5 ani (plus 6 luni de pornire): HYG, IEF, SPY, UUP, ^VIX, ^TNX, ^IRX și 11 ETF-uri sectoriale.
  2. Reface pilonii la fiecare închidere DOAR din datele de până atunci, cu funcțiile din `analytics/macro.py`.
  3. Compară regulile din aplicație cu cele vechi, în trepte (`analytics/macro_stability.py`), și cu alte intervale la sectoare.
  4. Scrie macro_salturi_zilnic.csv și macro_salturi_raport.txt în --out. Aplicația nu e atinsă.
"""
import argparse
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics import macro as m  # noqa: E402
from analytics import macro_stability as ms  # noqa: E402
from analytics.us_sessions import is_session, last_closed_session  # noqa: E402
from data.helpers import format_ro, now_ro, score_ro  # noqa: E402
from tools.backtest_scor import download  # noqa: E402

# Copia hărții din app.py (care nu se poate importa fără să pornească aplicația); egalitatea o verifică un test.
SECTOR_ETFS = {
    'XLK': 'Tehnologie', 'XLF': 'Financiar', 'XLE': 'Energie',
    'XLV': 'Sănătate', 'XLY': 'Consum Discreționar',
    'XLP': 'Consum de Bază', 'XLI': 'Industrial',
    'XLU': 'Utilități', 'XLB': 'Materiale',
    'XLRE': 'Imobiliare', 'XLC': 'Comunicații'
}
ADJUSTED = ["HYG", "IEF", "SPY", "UUP", *SECTOR_ETFS]
QUOTED = ["^VIX", "^TNX", "^IRX"]
WARMUP = pd.DateOffset(months=6)            # SMA 50, corelația pe 3 luni, randamentul pe o lună
CACHE = ROOT / "tools" / "cache" / "macro_salturi"
CSV_NAME, REPORT_NAME = "macro_salturi_zilnic.csv", "macro_salturi_raport.txt"


def load(start, last, refresh=False):
    """(ajustate, cotații, simboluri fără date). Cache-ul din `download` e pe simbol: intervalul stă în numele folderului."""
    end = (last + timedelta(days=1)).isoformat()            # `end` e exclusiv la Yahoo: fără ședința în curs
    folder = CACHE / f"{start}_{last.isoformat()}"
    adj, raw, failed = {}, {}, []
    for sym in ADJUSTED + QUOTED:
        d = download(sym, start, end, refresh, cache_dir=folder)
        column = "adj" if sym in ADJUSTED else "raw"
        if d.empty or d[column].dropna().empty:
            failed.append(sym)
            continue
        (adj if sym in ADJUSTED else raw)[sym] = d[column].dropna()
    if failed:
        return None, None, failed
    both = pd.concat([pd.DataFrame(adj), pd.DataFrame(raw)], axis=1).sort_index()
    return both[ADJUSTED], both[QUOTED], []


def _table(header, rows):
    """Tabel text: prima coloană la stânga, restul la dreapta."""
    lines = [[str(c) for c in r] for r in [header, *rows]]
    width = [max(len(r[i]) for r in lines) for i in range(len(header))]
    return ["  ".join(c.ljust(width[i]) if i == 0 else c.rjust(width[i]) for i, c in enumerate(r)).rstrip() for r in lines]


def _n(value, decimals=1, suffix=""):
    return "N/A" if value is None or value != value else format_ro(value, decimals, suffix)


def _day(d):
    return f"{d:%d.%m.%Y}"


def coverage(closes, sessions):
    """({simbol: ședințe fără închidere}, {simbol: ultima dată} pentru seriile oprite înainte de ultima ședință)."""
    gaps = closes.reindex(sessions).isna().sum()
    ends = {s: closes[s].last_valid_index() for s in closes.columns}
    return {s: int(n) for s, n in gaps.items() if n}, {s: d for s, d in ends.items() if d < sessions[-1]}


def report(pillars, scores, spy, widths, holes, gaps, late):
    """Textul raportului, din tabelele deja calculate."""
    stats = {k: ms.stability(s, spy) for k, s in scores.items()}
    now = scores["acum"]
    out = [f"STABILITATEA SCORULUI MACRO, {_day(pillars.index[0])} – {_day(pillars.index[-1])}, {len(pillars)} ședințe",
           "", "LIMITE",
           "- Sentimentul știrilor nu are istoric: scorul de aici stă pe 90 din 100 de puncte de pondere. O treaptă cântărește",
           "  de 1,11 ori mai mult decât în aplicație (sectoare 100 → 50: 8,33 puncte aici, 7,5 în aplicație).",
           "- Se compară închideri zilnice; salturile din cursul zilei nu se văd.",
           "- Se măsoară stabilitatea, nu puterea de predicție. Scorul rămâne netestat, cu oricare dintre reguli.",
           "- Un pilon mai puțin sensibil sare mai puțin și când spune mai puțin: se citește și „abatere scor”.",
           "", "VARIANTE",
           f"- acum: credit, sectoare (±{m.SECTOR_GAP_BAND * 100:g} pp) și curbă liniare, din 24.12.2026",
           "- vechi: aceiași trei piloni în trepte de 50 de puncte",
           "- credit, curba, sectoare_Npp: regulile vechi, cu un singur pilon liniar (sectoare: capete la ±N pp)",
           "- toate_Npp: regulile de acum, cu capetele sectoarelor la ±N pp", "",
           "1. SALTURI de la o ședință la alta („linișt.” = din ele, cu S&P 500, prin SPY, mișcat sub 0,5% în ziua aceea)"]
    rows = []
    for k, s in stats.items():
        row = [k]
        for level in ms.JUMP_LEVELS:
            row += [s["jumps"][level]["n"], s["jumps"][level]["calm"]]
        rows.append(row + [_n(s["mean_abs"], 2), _n(s["score_std"])])
    out += _table(["variantă", "≥5", "linișt.", "≥7,5", "linișt.", "≥10", "linișt.", "medie |Δ|", "abatere scor"], rows)
    out += ["", "2. PILONUL VINOVAT la salturile ≥ 5 (cea mai mare contribuție în sensul saltului)"]
    out += _table(["variantă", *ms.PILLARS],
                  [[k, *[s["jumps"][5.0]["culprits"].get(p, 0) for p in ms.PILLARS]] for k, s in stats.items()])
    out += ["", f"3. ETICHETA („întoarse” = schimbări anulate în cel mult {ms.REVERSAL_SESSIONS} ședințe; "
            "„diferă” = zile cu altă etichetă decât „acum”)"]
    rows = []
    for k, s in stats.items():
        diff, total = ms.label_differences(now, scores[k])
        rows.append([k, s["label_changes"], s["label_reversed"], *[_n(s["label_share"][x], 1, "%") for x in ms.LABELS],
                     f"{diff} din {total}"])
    out += _table(["variantă", "schimbări", "întoarse", *ms.LABELS, "diferă"], rows)

    gap = pillars["v_sectoare"].dropna() * 100
    q = gap.quantile([.05, .25, .5, .75, .95])
    out += ["", "4. ALEGEREA INTERVALULUI LA SECTOARE (ciclice − defensive pe o lună, în pp)",
            "Percentilele 5 / 25 / 50 / 75 / 95: " + " / ".join(_n(v) for v in q)]
    rows = [["vechi"] + [_n(100 * (pillars["sectoare_v"] == x).sum() / pillars["sectoare_v"].count(), 1, "%") for x in (0, 100)]
            + [_n(pillars["sectoare_v"].std())]]
    for w in widths:
        col = pillars[ms._width_key(w)].dropna()
        rows.append([f"±{w * 100:g} pp"] + [_n(100 * (col == x).sum() / len(col), 1, "%") if len(col) else "N/A"
                                            for x in (0, 100)] + [_n(col.std())])
    out += _table(["interval", "zile la 0", "zile la 100", "abatere pilon"], rows)

    ch = ms.score_changes(now)
    top = ch.reindex(ch["delta"].abs().sort_values(ascending=False, kind="stable").index[:10])
    other = ms.score_changes(scores["vechi"])["delta"]
    out += ["", "5. CELE MAI MARI 10 SALTURI de acum și aceeași zi cu regulile vechi"]
    out += _table(["ziua", "Δ acum", "vinovat", "S&P 500", "Δ vechi"],
                  [[_day(d), _n(r["delta"]), r["culprit"], _n(spy.get(d, float("nan")) * 100, 2, "%"),
                    _n(other.get(d))] for d, r in top.iterrows()])

    out += ["", "6. CONTROL: ultimele 5 închideri cu regulile de acum (de comparat cu pagina, fără sentiment)"]
    rows = []
    for d, p in pillars.iloc[-5:].iterrows():
        rows.append([_day(d), *[_n(p[k], 0) for k in ms.PILLARS], score_ro(now.at[d, "score"]), now.at[d, "label"] or "N/A",
                     _n(p["v_credit"] * 100, 2, "%"), _n(p["v_vix"], 2), _n(p["v_dolar"], 2), _n(p["v_curba"], 2)])
    out += _table(["ziua", *ms.PILLARS, "scor", "etichetă", "HYG/IEF", "VIX", "corelație", "10A−3L"], rows)
    out += [f"{_day(d)} primele 3 sectoare: {p['top3']}" for d, p in pillars.iloc[-5:].iterrows()]

    out += ["", "7. DATE"]
    out.append("Ședințe NYSE fără SPY în Yahoo (sau închideri neprogramate): "
               + (", ".join(_day(d) for d in holes) if holes else "niciuna"))
    if late:
        out.append(f"ATENȚIE, serii oprite înainte de {_day(pillars.index[-1])}: "
                   + ", ".join(f"{s} ({_day(d)})" for s, d in late.items()) + ". Ultimele zile folosesc valori vechi.")
    out.append("Ședințe fără închidere, pe simbol: " + (", ".join(f"{s} {n}" for s, n in gaps.items()) if gaps else "niciuna")
               + " (la ^TNX și ^IRX sunt normale zilele în care piața obligațiunilor e închisă)")
    missing = {k: int(pillars[k].isna().sum()) for k in ms.PILLARS}
    out.append("Zile fără pilon: " + ", ".join(f"{k} {v}" for k, v in missing.items()))
    out.append(f"Perechi de zile sărite (altă listă de piloni cu date): {stats['acum']['coverage_changes']}")
    unknown = stats["acum"]["jumps"][5.0]["calm_unknown"]
    if unknown:
        out.append(f"Salturi ≥ 5 fără randament S&P 500 în ziua aceea: {unknown} (nu sunt socotite liniștite)")
    return "\n".join(out) + "\n"


def _widths(text):
    values = sorted({float(x.replace(",", ".")) / 100 for x in text})
    if not values or values[0] <= 0:
        raise ValueError
    return tuple(values)


def main(argv=None, now=None):
    ap = argparse.ArgumentParser(description="Salturile scorului macro: regulile din aplicație față de cele vechi.")
    ap.add_argument("--out", required=True, help="folderul în care se scriu CSV-ul și raportul")
    ap.add_argument("--ani", type=int, default=5)
    ap.add_argument("--intervale", nargs="+", default=["2", "3", "4", "6"], help="± pp, capetele pilonului sectoarelor")
    ap.add_argument("--reincarca", action="store_true", help="ignoră cache-ul local și descarcă din nou")
    args = ap.parse_args(argv)
    try:
        widths = _widths(args.intervale)
    except ValueError:
        ap.error("--intervale cere numere pozitive, în puncte procentuale")
    if args.ani < 1:
        ap.error("--ani cere cel puțin 1")

    last = last_closed_session(now or now_ro())
    first = pd.Timestamp(last) - pd.DateOffset(years=args.ani)
    print(f"Descarc {len(ADJUSTED) + len(QUOTED)} simboluri, până la închiderea din {_day(last)}…", flush=True)
    adj, raw, failed = load((first - WARMUP).date().isoformat(), last, args.reincarca)
    if failed:
        print("OPRIT, fără date de la Yahoo: " + ", ".join(failed) + ". Fără ele scorul ar avea altă compoziție. Rulează din nou.")
        return 1

    spy = adj["SPY"].dropna()
    sessions = spy.index[spy.index >= first]
    expected = [d for d in pd.bdate_range(first, pd.Timestamp(last)) if is_session(d.date())]
    holes = [d for d in expected if d not in sessions]
    print(f"Calculez pilonii pe {len(sessions)} ședințe…", flush=True)
    pillars = ms.pillar_table(adj, raw, sessions, SECTOR_ETFS, widths)
    scores = {k: ms.score_table(pillars, mapping) for k, mapping in ms.variants(widths).items()}
    returns = spy.pct_change(fill_method=None)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    daily = pillars.copy()
    daily["spy_randament"] = returns.reindex(sessions)
    for k, s in scores.items():
        daily[f"scor_{k}"], daily[f"eticheta_{k}"] = s["score"], s["label"]
    daily.index.name = "data"
    daily.to_csv(out / CSV_NAME)
    text = report(pillars, scores, returns, widths, holes, *coverage(pd.concat([adj, raw], axis=1), sessions))
    (out / REPORT_NAME).write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Scris: {out / CSV_NAME}\nScris: {out / REPORT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
