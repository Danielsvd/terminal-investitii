"""Frecvențele istorice ale scenariilor: ce a făcut S&P 500 la 6 luni după zile asemănătoare cu cea de azi. Pe Mac.

PE MAC, din rădăcina repo-ului:
    .venv/bin/python -m tools.scenarii_istoric --out "$HOME/Documente Pyton/Aplicatie Financiara/data/scenarii"

Metoda și limitele: `analytics/scenario_history.py`. Citește ^GSPC și ^VIX din Yahoo și BAA10Y din FRED; scrie
scenarii_raport.txt și scenarii_zile.csv în --out. Aplicația, foile Google și instantaneele nu se ating.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics import scenario_history as sh  # noqa: E402
from data import fred_api  # noqa: E402
from data.helpers import format_ro, require_closes  # noqa: E402

START = "1989-01-01"          # un an înaintea lui VIX (02.01.1990), pentru SMA 200 și variația creditului
SYMBOLS = ("^GSPC", "^VIX")
pct = lambda x, d=0: "N/A" if pd.isna(x) else format_ro(x * 100, d, "%")


def report(table, last, test, sk):
    lines = ["SCENARII LA 6 LUNI: CE A FĂCUT S&P 500 DUPĂ ZILE ASEMĂNĂTOARE", "",
             f"Zile cu fereastra încheiată: {table.index[0]:%d.%m.%Y} – {table.index[-1]:%d.%m.%Y}. Preț fără dividende.",
             "Nefavorabil: sub −5%. De bază: între −5% și +10%. Favorabil: peste +10%.",
             "Semne: trend slab (cel mult 1 din 3), VIX cel puțin 20, spread-ul Baa − 10 ani mai mare decât acum 3 luni.", "",
             f"{'grupa':<14}{'zile':>7}{'ferestre':>10}{'median':>9}   nefavorabil      de bază          favorabil"]
    for r in sh.frequency_table(table):
        cells = [f"{pct(p):>4} ({pct(a)}–{pct(b)})" for p, a, b in zip(r["p"], r["jos"], r["sus"])]
        lines.append(f"{r['grupa']:<14}{r['zile']:>7}{r['ferestre']:>10}{pct(r['median'], 1):>9}   " + "".join(f"{c:<17}" for c in cells)
                     + ("" if r["ferestre"] >= sh.MIN_WINDOWS else " sub 20 de ferestre: fără procente în pagină"))
    lines += ["În paranteză: intervalul 5–95% (bootstrap). „Ferestre” = perioade de 6 luni care nu se suprapun.", ""]
    if last:
        on = [n for n, k in (("trend slab", "trend_slab"), ("VIX peste 20", "vix"), ("credit în lărgire", "credit")) if last[k] == 1]
        lines.append(f"Ultima zi, {last['data']:%d.%m.%Y}: {last['grupa']} ({', '.join(on) or 'niciunul aprins'}).")
    lines += ["", f"VERIFICAREA PE DATE NEVĂZUTE (lunar, din {sh.FIRST_TEST[:4]})"]
    if sk is not None:
        lines.append(f"Câștig față de procentele obișnuite: {pct(sk['castig'], 1)} (interval 5–95%: {pct(sk['jos'], 1)} … "
                     f"{pct(sk['sus'], 1)}), pe {sk['luni']} luni. Peste 0 = grupa ajută.")
        for g, part in test.groupby("grupa"):
            lines.append(f"  {g}: {len(part)} luni, câștig {pct(1 - part['brier_grupa'].sum() / part['brier_toate'].sum(), 1)}")
    lines += [sh.conclusion(sk), "",
              "Limite: doar S&P 500, din 1990; nu include dividendele; un șoc fără precedent nu e în istoric; procentul descrie "
              "indicele, nu textul scenariului scris de model."]
    return "\n".join(lines) + "\n"


def main(argv=None, today=None):
    ap = argparse.ArgumentParser(description="Frecvențele istorice ale scenariilor la 6 luni.")
    ap.add_argument("--out", required=True, help="folderul în care se scriu raportul și tabelul")
    args = ap.parse_args(argv)
    try:
        data = yf.download(list(SYMBOLS), start=START, progress=False, auto_adjust=False)
        closes = require_closes(data, list(SYMBOLS), needed=SYMBOLS, what="scenarii")
        key = fred_api.key_from_env_or_secrets(ROOT / ".streamlit" / "secrets.toml")
        credit = fred_api.fetch_series("BAA10Y", START, today or pd.Timestamp.today(), key)
    except (ValueError, fred_api.FredApiError) as exc:       # mesajele nu conțin cheia
        print(f"OPRIT: {exc}")
        return 1
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    credit.index = pd.to_datetime(credit.index)
    if credit.empty:
        print("OPRIT: FRED BAA10Y fără date")
        return 1
    table, last = sh.build(closes["^GSPC"], closes["^VIX"], credit)
    if table.empty:
        print("OPRIT: nicio zi cu toate datele")
        return 1
    test = sh.walk_forward(table)
    text = report(table, last, test, sh.skill(test))
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "scenarii_zile.csv", index_label="data")
    (out / "scenarii_raport.txt").write_text(text, encoding="utf-8")
    print(text + f"\nScris: {out / 'scenarii_raport.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
