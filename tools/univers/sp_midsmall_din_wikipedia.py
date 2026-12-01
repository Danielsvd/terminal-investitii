"""Universul variantei A: membrii de azi ai S&P 400 (MidCap) și S&P 600 (SmallCap), din listele publice de pe
Wikipedia. Rulat pe MacBook, o dată, înainte de testul A (din cloud Wikipedia nu e accesibil).

    python -m tools.univers.sp_midsmall_din_wikipedia

Scrie `tools/cache/univers/sp400_600_azi.csv` (nu se publică în repo; data extragerii e în antet). Lista e cea de
azi, deci testul are survivorship bias: lipsesc companiile ieșite din indici între 2012 și azi.
"""
import sys
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.backtest_sec import parse_constituent_tables  # noqa: E402

SOURCES = {"S&P 400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
           "S&P 600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"}
OUT = ROOT / "tools" / "cache" / "univers" / "sp400_600_azi.csv"
UA = {"User-Agent": "Terminal Investitii (uz personal; test istoric)"}


def main():
    frames = []
    for name, url in SOURCES.items():
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        df = parse_constituent_tables(pd.read_html(StringIO(r.text), flavor="lxml"), name)
        print(f"{name}: {len(df)} simboluri ({url})")
        frames.append(df)
    allm = pd.concat(frames, ignore_index=True)
    dup = allm[allm.duplicated("simbol", keep=False)]
    if not dup.empty:
        print(f"ATENȚIE: {dup['simbol'].nunique()} simboluri în ambele liste (se păstrează o dată): "
              f"{', '.join(sorted(dup['simbol'].unique())[:10])}")
    allm = allm.drop_duplicates("simbol")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Sursa: Wikipedia, {SOURCES['S&P 400']} și {SOURCES['S&P 600']}; extras la {date.today()}\n"
              "# Membrii de AZI (survivorship bias). Generat de tools/univers/sp_midsmall_din_wikipedia.py\n")
    OUT.write_text(header + allm.to_csv(index=False), encoding="utf-8")
    print(f"Scris {OUT}: {len(allm)} simboluri")
    return 0


if __name__ == "__main__":
    sys.exit(main())
