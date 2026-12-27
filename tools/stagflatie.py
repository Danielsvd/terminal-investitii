"""P5: de câte ori s-ar fi aprins alerta de stagflație din 1960 încoace, după regulile de azi și după variante comune.
Se rulează local (FRED nu e accesibil din mediul cloud). Aplicația nu e atinsă.

PE MAC, din rădăcina repo-ului:
    .venv/bin/python -m tools.stagflatie --out "$HOME/Documente Pyton/Aplicatie Financiara/data/stagflatie"

Ce face: citește din FRED CPIAUCSL, PCEPILFE, UNRATE și USREC, aplică regulile din analytics/stagflation.py la fiecare
lună și scrie stagflatie_lunar.csv și stagflatie_raport.txt în --out.

Limite: datele sunt cele revizuite azi, nu cele publicate atunci; pagina poate combina luni diferite (CPI apare înaintea
Core PCE), aici fiecare lună e comparată cu ea însăși. Se numără aprinderile, nu ce au făcut piețele după.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics import stagflation as sf  # noqa: E402
from data import fred_api  # noqa: E402
from data.helpers import format_ro  # noqa: E402

START = "1959-01-01"
CSV_NAME, REPORT_NAME = "stagflatie_lunar.csv", "stagflatie_raport.txt"
_f = lambda v, d=1: "N/A" if pd.isna(v) else format_ro(v, d)


def report(m, sig):
    lines = ["ALERTA DE STAGFLAȚIE: DE CÂTE ORI S-AR FI APRINS", ""]
    lines.append(f"Date FRED (revizuite) {sig.index[0]} – {sig.index[-1]}. „core3_somaj0.3” = Core PCE pe 12 luni ≥ 3% și media "
                 "șomajului pe 3 luni cu ≥ 0,3 pp peste minimul din ultimele 12 luni.")
    head = f"{'regula':<20}{'luni':>6}{'aprinse':>9}{'%':>7}{'episoade':>10}{'de 1 lună':>11}{'maxim':>7}{'în recesiune':>14}"
    for name, start, end in sf.PERIODS + (("TOT", "1960-01", None),):
        part, rec = sf.in_period(sig, start, end), sf.in_period(m["recesiune"], start, end)
        lines += ["", f"== {name}: {int((rec == 1).sum())} luni de recesiune", head]
        for rule in sig.columns:
            s = sf.summary(part[rule], rec)
            lines.append(f"{rule:<20}{s['luni']:>6}{s['aprinse']:>9}{_f(s['pct']):>7}{s['episoade']:>10}{s['de_o_luna']:>11}"
                         f"{s['maxim']:>7}{s['in_recesiune']:>14}")
    both = sig[["sinteza", "barometru"]].loc[pd.Period("1960-01", "M"):].dropna()
    lines += ["", f"Sinteza și barometrul de acord: {int((both['sinteza'] == both['barometru']).sum())} din {len(both)} luni; "
                  f"aprinse amândouă: {int((both.sum(axis=1) == 2).sum())}; doar una: {int((both.sum(axis=1) == 1).sum())}."]
    lines += ["", "Episoadele din 1983 încoace:"]
    for rule in sig.columns:
        eps = sf.episodes(sf.in_period(sig[rule], "1983-01", None))
        shown = ", ".join(f"{a}" if n == 1 else f"{a}…{b}" for a, b, n in eps[-12:])
        lines.append(f"  {rule}: {len(eps)}" + (f"; ultimele {min(12, len(eps))}: {shown}" if eps else ""))
    lines += ["", "Ultimele 6 luni:"]
    cols = ["cpi_luna", "core_pce_luna", "core_pce_12l", "somaj", "somaj_luna", "somaj_urcare"]
    for month, r in m.tail(6).iterrows():
        on = [c for c in sig.columns if sig.at[month, c] == 1]
        lines.append(f"  {month}: " + ", ".join(f"{c} {_f(r[c], 2)}" for c in cols) + f" | aprinse: {', '.join(on) or 'niciuna'}")
    gaps = [f"{c}: {', '.join(map(str, m.index[m[c].isna() & (m.index >= pd.Period('1961-01', 'M'))]))}" for c in ("cpi_luna", "core_pce_luna", "somaj")
            if m.loc[m.index >= pd.Period("1961-01", "M"), c].isna().any()]
    lines += ["", "Luni fără date (sărite, nu socotite stinse): " + ("; ".join(gaps) or "niciuna")]
    return "\n".join(lines) + "\n"


def main(argv=None, today=None):
    ap = argparse.ArgumentParser(description="De câte ori s-ar fi aprins alerta de stagflație.")
    ap.add_argument("--out", required=True, help="folderul în care se scriu CSV-ul și raportul")
    args = ap.parse_args(argv)
    key = fred_api.key_from_env_or_secrets(ROOT / ".streamlit" / "secrets.toml")
    data = {}
    for code in sf.CODES:
        try:
            data[code] = fred_api.fetch_series(code, START, today or pd.Timestamp.today(), key)
        except fred_api.FredApiError as exc:      # mesajul nu conține cheia
            print(f"OPRIT: {exc}")
            return 1
        if data[code].empty:
            print(f"OPRIT: FRED {code} fără date")
            return 1
    m = sf.measures(data)
    sig = sf.signals(m)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([m, sig], axis=1)
    table.index.name = "luna"
    table.to_csv(out / CSV_NAME)
    text = report(m, sig)
    (out / REPORT_NAME).write_text(text, encoding="utf-8")
    print(text)
    print(f"Scris: {out / CSV_NAME}\nScris: {out / REPORT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
