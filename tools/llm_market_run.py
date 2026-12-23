"""Interpretarea LLM a paginii Piață globală, rulată în afara aplicației (Etapa 6, Faza 3a). Pe Mac.

Folosește un instantaneu salvat (JSON, scris de aplicație în `LLM_SNAPSHOT_DIR` din Faza 3b) sau exemplul
**sintetic** de mai jos (`--exemplu`; valorile sunt inventate, doar pentru structură și mărime). Trimite datele
modelului din `LLM_URL` / `LLM_MODEL`, verifică răspunsul și tipărește timpii, răspunsul și verificarea.

Utilizare (din rădăcina repo-ului):
    python3 tools/llm_market_run.py --exemplu
    python3 tools/llm_market_run.py --exemplu --doar-prompt        # fără model: mărimea și textul promptului
    python3 tools/llm_market_run.py cale/fisier_salvat.json --salveaza rezultat.json

Fișierul poate fi un instantaneu simplu sau o înregistrare completă (pachet + răspuns); se recitește doar instantaneul.

Coduri de ieșire: 0 = verificare ✅; 1 = LLM neconfigurat; 2 = Ollama indisponibil sau model lipsă;
3 = cererea a eșuat (timeout, HTTP, JSON invalid); 4 = verificare ⚠️.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.llm_market import (  # noqa: E402
    DEFAULT_NUM_CTX, PROMPT_VERSION, SCHEMA, SYSTEM_PROMPT, build_record, build_user_prompt, snapshot_from_json,
    validate_answer,
)
from analytics.market_snapshot import PageSnapshot  # noqa: E402
from data.helpers import now_ro  # noqa: E402
from data.llm_client import LlmError, chat, load_config, ping  # noqa: E402


def example_snapshot():
    """Exemplu SINTETIC, cu structura paginii (secțiunile H2, numărul de rânduri, formatul afișat). Valorile sunt
    inventate și nu descriu piața reală."""
    s = PageSnapshot(date="18.12.2026")
    s.add_metrics("macro", "Scorul macro (verdict netestat)", {
        "Scor": "62,4", "Eticheta": "FAVORABIL", "Ponderi cu date": "100%"})
    s.add_table("piloni", "Pilonii verdictului", [
        {"Pilon": "Piața de credit (HYG/IEF)", "Pondere %": "30%", "Scor": "100", "Bază": "HYG/IEF +1,4% față de media pe 50 de ședințe"},
        {"Pilon": "Volatilitate (VIX)", "Pondere %": "20%", "Scor": "79", "Bază": "VIX 15,20"},
        {"Pilon": "Dolar vs acțiuni (corelație SPY/UUP)", "Pondere %": "15%", "Scor": "54", "Bază": "corelația −0,32"},
        {"Pilon": "Rotația sectorială (1 lună)", "Pondere %": "15%", "Scor": "50", "Bază": "XLK, XLU, XLF"},
        {"Pilon": "Curba randamentelor (10A − 3L)", "Pondere %": "10%", "Scor": "100", "Bază": "+0,59 pp"},
        {"Pilon": "Sentimentul știrilor", "Pondere %": "10%", "Scor": "50", "Bază": "FinBERT +0,04 pe 20 de titluri"},
    ], ["Pilon"], ["Pondere %", "Scor", "Bază"])
    s.add_metrics("azi", "VIX și Fear & Greed azi", {
        "VIX": "15,20", "VIX stare": "normal", "VIX data": "18.12.2026",
        "Fear & Greed": "58 / 100", "Fear & Greed eticheta": "greed",
        "Fear & Greed inchiderea precedenta": "55", "Fear & Greed acum o saptamana": "47"})
    s.add_table("piete", "Piețele în care investești — regimul tehnic", [
        {"Piață": n, "Ultima închidere": c, "Data": "18.12.2026", "Trend": t, "Momentum 12-1": m,
         "Scor moment": sc, "De la maximul pe 52 săpt.": h}
        for n, c, t, m, sc, h in (
            ("S&P 500", "6.812,40", "3/3", "+14,2%", "87", "−1,8%"),
            ("Nasdaq Composite", "22.940,15", "3/3", "+18,9%", "93", "−2,6%"),
            ("STOXX Europe 600", "571,32", "2/3", "+6,1%", "54", "−3,9%"),
            ("DAX", "24.105,77", "2/3", "+11,4%", "62", "−4,2%"),
            ("BET (prin ETF TVBETETF)", "28,14", "3/3", "+21,7%", "96", "−0,9%"),
            ("Aur (futures)", "4.210,50", "1/3", "+9,8%", "33", "−7,5%"))],
        ["Piață"], ["Ultima închidere", "Data", "Trend", "Momentum 12-1", "Scor moment", "De la maximul pe 52 săpt."])
    s.add_table("randament_lei", "Randamentul în lei (1 an)", [
        {"Piață": n, "Randament local": a, "Efect curs față de leu": b, "Randament în lei": c}
        for n, a, b, c in (("S&P 500", "+13,1%", "−4,4%", "+8,1%"), ("Nasdaq Composite", "+17,0%", "−4,4%", "+11,9%"),
                           ("STOXX Europe 600", "+5,2%", "+0,8%", "+6,0%"), ("DAX", "+10,3%", "+0,8%", "+11,2%"),
                           ("BET (prin ETF TVBETETF)", "+20,4%", "+0,0%", "+20,4%"), ("Aur (futures)", "+8,9%", "−4,4%", "+4,1%"))],
        ["Piață"], ["Randament local", "Efect curs față de leu", "Randament în lei"])
    s.add_table("latime", "Lățimea pieței SUA", [
        {"Pereche": "RSP / SPY", "Diferență 3 luni": "−2,1 pp", "Diferență 12 luni": "−6,8 pp"},
        {"Pereche": "IWM / SPY", "Diferență 3 luni": "−1,4 pp", "Diferență 12 luni": "−9,3 pp"}],
        ["Pereche"], ["Diferență 3 luni", "Diferență 12 luni"])
    s.add_table("dobanzi", "Dobânzi și risc de țară", [
        {"Piață": p, "Indicator": i, "Valoare (%)": v, "Perioadă": per, "Δ 3 luni (pp)": d3, "Δ 1 an (pp)": d1}
        for p, i, v, per, d3, d1 in (
            ("SUA", "Dobânda Fed (efectivă)", "3,63", "17.12.2026", "−0,25", "−0,75"),
            ("SUA", "Titluri 10 ani", "4,99", "17.12.2026", "+0,21", "+0,58"),
            ("SUA", "Titluri 2 ani", "4,81", "17.12.2026", "+0,15", "+0,61"),
            ("SUA", "Inflația CPI an/an", "3,73", "11.2026", "+0,40", "+0,99"),
            ("Zona euro", "Dobânda BCE (depozit)", "2,00", "17.12.2026", "+0,00", "−0,75"),
            ("Germania", "Titluri 10 ani", "3,29", "11.2026", "+0,12", "+0,64"),
            ("Germania", "Inflația HICP an/an", "2,30", "11.2026", "+0,10", "+0,05"),
            ("România", "Titluri 10 ani", "6,95", "11.2026", "−0,18", "−0,42"),
            ("România", "Inflația HICP an/an", "6,40", "11.2026", "−1,30", "+1,10"),
            ("România", "Prima de risc față de Germania", "3,66", "11.2026", "−0,30", "−1,06"))],
        ["Piață", "Indicator"], ["Valoare (%)", "Perioadă", "Δ 3 luni (pp)", "Δ 1 an (pp)"])
    s.add_metrics("panta", "Panta curbei SUA 10 ani − 3 luni", {
        "Ultima valoare": "+0,59 pp", "Data": "17.12.2026", "Sedinte inversate in 12 luni": "0 din 251",
        "Ultima zi inversata": "12.12.2024"})
    s.add_table("prima_risc", "Prima de risc a acțiunilor (proxy)", [
        {"Piață": "S&P 500", "Randamentul profiturilor (E/P)": "3,85%", "Titluri de stat 10 ani": "4,99%", "Prima de risc (pp)": "−1,14"},
        {"Piață": "STOXX Europe 600", "Randamentul profiturilor (E/P)": "6,90%", "Titluri de stat 10 ani": "3,29%", "Prima de risc (pp)": "+3,61"}],
        ["Piață"], ["Randamentul profiturilor (E/P)", "Titluri de stat 10 ani", "Prima de risc (pp)"])
    s.add_metrics("stres", "Stresul pieței", {
        "VIX / VIX3M": "0,86", "VIX / VIX3M stare": "normal",
        "Spread high yield": "2,98 pp", "Spread high yield o luna": "+0,11 pp", "Spread high yield percentila": "18%",
        "Spread investment grade": "0,81 pp", "Spread investment grade o luna": "+0,03 pp",
        "Spread investment grade percentila": "12%"})
    s.add_metrics("sectoare", "Sectoarele SUA pe o lună și rotația", {
        "Primul": "Tehnologie (XLK) +5,8%", "Al doilea": "Utilități (XLU) +3,9%", "Al treilea": "Financiar (XLF) +3,1%",
        "Antepenultimul": "Sănătate (XLV) −1,2%", "Penultimul": "Energie (XLE) −2,7%", "Ultimul": "Materiale (XLB) −3,4%",
        "Rotatia Nasdaq Dow o luna": "+2,3%"})
    s.add_metrics("cross_asset", "Corelațiile SPY pe 3 luni", {
        "SPY cu dolarul (UUP)": "−0,32", "SPY cu aurul (GLD)": "+0,18", "SPY cu titlurile lungi (TLT)": "+0,41"})
    s.add_table("directia", "Direcția economiei și a piețelor (SUA)", [
        {"Indicator": i, "Valoare": v, "Δ 3 luni": a, "Δ 6 luni": b, "Efect": e}
        for i, v, a, b, e in (
            ("Activitate CFNAI-MA3 (0 = trend)", "−0,12", "−0,08", "−0,15", "nefavorabil"),
            ("Producția industrială, an/an", "+1,1%", "+0,4 pp", "+1,6 pp", "favorabil"),
            ("Vânzări de retail, an/an (nominal)", "+3,9%", "−0,6 pp", "−0,2 pp", "—"),
            ("Rata șomajului", "4,6%", "+0,2 pp", "+0,4 pp", "nefavorabil"),
            ("Cereri inițiale de șomaj, media pe 4 săptămâni (mii)", "236", "+12", "+18", "nefavorabil"),
            ("Core PCE, an/an", "2,9%", "+0,1 pp", "+0,2 pp", "nefavorabil"),
            ("Inflația așteptată 5y5y", "2,31%", "+0,04 pp", "+0,09 pp", "—"),
            ("Titluri SUA 2 ani (așteptările pentru Fed)", "4,81%", "+0,15 pp", "+0,42 pp", "—"),
            ("Dobânda reală 10 ani (TIPS)", "2,47%", "+0,18 pp", "+0,33 pp", "—"),
            ("Panta 10 ani − 3 luni", "+0,59 pp", "+0,22 pp", "+0,41 pp", "—"),
            ("Spread high yield", "2,98 pp", "+0,11 pp", "−0,08 pp", "≈"),
            ("Chicago Fed NFCI (peste 0 = mai strânse)", "−0,51", "+0,02", "−0,04", "≈"),
            ("Dolarul larg (indicele Fed)", "121,4", "−1,9", "−3,6", "—"),
            ("Lichiditatea netă a Fed (bilanț − TGA − RRP)", "5.820 mld. $", "−95 mld. $", "−210 mld. $", "nefavorabil"))],
        ["Indicator"], ["Valoare", "Δ 3 luni", "Δ 6 luni", "Efect"])
    s.add_metrics("directia_sumar", "Direcția — numărătoarea pe rândurile colorate", {
        "Randuri colorate cu date": "8", "Se imbunatatesc": "1", "Se deterioreaza": "5", "Stabile": "2",
        "Randuri in total": "14"})
    s.add_metrics("ciclul", "Ciclul economic SUA", {
        "CFNAI-MA3": "−0,12", "CFNAI-MA3 stare": "sub trend", "Regula Sahm": "0,30 pp", "Regula Sahm stare": "sub prag",
        "Panta": "+0,59 pp", "Recesiune acum (NBER)": "nu"})
    s.add_metrics("lichiditate", "Lichiditatea netă a Fed", {
        "Nivel": "5.820 mld. $", "Δ 4 saptamani": "−41 mld. $", "Δ 13 saptamani": "−95 mld. $"})
    s.add_table("barometru", "Barometrul economiei reale (FRED)", [
        {"Indicator": i, "Valoare curentă": v, "Variație": d}
        for i, v, d in (("Inflația CPI", "327,4", "+0,3%"), ("Inflația de bază Core CPI", "334,1", "+0,2%"),
                        ("Rata șomajului", "4,6%", "+0,1 pp"), ("Locuri de muncă non-agricole (NFP)", "159.420 mii", "+64 mii"),
                        ("Vânzări de retail", "742.300 mil. $", "+0,4%"), ("Dobânda Fed", "3,63%", "−0,25 pp"),
                        ("Producția industrială", "103,9", "+0,2%"))],
        ["Indicator"], ["Valoare curentă", "Variație"])
    s.add_table("marfuri_valute", "Mărfuri, dolar și curs față de leu (o lună)", [
        {"Activ": a, "Ultima": u, "Variație 1 lună": v}
        for a, u, v in (("Aur", "4.210,50", "+2,4%"), ("Petrol WTI", "61,85", "−5,1%"), ("Cupru", "5,42", "+3,3%"),
                        ("Indicele dolarului (DXY)", "97,2", "−1,1%"), ("EUR/RON (BNR)", "5,0912", "+0,1%"),
                        ("USD/RON (BNR)", "4,3410", "−1,0%"))],
        ["Activ"], ["Ultima", "Variație 1 lună"])
    s.add_calendar([
        {"data": "19.12.2026", "eveniment": "Core PCE (Personal Income and Outlays)"},
        {"data": "22.12.2026", "eveniment": "PIB SUA, estimarea a treia"},
        {"data": "23.12.2026", "eveniment": "Cereri inițiale de șomaj"}])
    s.add_headlines([
        "Stocks edge higher as Treasury yields climb after strong retail data",
        "Fed officials signal patience on further rate cuts",
        "Oil slides for third week on supply glut worries",
        "Tech shares lead Nasdaq gains ahead of holiday week",
        "Small caps lag as investors favor megacap names",
        "Dollar weakens against euro after ECB holds rates",
        "Copper rallies on China stimulus hopes",
        "Treasury 10-year yield touches highest level since October",
        "Utilities rise as defensive buying picks up",
        "Credit spreads widen slightly as junk bond issuance surges"])
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description="Interpretarea LLM a paginii Piață globală, în afara aplicației.")
    ap.add_argument("instantaneu", nargs="?", help="fișier JSON salvat de aplicație")
    ap.add_argument("--exemplu", action="store_true", help="folosește exemplul sintetic din unealtă")
    ap.add_argument("--doar-prompt", action="store_true", help="tipărește promptul și mărimea lui, fără model")
    ap.add_argument("--secrets", default=str(ROOT / ".streamlit" / "secrets.toml"))
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    ap.add_argument("--salveaza", help="scrie rezultatul (răspuns, verificare, timpi) în acest fișier JSON")
    args = ap.parse_args(argv)

    if args.exemplu:
        snap = example_snapshot()
    elif args.instantaneu:
        snap = snapshot_from_json(Path(args.instantaneu).read_text(encoding="utf-8"))
    else:
        ap.error("dă un fișier JSON sau --exemplu")
    user = build_user_prompt(snap)
    n_facts = len(snap.facts())
    print(f"Instantaneu {snap.date} · {len(snap.sections)} secțiuni · {n_facts} fapte · {len(snap.headlines)} titluri · "
          f"prompt {len(SYSTEM_PROMPT) + len(user)} caractere · {PROMPT_VERSION}")
    if args.doar_prompt:
        print("\n" + SYSTEM_PROMPT + "\n\n" + user)
        return 0

    cfg = load_config(args.secrets)
    if cfg is None:
        print("LLM neconfigurat: lipsește LLM_URL sau LLM_MODEL (mediu sau secrets.toml).")
        return 1
    pr = ping(cfg)
    if not pr.ok:
        print(f"Ping: EȘEC · {pr.reason}")
        return 2
    t0 = time.perf_counter()
    try:
        res = chat(cfg, SYSTEM_PROMPT, user, schema=SCHEMA, num_ctx=args.num_ctx, timeout=args.timeout)
    except LlmError as exc:
        print(f"Cerere: EȘEC după {time.perf_counter() - t0:.1f} s · {exc}")
        return 3
    wall = time.perf_counter() - t0

    def fmt(x, spec):
        return "N/A" if x is None else format(x, spec)

    print(f"Model {res.model} · ceas {wall:.1f} s · Ollama total {fmt(res.total_s, '.1f')} s · tokeni intrare "
          f"{fmt(res.prompt_tokens, 'd')} · ieșire {fmt(res.output_tokens, 'd')} · {fmt(res.tokens_per_s, '.1f')} token/s")
    ver = validate_answer(res.data, snap)
    print("\nRăspuns (după verificare):")
    print(json.dumps(ver.answer, ensure_ascii=False, indent=2))
    print("\nVerificare: " + ver.badge())
    for issue in ver.number_issues:
        print(f"  {issue.where}: " + ", ".join(t.text for t in issue.tokens))
    for sense in ver.sense_issues:
        print(f"  {sense.where}: sens contrazis de date ({'; '.join(sense.details)})")
    if ver.uncited_note():
        print("Notă (nu schimbă verificarea): " + ver.uncited_note())
        for issue in ver.uncited_issues:
            print(f"  {issue.where}: " + ", ".join(t.text for t in issue.tokens))
    for where, key in ver.bad_fact_keys:
        print(f"  {where}: cheie inexistentă {key!r}")
    for where, n in ver.too_many_facts:
        print(f"  {where}: {n} chei în fapte (maximum 4)")
    for c in ver.causes_dropped:
        print(f"  cauză ascunsă (titlu necitat literal): {c['titlu']!r}")
    for i in ver.watch_flagged:
        print(f"  de_urmarit[{i}] nu e în calendar: {ver.answer['de_urmarit'][i]}")
    for w in ver.shape_errors:
        print(f"  format greșit: {w}")

    if args.salveaza:
        out = build_record(snap, res.data, ver, model=res.model, wall_s=wall, total_s=res.total_s,
                           prompt_tokens=res.prompt_tokens, output_tokens=res.output_tokens,
                           tokens_per_s=res.tokens_per_s, generated=now_ro().isoformat(timespec="seconds"))
        Path(args.salveaza).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nSalvat: {args.salveaza}")
    return 0 if ver.ok else 4


if __name__ == "__main__":
    sys.exit(main())
