"""Din ce afișează pagina „4. Piață Globală” în `PageSnapshot`. Pur (fără `st.*`, fără rețea). Etapa 6, Faza 3b.

Pagina adună în dicționarul `shown` tabelele și cardurile ei, deja formatate ca text; aici se aleg secțiunile (H2,
22.12.2026), titlurile și coloanele. O secțiune care nu s-a afișat (sursă picată) lipsește din `shown` și din
instantaneu. Nu intră: textele blocurilor pe reguli, matricea de sensibilitate și topurile. „Legături între piețe” și portofoliul se
adaugă separat, doar la cererea analizei (`analytics/llm_extra.py`, 30.12.2026).
"""
from analytics.market_snapshot import PageSnapshot

CALENDAR_AHEAD_DAYS = 14      # tot ce arată calendarul paginii (30.12.2026; înainte 3 zile)
FX_CODES = ("EUR", "USD")

# cheie în `shown` → (titlul secțiunii, coloanele etichetă, coloanele valoare); valorile sunt DataFrame-uri cu text
TABLES = {
    "piloni": ("Pilonii verdictului macro", ["Pilon"], ["Pondere %", "Scor", "Bază"]),
    "piete": ("Piețele în care investești: regimul tehnic", ["Piață"],
              ["Ultima închidere", "Data", "Trend", "Momentum 12-1", "Scor moment", "De la maximul pe 52 săpt."]),
    "randament_lei": ("Randamentul în lei", ["Piață"],
                      ["Randament local", "Efect curs față de leu", "Randament în lei"]),
    "latime": ("Lățimea pieței SUA", ["Pereche"],
               ["Diferență 3 luni", "Detaliu 3 luni", "Diferență 12 luni", "Detaliu 12 luni"]),
    "dobanzi": ("Dobânzi și risc de țară", ["Piață", "Indicator"],
                ["Valoare (%)", "Perioadă", "Δ 3 luni (pp)", "Δ 1 an (pp)"]),
    "prima_risc": ("Acțiunile față de titlurile de stat: prima de risc (proxy)", ["Piață"],
                   ["Randamentul profiturilor (E/P)", "Titluri de stat 10 ani", "Prima de risc (pp)"]),
    "directia": ("Direcția economiei și a piețelor (SUA)", ["Indicator"],
                 ["Valoare", "Δ 3 luni", "Δ 6 luni", "Direcție", "Efect"]),
    "barometru": ("Barometrul economiei reale (FRED)", ["Indicator"],
                  ["Valoare Curentă", "Lună Precedentă", "Evoluție (MoM)", "Evoluție (An/An)"]),
    "sectoare_toate": ("Toate sectoarele SUA", ["Sector"], ["Variație %"]),
    "indici": ("Indici principali: preț și variația ultimei ședințe", ["Instrument"], ["Preț", "Variație %", "Data"]),
    "marfuri": ("Mărfuri: preț și variația ultimei zile", ["Instrument"], ["Preț", "Variație %", "Data"]),
    "valute": ("Curs BNR față de leu", ["Valută"], ["Curs BNR", "Zi %", "1 lună %", "De la 1 ian. %", "1 an %"]),
}
# cheie în `shown` → titlul secțiunii; valorile sunt dicționare etichetă → text
CARDS = {
    "macro": "Mediul de piață SUA: scorul macro (verdict netestat)",
    "azi": "VIX și Fear & Greed azi",
    "panta": "Panta curbei SUA 10 ani − 3 luni",
    "stres": "Stresul pieței",
    "rotatie": "Rotația Nasdaq Composite / Dow Jones pe o lună",
    "sectoare": "Sectoarele SUA (ETF-uri sectoriale)",
    "cross_asset": "Corelațiile dintre active pe 3 luni",
    "luna": "Mărfuri și dolar: variația pe o lună calendaristică (contracte futures continue, aproximativ)",
    "directia_sumar": "Direcția: numărătoarea pe rândurile colorate",
    "ciclul": "Ciclul economic SUA",
    "lichiditate": "Lichiditatea netă a Fed",
}
ORDER = ("macro", "piloni", "azi", "piete", "randament_lei", "latime", "dobanzi", "panta", "prima_risc", "stres",
         "sectoare", "sectoare_toate", "rotatie", "cross_asset", "calendar", "directia", "directia_sumar", "ciclul", "lichiditate",
         "barometru", "indici", "marfuri", "luna", "valute")


def interleave(*lists):
    """Titlurile din mai multe fluxuri, pe rând, ca limita de 10 să nu lase afară al doilea flux."""
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def balanced_news(*feeds):
    """Știrile (dict cu `title`) din mai multe fluxuri, pe rând și fără titluri repetate, pentru pilonul „Sentiment”
    (P3, 27.12.2026). `analyze_sentiment_ai` citește primele 10: 5 + 5 din două fluxuri pline, nu 7 + 3.
    Titlurile se compară fără majuscule și fără spații în plus; rămâne prima apariție."""
    out, seen = [], set()
    for item in interleave(*feeds):
        key = " ".join(str(item.get("title") or "").split()).casefold()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def build_market_snapshot(shown, date):
    """`PageSnapshot` din `shown`. Orizonturile alese pe pagină (`shown["titluri_sectiuni"]`) completează titlul
    secțiunii, ca modelul să știe la ce perioadă se referă valorile."""
    snap = PageSnapshot(date=date)
    suffix = shown.get("titluri_sectiuni") or {}

    def title(key, base):
        return f"{base} ({suffix[key]})" if key in suffix else base

    for key in ORDER:
        data = shown.get(key)
        if data is None:
            continue
        if key == "calendar":
            snap.add_calendar([c for c in data if c["in_days"] <= CALENDAR_AHEAD_DAYS])
        elif key in CARDS:
            snap.add_metrics(key, title(key, CARDS[key]), data)
        else:
            base, labels, values = TABLES[key]
            if key == "valute":
                data = data[data["Cod"].isin(FX_CODES)]
            rows = data.to_dict("records")
            snap.add_table(key, title(key, base), rows, labels, [c for c in values if c in data.columns])
    snap.add_headlines(shown.get("titluri") or [])
    return snap
