"""Calendarul publicărilor macro SUA din FRED (endpoint `fred/releases/dates`, cere cheie API). Funcții pure.

FRED dă doar ziua publicării, fără oră. Valorile publicate rămân în tabelul „Barometrul Economiei Reale”
(aceleași serii FRED); calendarul spune doar când se actualizează.

Excepție: deciziile FOMC. Publicarea FRED „FOMC Press Release” conține seriile zilnice ale intervalului țintă
(DFEDTARU/DFEDTARL), deci FRED o listează în fiecare zi; datele ședințelor se iau din calendarul oficial al Fed.

FRED își încarcă calendarul anului următor târziu: pe 27.12.2026 avea 36–38 de publicări pe zi până pe 31.12 și 1–5 pe
zi din ianuarie, fără JOLTS (05.01) și NFP (08.01). De aceea `OFFICIAL_RELEASES` completează ce lipsește.
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

FRED_RELEASE_DATES_URL = "https://api.stlouisfed.org/fred/releases/dates"
CALENDAR_DAYS = 14
WEEKDAYS_RO = ("luni", "marți", "miercuri", "joi", "vineri", "sâmbătă", "duminică")

# (cheie, nume afișat, numele publicării în FRED, ce actualizează în „Barometrul Economiei Reale”)
# Numele FRED se potrivesc exact (fără majuscule și spații la capete). Dacă FRED redenumește o publicare,
# ea apare la „fără dată în interval”, iar lista completă din interval e afișată pentru verificare.
TRACKED = (
    ("cpi", "Inflația CPI", "Consumer Price Index", "CPI General, Core CPI"),
    ("ppi", "Inflația PPI (prețuri de producție)", "Producer Price Index", "— (nu e în tabel)"),
    ("pce", "Venituri și cheltuieli (PCE)", "Personal Income and Outlays", "Core PCE"),
    ("nfp", "Piața muncii (NFP, șomaj)", "Employment Situation", "Nonfarm Payrolls, Rata Șomajului"),
    ("adp", "Raportul ADP", "ADP National Employment Report", "ADP Private Payrolls"),
    ("jolts", "Locuri de muncă vacante (JOLTS)", "Job Openings and Labor Turnover Survey", "JOLTS"),
    ("gdp", "PIB", "Gross Domestic Product", "— (nu e în tabel)"),
    ("retail", "Vânzări cu amănuntul", "Advance Monthly Sales for Retail and Food Services", "Vânzări de Retail"),
    ("indpro", "Producția industrială", "Industrial Production and Capacity Utilization", "Producție Industrială"),
    ("houst", "Construcții noi de locuințe", "New Residential Construction", "Housing Starts"),
    ("umich", "Sentimentul consumatorilor (U. Mich)", "Surveys of Consumers", "Sentiment Consumatori"),
)

# Deciziile FOMC: a doua zi a fiecărei ședințe programate, comunicat la 14:00 ora New York.
# Sursa: federalreserve.gov/monetarypolicy/fomccalendars.htm (verificat 05.11.2026; 2027 = program provizoriu,
# confirmat la ședința precedentă). Ședințele neprogramate nu apar. Lista se actualizează anual (Fed publică anul
# următor de obicei în august–septembrie); după ultima dată, `fomc_outdated` semnalează lipsa.
FOMC_LABEL = "Decizia de dobândă FOMC (14:00 ora New York)"
FOMC_UPDATES = "Dobânda Cheie FED (media lunară; se schimbă la publicarea lunii)"
FOMC_DECISIONS = (
    date(2026, 1, 28), date(2026, 3, 18), date(2026, 4, 29), date(2026, 6, 17),
    date(2026, 7, 29), date(2026, 9, 16), date(2026, 10, 28), date(2026, 12, 9),
    date(2027, 1, 27), date(2027, 3, 17), date(2027, 4, 28), date(2027, 6, 9),
    date(2027, 7, 28), date(2027, 9, 15), date(2027, 10, 27), date(2027, 12, 8),
)

def _dates_2027(*month_days):
    return tuple(date(2027, m, d) for m, d in month_days)


def _monthly_2027(*days):
    """Câte o publicare pe lună, ianuarie–decembrie."""
    assert len(days) == 12
    return _dates_2027(*enumerate(days, 1))


# Programul oficial al fiecărei publicări urmărite, folosit DOAR când FRED nu are nicio dată pentru ea în interval.
# Citit pe 27.12.2026 de la: BLS (bls.gov/schedule/2027), BEA (bea.gov/news/schedule/next-year), Census
# (census.gov/retail/release_schedule.html, census.gov/construction/soc/schedule.html), Fed (federalreserve.gov/releases/
# g17/release_dates.htm), ADP (adpemploymentreport.com), U. Mich (data.sca.isr.umich.edu, „2027 Release Dates”).
# BLS, BEA, Census și Fed verificate și cu programul OMB pe 2027 (FY2027-PFEI.pdf). O amânare anunțată ulterior nu
# apare aici până când o listează FRED. Lista se actualizează anual; `official_outdated` semnalează sfârșitul ei.
_BEA_2027 = _monthly_2027(28, 25, 31, 29, 27, 25, 29, 25, 30, 28, 24, 22)     # PIB și PCE, în aceeași zi
OFFICIAL_RELEASES = {
    "cpi": _monthly_2027(13, 11, 10, 13, 12, 10, 14, 11, 14, 14, 10, 10),
    "ppi": _monthly_2027(14, 12, 12, 14, 13, 11, 15, 10, 10, 15, 12, 15),
    "pce": _BEA_2027,
    "nfp": _monthly_2027(8, 5, 5, 2, 7, 4, 2, 6, 3, 8, 5, 3),
    "adp": _dates_2027((1, 6), (2, 3), (3, 3), (3, 31), (5, 5), (6, 3), (6, 30), (8, 4), (9, 1), (10, 6), (11, 3), (12, 1)),
    "jolts": _dates_2027((1, 5), (2, 2), (3, 9), (3, 30), (5, 4), (6, 2), (6, 29), (8, 3), (8, 31), (10, 5), (11, 2), (12, 1)),
    "gdp": _BEA_2027,
    "retail": _monthly_2027(15, 17, 16, 16, 14, 16, 16, 16, 16, 15, 16, 15),
    "indpro": _monthly_2027(15, 17, 15, 15, 17, 16, 16, 17, 16, 18, 17, 16),
    "houst": _monthly_2027(20, 18, 17, 20, 18, 17, 20, 17, 21, 19, 17, 16),
    "umich": _dates_2027((1, 8), (1, 22), (2, 12), (2, 26), (3, 12), (3, 25), (4, 9), (4, 23), (5, 7), (5, 21), (6, 11), (6, 25),
                         (7, 16), (7, 30), (8, 13), (8, 27), (9, 10), (9, 24), (10, 8), (10, 22), (11, 5), (11, 19), (12, 3), (12, 17)),
}
OFFICIAL_UNTIL = date(2027, 12, 31)
SOURCE_FRED, SOURCE_OFFICIAL, SOURCE_FED = "FRED", "program oficial", "calendarul Fed"
# O zi lucrătoare cu calendarul încărcat are ~37 de publicări în FRED (seriile zilnice sunt listate și în viitor).
# Sărbătorile au puține, deci semnalul cere cel puțin 3 zile lucrătoare sub prag. Praguri alese pe răspunsul din 27.12.2026.
SPARSE_DAY, SPARSE_MIN_DAYS = 10, 3

# Ora obișnuită a publicării, New York (BLS, BEA, Census, Fed, ADP, U. Mich; verificat 24.12.2026). FRED nu dă ora.
NY_TZ = ZoneInfo("America/New_York")
RELEASE_TIMES = {
    "cpi": time(8, 30), "ppi": time(8, 30), "pce": time(8, 30), "nfp": time(8, 30), "gdp": time(8, 30),
    "retail": time(8, 30), "houst": time(8, 30), "adp": time(8, 15), "indpro": time(9, 15), "jolts": time(10, 0),
    "umich": time(10, 0), "fomc": time(14, 0),
}


def _norm(name):
    return " ".join(str(name or "").split()).casefold()


def _to_date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def window(today, days=CALENDAR_DAYS):
    """(prima zi, ultima zi) a intervalului cerut lui FRED: de azi, inclusiv, pe `days` zile."""
    return today, today + timedelta(days=days - 1)


def fomc_in_window(today, days=CALENDAR_DAYS, decisions=FOMC_DECISIONS):
    """Datele deciziilor FOMC din intervalul [today, today + days − 1], sortate."""
    start, end = window(today, days)
    return sorted(d for d in decisions if start <= d <= end)


def fomc_outdated(today, days=CALENDAR_DAYS, decisions=FOMC_DECISIONS):
    """True când intervalul trece de ultima decizie FOMC din listă: lista trebuie actualizată."""
    return not decisions or window(today, days)[1] > max(decisions)


def fred_incomplete(release_dates, today, days=CALENDAR_DAYS):
    """True dacă FRED pare să nu aibă încă încărcat calendarul pentru o parte din interval: cel puțin `SPARSE_MIN_DAYS`
    zile lucrătoare cu mai puțin de `SPARSE_DAY` publicări (de orice fel)."""
    start, _ = window(today, days)
    counts = {start + timedelta(days=i): 0 for i in range(days)}
    for item in release_dates or []:
        d = _to_date(item.get("date")) if isinstance(item, dict) else None
        if d in counts:
            counts[d] += 1
    return sum(n < SPARSE_DAY for d, n in counts.items() if d.weekday() < 5) >= SPARSE_MIN_DAYS


def official_outdated(today, days=CALENDAR_DAYS, until=OFFICIAL_UNTIL):
    """True când intervalul trece de ultima zi acoperită de `OFFICIAL_RELEASES`: lista trebuie actualizată."""
    return window(today, days)[1] > until


def upcoming(release_dates, today, days=CALENDAR_DAYS, official=OFFICIAL_RELEASES):
    """Publicările urmărite din interval: cele din FRED (TRACKED) plus deciziile FOMC (FOMC_DECISIONS).
    O publicare fără nicio dată FRED în interval se completează din `official`; dacă FRED are una, doar FRED contează.

    release_dates: lista `release_dates` din răspunsul FRED (dict cu release_name și date „AAAA-LL-ZZ”).
    „FOMC Press Release” din FRED e ignorată (apare zilnic, vezi docstring-ul modulului).
    Întoarce (rows, missing): rows = dict date, weekday, in_days, label, fred_name, updates, key, source, sortate după dată
    (o publicare apare o singură dată pe zi); missing = numele afișate ale publicărilor urmărite fără dată în interval.
    """
    start, end = window(today, days)
    by_name = {_norm(fred): (key, label, fred, upd) for key, label, fred, upd in TRACKED}
    seen, rows = set(), []
    for item in release_dates or []:
        if not isinstance(item, dict):
            continue
        hit = by_name.get(_norm(item.get("release_name")))
        d = _to_date(item.get("date"))
        if hit is None or d is None or not (start <= d <= end) or (hit[0], d) in seen:
            continue
        seen.add((hit[0], d))
        rows.append({"date": d, "weekday": WEEKDAYS_RO[d.weekday()], "in_days": (d - today).days,
                     "label": hit[1], "fred_name": hit[2], "updates": hit[3], "key": hit[0], "source": SOURCE_FRED})
    in_fred = {key for key, _ in seen}
    for key, label, fred, upd in TRACKED:
        for d in (official or {}).get(key, ()):
            if key not in in_fred and start <= d <= end:
                rows.append({"date": d, "weekday": WEEKDAYS_RO[d.weekday()], "in_days": (d - today).days,
                             "label": label, "fred_name": fred, "updates": upd, "key": key, "source": SOURCE_OFFICIAL})
    for d in fomc_in_window(today, days):
        rows.append({"date": d, "weekday": WEEKDAYS_RO[d.weekday()], "in_days": (d - today).days,
                     "label": FOMC_LABEL, "fred_name": None, "updates": FOMC_UPDATES, "key": "fomc", "source": SOURCE_FED})
    rows.sort(key=lambda r: (r["date"], r["label"]))
    found = {r["key"] for r in rows}
    missing = [label for key, label, _, _ in TRACKED if key not in found]
    if "fomc" not in found:
        missing.append("Decizia de dobândă FOMC")
    return rows, missing


def is_past(row, now):
    """True dacă ora obișnuită a publicării `row` (din `upcoming`) a trecut la `now` (cu fus orar). O publicare fără oră
    cunoscută trece abia când s-a încheiat ziua ei la New York. O amânare din ziua respectivă nu se vede de aici."""
    local = now.astimezone(NY_TZ)
    at = RELEASE_TIMES.get(row["key"])
    if at is None:
        return row["date"] < local.date()
    return datetime.combine(row["date"], at, NY_TZ) <= local


def all_release_names(release_dates):
    """Numele distincte ale tuturor publicărilor din răspuns, sortate (pentru verificarea potrivirii)."""
    names = {str(i.get("release_name")).strip() for i in (release_dates or [])
             if isinstance(i, dict) and i.get("release_name")}
    return sorted(names, key=str.casefold)


def error_text(status_code, body, api_key):
    """Mesajul de eroare FRED pentru interfață, fără cheia API (înlocuită cu ***)."""
    msg = ""
    if isinstance(body, dict):
        msg = str(body.get("error_message") or "")
    text = f"FRED a răspuns HTTP {status_code}" + (f": {msg}" if msg else "")
    return text.replace(api_key, "***") if api_key else text


def near(rows, days=2):
    """Publicările de azi și de mâine (in_days < days) din `upcoming` și, dacă nu e niciuna, prima următoare.
    Întoarce (lista de azi/mâine, următoarea publicare sau None)."""
    rows = list(rows or [])
    soon = [r for r in rows if 0 <= r.get("in_days", -1) < days]
    later = [r for r in rows if r.get("in_days", -1) >= days]
    return soon, (None if soon or not later else later[0])
