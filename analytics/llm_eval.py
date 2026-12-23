"""Evaluarea interpretărilor LLM ale paginii „4. Piață Globală”, pe instantanee salvate. Pur (fără `st.*`, fără
rețea). Etapa 6, Faza 4; unealta: `tools/llm_eval.py`.

Reguli:
- Verificarea se reface aici cu `validate_answer`; verificarea salvată în fișier nu se citește. Așa, toate
  răspunsurile sunt judecate cu aceeași versiune a verificatorului.
- Eșantionul se numără în ȘEDINȚE distincte (data ultimei închideri S&P 500 din instantaneu), nu în fișiere:
  generările din aceeași zi au aproape aceleași date. Sub `MIN_SESSIONS` ședințe nu se dă verdict.
- Semnalele = rândurile din „Direcția” colorate de aplicație (Efect = favorabil / nefavorabil). Un semnal e „citat”
  dacă variația lui pe 3 luni apare în text cu aceleași zecimale. Un semnal necitat NU e o greșeală (textul are
  3–5 puncte); contează cele omise repetat. Limită: se compară numărul, nu indicatorul, deci o valoare egală a
  altui indicator trece drept citare.
- Spread-ul high yield are variația pe o lună în „Stres” și cea pe 3 luni în „Direcția”. „Citat parțial” = textul
  dă doar variația pe o lună, deși cea pe 3 luni are sens opus (cazul găsit la probele din 22.12.2026).
"""
from collections import Counter
from dataclasses import dataclass
from statistics import median

from analytics.llm_guard import extract_numbers
from analytics.llm_market import validate_answer

MIN_SESSIONS = 20
SESSION_KEY = "piete.s_p_500_data"
HY_1M = "stres.spread_high_yield_delta_o_luna"
HY_3M = "directia.spread_high_yield_delta_3_luni"
COLORED = ("favorabil", "nefavorabil")
NA = "N/A"

HY_CITED, HY_PARTIAL, HY_OMITTED = "citat", "citat parțial", "omis"


@dataclass(frozen=True)
class Run:
    """Un răspuns de evaluat. `answer` None = modelul nu a dat un răspuns valid (motivul în `error`)."""
    source: str                    # numele fișierului cu instantaneul
    model: str
    snapshot: object
    answer: dict | None
    error: str | None = None
    gen_s: float | None = None     # fără încărcarea modelului, când se cunoaște
    tokens_per_s: float | None = None
    ram_gb: float | None = None


def session_of(snapshot):
    """Ședința instantaneului: data ultimei închideri S&P 500; fără ea, data paginii."""
    return snapshot.facts().get(SESSION_KEY) or snapshot.date


def answer_text(answer):
    """Textul interpretării fără `cauze` și `de_urmarit` (acolo nu se citează datele paginii)."""
    parts = [answer.get("rezumat") or ""]
    for p in answer.get("puncte") or []:
        parts += [p.get("tema") or "", p.get("text") or ""]
    parts += [c.get("text") or "" for c in answer.get("contradictii") or []]
    return "\n".join(parts)


def _first_number(shown):
    """(valoare, zecimale) din textul afișat al unui fapt, sau None."""
    for tok in extract_numbers(shown or ""):
        if tok.candidates:
            return tok.candidates[0]
    return None


def cites(text, shown):
    """True dacă numărul din `shown` („+0,91 pp”) apare în text cu aceleași zecimale, indiferent de semn."""
    ref = _first_number(shown)
    if ref is None:
        return False
    value, dec = ref
    return any(d == dec and abs(abs(v) - abs(value)) < 1e-9
               for tok in extract_numbers(text or "") for v, d in tok.candidates)


def colored_signals(snapshot):
    """Rândurile colorate din „Direcția”: `{cheia rândului: variația pe 3 luni, ca text afișat}`."""
    facts = snapshot.facts()
    out = {}
    for key, effect in facts.items():
        if key.startswith("directia.") and key.endswith("_efect") and effect in COLORED:
            row = key[len("directia."):-len("_efect")]
            delta = facts.get(f"directia.{row}_delta_3_luni")
            if delta is not None:
                out[row] = delta
    return out


def hy_status(snapshot, text):
    """Cum apare variația pe 3 luni a spread-ului high yield. None când lipsește o variație sau când cele două au
    același sens (atunci variația pe o lună nu induce în eroare)."""
    facts = snapshot.facts()
    m1, m3 = _first_number(facts.get(HY_1M)), _first_number(facts.get(HY_3M))
    if m1 is None or m3 is None or m1[0] * m3[0] >= 0:
        return None
    if cites(text, facts[HY_3M]):
        return HY_CITED
    return HY_PARTIAL if cites(text, facts[HY_1M]) else HY_OMITTED


def _median(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def summarize(runs):
    """Un dicționar cu totalurile unui model pe toate răspunsurile lui (`runs` nevid)."""
    out = {"model": runs[0].model, "raspunsuri": len(runs), "sedinte": len({session_of(r.snapshot) for r in runs}),
           "valide": 0, "format_ok": 0, "cu_numere_fara_acoperire": 0, "numere_fara_acoperire": 0, "sens_contrazis": 0,
           "chei_inexistente": 0, "puncte_fara_fapte": 0, "puncte_prea_multe_chei": 0, "cauze_ascunse": 0,
           "evenimente_straine": 0, "numere_necitate": 0, "hy": Counter(), "semnale": {}, "erori": []}
    present, cited = Counter(), Counter()
    for r in runs:
        if r.answer is None:
            out["erori"].append((r.source, r.error or "fără răspuns"))
            continue
        v = validate_answer(r.answer, r.snapshot)
        out["valide"] += 1
        out["format_ok"] += not v.shape_errors
        out["cu_numere_fara_acoperire"] += bool(v.number_issues)
        out["numere_fara_acoperire"] += v.n_uncovered
        out["sens_contrazis"] += len(v.sense_issues)
        out["chei_inexistente"] += len(v.bad_fact_keys)
        out["puncte_fara_fapte"] += len(v.points_without_facts)
        out["puncte_prea_multe_chei"] += len(v.too_many_facts)
        out["cauze_ascunse"] += len(v.causes_dropped)
        out["evenimente_straine"] += len(v.watch_flagged)
        out["numere_necitate"] += sum(len(i.tokens) for i in v.uncited_issues)
        text = answer_text(v.answer)
        status = hy_status(r.snapshot, text)
        if status:
            out["hy"][status] += 1
        for row, delta in colored_signals(r.snapshot).items():
            present[row] += 1
            cited[row] += cites(text, delta)
    out["semnale"] = {row: (cited[row], n) for row, n in present.items()}
    out["gen_s"] = _median(r.gen_s for r in runs)
    out["tokens_per_s"] = _median(r.tokens_per_s for r in runs)
    ram = [r.ram_gb for r in runs if r.ram_gb is not None]
    out["ram_gb"] = max(ram) if ram else None
    return out


def _num(x, dec=1, unit=""):
    return NA if x is None else f"{x:.{dec}f}".replace(".", ",") + unit


ROWS = (
    ("Răspunsuri / ședințe distincte", lambda s: f"{s['raspunsuri']} / {s['sedinte']}"),
    ("Răspunsuri JSON valide", lambda s: f"{s['valide']} din {s['raspunsuri']}"),
    ("Schema respectată", lambda s: f"{s['format_ok']} din {s['raspunsuri']}"),
    ("Numere fără acoperire", lambda s: f"{s['numere_fara_acoperire']} (în {s['cu_numere_fara_acoperire']} răspunsuri)"),
    ("Afirmații cu sens contrazis (lățimea pieței)", lambda s: str(s["sens_contrazis"])),
    ("Chei inexistente", lambda s: str(s["chei_inexistente"])),
    ("Puncte fără fapte", lambda s: str(s["puncte_fara_fapte"])),
    ("Puncte cu prea multe chei", lambda s: str(s["puncte_prea_multe_chei"])),
    ("Cauze ascunse (titlu necitat)", lambda s: str(s["cauze_ascunse"])),
    ("Evenimente din afara calendarului", lambda s: str(s["evenimente_straine"])),
    ("Numere din secțiuni necitate (J4, notă)", lambda s: str(s["numere_necitate"])),
    ("Spread HY pe 3 luni: citat / parțial / omis",
     lambda s: f"{s['hy'][HY_CITED]} / {s['hy'][HY_PARTIAL]} / {s['hy'][HY_OMITTED]}"),
    ("Timp median, fără încărcare", lambda s: _num(s["gen_s"], 1, " s")),
    ("Viteză mediană", lambda s: _num(s["tokens_per_s"], 1, " token/s")),
    ("Memorie raportată de Ollama (maxim)", lambda s: _num(s["ram_gb"], 1, " GB")),
)


def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows]


def report(summaries, title):
    """Tabelul markdown: un rând pe criteriu, o coloană pe model, apoi semnalele și erorile."""
    lines = [f"## {title}", ""]
    if not summaries:
        return "\n".join(lines + ["Niciun răspuns."])
    lines += _md_table(["Criteriu"] + [s["model"] for s in summaries],
                       [[name] + [fn(s) for s in summaries] for name, fn in ROWS])
    signals = sorted({row for s in summaries for row in s["semnale"]})
    if signals:
        lines += ["", "Semnalele colorate din „Direcția”: în câte texte apare variația pe 3 luni.", ""]
        lines += _md_table(["Semnal"] + [s["model"] for s in summaries],
                           [[row] + ["{} din {}".format(*s["semnale"][row]) if row in s["semnale"] else NA
                                     for s in summaries] for row in signals])
    for s in summaries:
        lines += [f"\nFără răspuns valid · {s['model']} · {src}: {why}" for src, why in s["erori"]]
    few = min(s["sedinte"] for s in summaries)
    if few < MIN_SESSIONS:
        lines += ["", f"Eșantion mic: ședințe distincte {few} din {MIN_SESSIONS}. Fără verdict."]
    return "\n".join(lines)


def notes_report(notes, sources):
    """Rezumatul notelor de utilitate. `notes`: nume de fișier → (notă, comentariu)."""
    marks = [notes[s][0] for s in sources if s in notes]
    head = f"Note de utilitate: {len(marks)} din {len(sources)} interpretări (criteriul Fazei 3: 10)"
    if not marks:
        return head + "."
    dist = Counter(marks)
    return head + f" · media {_num(sum(marks) / len(marks), 1)} · " + ", ".join(
        f"nota {n}: {dist[n]}" for n in sorted(dist)) + "."
