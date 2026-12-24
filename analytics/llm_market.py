"""Interpretarea LLM a paginii „4. Piață Globală”: promptul, schema răspunsului și verificarea. Pur. Etapa 6, Faza 3a.

Propunerea: `claude/propunere_llm_local_2026-12-18.md` §4. Deciziile H1–H6 (22.12.2026).

Verificarea răspunsului (`validate_answer`):
- numerele din toate câmpurile de text trebuie să existe în pachet (`llm_guard.verify_numbers`, G1–G3) sau în
  `snapshot.allowed`; la `cauze`, și în titlul citat;
- `fapte` trebuie să fie chei existente; fiecare punct are cel puțin o cheie existentă și cel mult `MAX_FACTS`;
  O cheie scrisă cu „_valoare” în plus („stres.spread_high_yield_valoare”) se citește drept cheia de bază, doar dacă
  aceasta există: cardurile nu au sufixul, tabelele îl au, iar modelul le amestecă (24.12.2026);
- o cauză apare doar cu titlul citat literal dintr-un titlu de știri al paginii; altfel NU se afișează (H4).
  Eticheta „Tn =” din prompt, copiată de model în fața titlului, se scoate înainte de comparație (23.12.2026);
- `de_urmarit` doar cu publicări din calendar; altfel intrarea e marcată ⚠️ (H4);
- J4 (22.12.2026): pagina are ~350 de valori, deci un număr greșit poate coincide cu altul. La puncte și la
  contradicții, numerele care există pe pagină, dar nu în secțiunile citate acolo, se notează în `uncited_issues`.
  Secțiuni, nu chei exacte: promptul admite cel mult 4 chei la un punct cu 5–10 numere (proba reală din 22.12:
  23 de alarme false pe chei, 0 pe secțiuni).
  Doar informativ: nu schimbă insigna, până la evaluarea pe instantanee reale;
- sensul lățimii pieței (RSP și IWM față de SPY) nu poate contrazice semnul din date (`llm_sense`, 23.12.2026);
  afirmația rămâne afișată, cu ⚠️ și valoarea din date. La fel, concluziile despre „companiile mici” trase din RSP
  și contrazise de IWM (24.12.2026).
Interpretarea e „descriptiv, netestat” și nu intră în niciun scor.
"""
import html
import json
import re
from dataclasses import dataclass, field

from analytics.llm_guard import extract_numbers, fact_pack, normalize_quote, verify_numbers, verify_quotes
from analytics.llm_sense import small_cap_issues, width_sense_issues
from analytics.market_snapshot import PageSnapshot

PROMPT_VERSION = "piata_globala-6"
MAX_FACTS = 4                     # regula 6 din prompt; verificată în cod (proba 22.12)
DEFAULT_NUM_CTX = 16384

SCHEMA = {
    "type": "object",
    "properties": {
        "rezumat": {"type": "string"},
        "puncte": {"type": "array", "items": {
            "type": "object",
            "properties": {"tema": {"type": "string"}, "text": {"type": "string"},
                           "fapte": {"type": "array", "items": {"type": "string"}}},
            "required": ["tema", "text", "fapte"]}},
        "contradictii": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "fapte": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "fapte"]}},
        "de_urmarit": {"type": "array", "items": {
            "type": "object",
            "properties": {"data": {"type": "string"}, "eveniment": {"type": "string"}},
            "required": ["data", "eveniment"]}},
        "cauze": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "titlu": {"type": "string"}},
            "required": ["text", "titlu"]}},
    },
    "required": ["rezumat", "puncte", "contradictii", "de_urmarit", "cauze"],
}

SYSTEM_PROMPT = """Ești un analist macro care explică pe scurt, în limba română, starea piețelor din datele unei pagini.
Reguli obligatorii:
1. Folosești DOAR numerele din date, scrise exact cum apar acolo (format românesc: virgulă la zecimale, de ex. 4,99%). Nu calculezi, nu rotunjești diferit și nu estimezi alte numere.
2. Valorile N/A lipsesc: nu le completezi și nu le ghicești.
3. Fără predicții de preț, fără ținte, fără recomandări de cumpărare sau vânzare.
4. Cheile care conțin „delta” sunt variații față de acel moment din trecut (de ex. „delta_3_luni” = schimbarea față de acum 3 luni), nu niveluri și nu medii. Când citezi o variație, spui și perioada ei („pe 3 luni”, „față de acum un an”). „Diferență N luni” (lățimea pieței) NU e o variație: e diferența de randament dintre cele două ETF-uri pe ultimele N luni. O diferență pozitivă înseamnă că primul ETF din pereche a mers mai bine decât al doilea, iar una negativă că a mers mai slab.
5. Spui „majoritatea” sau „cele mai multe” doar dacă numerele din date o arată; o numărătoare se citează cu totalul ei („5 din 8”).
6. „fapte” conține doar cheile exacte din date, adică textul din stânga semnului „=”, FĂRĂ „=” și FĂRĂ valoare. Corect: "fapte": ["macro.scor", "azi.vix"]. Greșit: "fapte": ["macro.scor = 62,4"]. Cel mult 4 chei pe punct; fiecare punct are cel puțin o cheie.
7. Informațiile din titlurile de știri apar DOAR în „cauze”, cu „titlu” copiat literal dintr-un titlu din date (textul de după „Tn =”). Textul cauzei spune doar ce spune titlul, fără să adauge sectoare, active sau legături care nu sunt în titlu. Fără titlu potrivit, nu scrii cauza. În rezumat și în puncte nu folosești titlurile.
8. Numele piețelor, indicilor, indicatorilor și sectoarelor le scrii exact ca în date (de ex. „BET (prin ETF TVBETETF)”, „Nasdaq Composite”), fără prescurtări inventate.
9. „de_urmarit” conține doar publicări din secțiunea calendar, cu data și numele exact ca acolo.
10. Randamentul și prețul unei obligațiuni merg invers. Scrii „randamentele cresc” sau „randamentele scad”, nu „titlurile de stat urcă” când randamentele cresc.
11. „contradictii”: semnalele din date care se bat cap în cap (de ex. scor macro favorabil, dar piață îngustă). Listă goală dacă nu există.
12. Scurt, pentru telefon: rezumat de 3 propoziții; 3–5 puncte, fiecare de cel mult 2 propoziții; cel mult 2 contradicții și 3 cauze.
Răspunzi doar în JSON, după schema dată."""


def build_user_prompt(snapshot):
    """Mesajul utilizatorului: data, apoi datele paginii (secțiuni, calendar, titluri)."""
    head = f"Datele paginii Piață globală din {snapshot.date or 'N/A'}:" + "\n\n"
    return head + snapshot.to_prompt_text() + (
        "\n\nScrie interpretarea după reguli: rezumat, puncte (cu fapte), contradicții, de urmărit (din calendar), "
        "cauze (doar cu titlu citat).")


@dataclass
class FieldIssue:
    """Numerele fără acoperire dintr-un câmp: `where` (de ex. „puncte[2].text”), textul câmpului, tokenii."""
    where: str
    text: str
    tokens: list


@dataclass
class SenseIssue:
    """O afirmație cu sensul contrazis de date: unde și valorile din date."""
    where: str
    details: list


@dataclass
class Verification:
    answer: dict                                      # răspunsul de afișat (cauzele neverificate scoase)
    number_issues: list = field(default_factory=list)  # FieldIssue
    bad_fact_keys: list = field(default_factory=list)  # (unde, cheie)
    points_without_facts: list = field(default_factory=list)  # indicii punctelor fără nicio cheie validă
    too_many_facts: list = field(default_factory=list)  # (unde, câte chei) peste MAX_FACTS
    causes_dropped: list = field(default_factory=list)  # cauzele scoase (titlu necitat literal)
    watch_flagged: list = field(default_factory=list)  # indicii din de_urmarit care nu sunt în calendar
    shape_errors: list = field(default_factory=list)   # câmpuri cu tip greșit
    uncited_issues: list = field(default_factory=list)  # FieldIssue: pe pagină, dar nu în secțiunile citate (J4)
    sense_issues: list = field(default_factory=list)   # SenseIssue: sensul lățimii contrazice semnul din date

    @property
    def n_uncovered(self):
        return sum(len(i.tokens) for i in self.number_issues)

    @property
    def ok(self):
        return not (self.number_issues or self.bad_fact_keys or self.points_without_facts or self.too_many_facts
                    or self.causes_dropped or self.watch_flagged or self.shape_errors or self.sense_issues)

    def uncited_note(self):
        """Nota informativă J4 sau None. Nu intră în insignă."""
        n = sum(len(i.tokens) for i in self.uncited_issues)
        return f"{n} numere există pe pagină, dar nu în secțiunile citate la punctul lor" if n else None

    def badge(self):
        """Textul insignei: „✅ ...” sau „⚠️ ...” cu fiecare problemă numărată."""
        if self.ok:
            return "✅ toate numerele verificate în datele paginii"
        parts = []
        if self.number_issues:
            parts.append(f"{self.n_uncovered} numere fără acoperire")
        if self.sense_issues:
            parts.append(f"{len(self.sense_issues)} afirmații cu sensul contrazis de date")
        if self.bad_fact_keys:
            parts.append(f"{len(self.bad_fact_keys)} chei inexistente")
        if self.points_without_facts:
            parts.append(f"{len(self.points_without_facts)} puncte fără fapte")
        if self.too_many_facts:
            parts.append(f"{len(self.too_many_facts)} puncte cu peste {MAX_FACTS} chei")
        if self.causes_dropped:
            parts.append(f"{len(self.causes_dropped)} cauze fără titlu verificat (ascunse)")
        if self.watch_flagged:
            parts.append(f"{len(self.watch_flagged)} evenimente care nu sunt în calendar")
        if self.shape_errors:
            parts.append(f"{len(self.shape_errors)} câmpuri cu format greșit")
        return "⚠️ " + " · ".join(parts)


def _as_list(value, where, errors):
    if value is None:
        return []
    if not isinstance(value, list):
        errors.append(where)
        return []
    return value


def _as_dict(value, where, errors):
    if not isinstance(value, dict):
        errors.append(where)
        return None
    return value


def _as_str(value, where, errors):
    if value is None:
        return ""
    if not isinstance(value, str):
        errors.append(where)
        return ""
    return value


def _headline_numbers(title):
    """Numerele dintr-un titlu citat: acoperă doar textul cauzei care îl citează."""
    return [c[0] for tok in extract_numbers(title) for c in tok.candidates]


_TITLE_LABEL = re.compile(r"^\s*T\d{1,2}\s*=\s*")     # „T2 = titlul”, cum apar titlurile în prompt


_VALUE_SUFFIX = "_valoare"


def _resolve_key(key, pack):
    """Cheia din date pentru cheia scrisă de model: fără „_valoare” în plus când doar cheia de bază există."""
    base = key.removesuffix(_VALUE_SUFFIX)
    return base if key not in pack and base in pack else key


def _calendar_match(item, calendar):
    ev = normalize_quote(item.get("eveniment", "")).lower()
    when = normalize_quote(item.get("data", ""))
    for c in calendar:
        name = normalize_quote(c["eveniment"]).lower()
        if name and ev and (name in ev or ev in name) and (not when or when == normalize_quote(c["data"])):
            return True
    return False


def validate_answer(data, snapshot):
    """Verificarea răspunsului JSON față de instantaneu. Întoarce `Verification` cu răspunsul de afișat."""
    facts_shown = snapshot.facts()
    pack = fact_pack(facts_shown)
    allowed = tuple(snapshot.allowed)
    errors = []
    v = Verification(answer={}, shape_errors=errors)

    def check(where, text, extra=()):
        missing = verify_numbers(text, pack, allowed=allowed + tuple(extra))
        if missing:
            v.number_issues.append(FieldIssue(where, text, missing))
        wrong = width_sense_issues(text, facts_shown) + small_cap_issues(text, facts_shown)
        if wrong:
            v.sense_issues.append(SenseIssue(where, wrong))

    def check_cited(where, text, keys):
        sections = {k.split(".", 1)[0] for k in keys}     # și o cheie greșită arată secțiunea potrivită
        cited = {k: x for k, x in pack.items() if k.split(".", 1)[0] in sections}
        on_page = {t.start for t in verify_numbers(text, pack, allowed=allowed)}   # deja în number_issues
        loose = [t for t in verify_numbers(text, cited, allowed=allowed) if t.start not in on_page]
        if loose:
            v.uncited_issues.append(FieldIssue(where, text, loose))

    rezumat = _as_str(data.get("rezumat"), "rezumat", errors)
    check("rezumat", rezumat)
    v.answer["rezumat"] = rezumat

    points = []
    for i, p in enumerate(_as_list(data.get("puncte"), "puncte", errors)):
        p = _as_dict(p, f"puncte[{i}]", errors)
        if p is None:
            continue
        tema = _as_str(p.get("tema"), f"puncte[{i}].tema", errors)
        text = _as_str(p.get("text"), f"puncte[{i}].text", errors)
        facts = [_resolve_key(str(k), pack) for k in _as_list(p.get("fapte"), f"puncte[{i}].fapte", errors)]
        check(f"puncte[{i}].tema", tema)
        check(f"puncte[{i}].text", text)
        check_cited(f"puncte[{i}].text", text, facts)
        good = [k for k in facts if k in pack]
        v.bad_fact_keys += [(f"puncte[{i}]", k) for k in facts if k not in pack]
        if not good:
            v.points_without_facts.append(i)
        if len(facts) > MAX_FACTS:
            v.too_many_facts.append((f"puncte[{i}]", len(facts)))
        points.append({"tema": tema, "text": text, "fapte": facts})
    v.answer["puncte"] = points

    contra = []
    for i, c in enumerate(_as_list(data.get("contradictii"), "contradictii", errors)):
        c = _as_dict(c, f"contradictii[{i}]", errors)
        if c is None:
            continue
        text = _as_str(c.get("text"), f"contradictii[{i}].text", errors)
        facts = [_resolve_key(str(k), pack) for k in _as_list(c.get("fapte"), f"contradictii[{i}].fapte", errors)]
        check(f"contradictii[{i}].text", text)
        check_cited(f"contradictii[{i}].text", text, facts)
        v.bad_fact_keys += [(f"contradictii[{i}]", k) for k in facts if k not in pack]
        if len(facts) > MAX_FACTS:
            v.too_many_facts.append((f"contradictii[{i}]", len(facts)))
        contra.append({"text": text, "fapte": facts})
    v.answer["contradictii"] = contra

    watch = []
    for i, w in enumerate(_as_list(data.get("de_urmarit"), "de_urmarit", errors)):
        w = _as_dict(w, f"de_urmarit[{i}]", errors)
        if w is None:
            continue
        item = {"data": _as_str(w.get("data"), f"de_urmarit[{i}].data", errors),
                "eveniment": _as_str(w.get("eveniment"), f"de_urmarit[{i}].eveniment", errors)}
        check(f"de_urmarit[{i}]", f"{item['data']} {item['eveniment']}")
        item["in_calendar"] = _calendar_match(item, snapshot.calendar)
        if not item["in_calendar"]:
            v.watch_flagged.append(i)
        watch.append(item)
    v.answer["de_urmarit"] = watch

    causes = []
    source = "\n".join(snapshot.headlines)
    for i, c in enumerate(_as_list(data.get("cauze"), "cauze", errors)):
        c = _as_dict(c, f"cauze[{i}]", errors)
        if c is None:
            continue
        text = _as_str(c.get("text"), f"cauze[{i}].text", errors)
        title = _TITLE_LABEL.sub("", _as_str(c.get("titlu"), f"cauze[{i}].titlu", errors))
        if not snapshot.headlines or verify_quotes([title], source):
            v.causes_dropped.append({"text": text, "titlu": title})
            continue
        check(f"cauze[{i}].text", text, extra=_headline_numbers(title))
        causes.append({"text": text, "titlu": title})
    v.answer["cauze"] = causes
    return v


def _issues_dict(issues):
    return [{"unde": i.where, "numere": [t.text for t in i.tokens]} for i in issues]


def build_record(snapshot, raw_answer, verification, model, wall_s=None, total_s=None, prompt_tokens=None,
                 output_tokens=None, tokens_per_s=None, generated=None):
    """Înregistrarea unei generări (H5), gata de `json.dumps`. Aceeași formă din aplicație și din unealtă."""
    return {"prompt_version": PROMPT_VERSION, "model": model, "generat": generated,
            "ceas_s": None if wall_s is None else round(wall_s, 2), "total_s": total_s,
            "tokeni_intrare": prompt_tokens, "tokeni_iesire": output_tokens, "token_s": tokens_per_s,
            "raspuns_brut": raw_answer, "raspuns_afisat": verification.answer, "insigna": verification.badge(),
            "verificare": {"ok": verification.ok, "fara_acoperire": _issues_dict(verification.number_issues),
                           "necitate": _issues_dict(verification.uncited_issues),
                           "sens_contrazis": [{"unde": i.where, "in_date": i.details}
                                              for i in verification.sense_issues]},
            "instantaneu": snapshot.to_dict()}


def snapshot_from_json(text):
    """Instantaneul dintr-un fișier salvat: fie `PageSnapshot.to_json`, fie o înregistrare `build_record`."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("fișierul nu conține un instantaneu")
    return PageSnapshot.from_dict(data["instantaneu"] if isinstance(data.get("instantaneu"), dict) else data)


def highlight_uncovered(text, tokens):
    """Textul, scăpat pentru HTML, cu numerele fără acoperire în `<mark>`. Pentru afișarea cu `unsafe_allow_html`."""
    out, pos = [], 0
    for tok in sorted(tokens, key=lambda t: t.start):
        if tok.start < pos:
            continue
        end = text.find(tok.text, tok.start)
        if end != tok.start:          # tokenul nu e exact la poziție (text modificat): nu se marchează
            continue
        out.append(html.escape(text[pos:tok.start]))
        out.append(f"<mark>{html.escape(tok.text)}</mark>")
        pos = tok.start + len(tok.text)
    out.append(html.escape(text[pos:]))
    return "".join(out)
