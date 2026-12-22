"""Verificarea textului generat de model față de datele aplicației. Pur (fără `st.*`, fără rețea). Etapa 6, Faza 2.

Principiul: Python calculează și decide, LLM-ul doar explică. Orice număr din text trebuie să existe în pachetul
de date; orice citat trebuie să apară literal în sursă. Propunerea: `claude/propunere_llm_local_2026-12-18.md` §3.

Deciziile aprobate de Daniel (21.12.2026):
- G1. Un număr ambiguu („1.234”: 1234 în format RO sau 1,234 în format EN) păstrează ambele citiri; e acoperit
  dacă oricare există în date.
- G2. Se verifică toate numerele, fără excepții implicite. Anii și datele se verifică față de datele din pachet.
  Contextul legitim (de ex. „3 luni”, „S&P 500”, „SMA 50/200”) îl declară explicit apelantul, în `allowed`.
- G3. Fără conversii automate (0,0373 ↔ 3,73%; mld. ↔ unități). Pachetul conține valorile în unitatea afișată.

Toleranța de rotunjire: un număr scris cu d zecimale e acoperit dacă |x − valoare| ≤ 0,5·10⁻ᵈ.
Comparația se face pe valoarea absolută: „a scăzut cu 0,5 pp” e acoperit de o variație de −0,5. Semnul nu e
verificat (limită asumată; un semn greșit trebuie prins la citire).
"""
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime

PROMPT_VERSION = "llm_guard-1"

NA_TEXT = "N/A"

_UNIT = r"(?:%|pp|p\.p\.|mld\.?|mil\.?|tril\.?|mii|K)"      # „K” = mii (J3): „+412K” la NFP, ADP, JOLTS
_ISO_DATE = re.compile(r"(?<![\w.,])(\d{4})-(\d{2})(?:-(\d{2}))?(?![\w.,]?\d)")
_RO_DATE = re.compile(r"(?<![\w.,])(\d{1,2})\.(\d{1,2})\.(\d{4})(?![\w]|[.,]\d)")
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<sign>[-−+])?(?P<num>\d+(?:[.,\u00a0\u202f]\d+)*)"
    r"(?:\s?(?P<unit>" + _UNIT + r"))?(?!\w)"
)


@dataclass(frozen=True)
class NumberToken:
    """Un număr găsit în text. `candidates`: citirile posibile, (valoare, nr. de zecimale scrise).
    `kind`: "number", "year", "date" (zi.lună.an / an-lună-zi), "daymonth" (zi.lună, poate fi și zecimal)."""
    text: str
    start: int
    kind: str
    candidates: tuple = ()
    unit: str | None = None
    when: tuple = ()


def _clean_value(value):
    """None, NaN și infinit → None. Restul rămâne neschimbat."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if not isinstance(value, (str, bool, int, float, date)) and value != value:  # pandas NA / numpy nan
            return None
    except (TypeError, ValueError):
        return None
    return value


def _parse_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    for fmt, length in (("%Y-%m-%d", 10), ("%d.%m.%Y", 10)):
        try:
            return datetime.strptime(text[:length], fmt).date()
        except ValueError:
            continue
    return None


def fact_pack(facts):
    """Pachetul de date trimis modelului: `cheie → {"valoare", "unitate", "data"}`.

    `facts` = dicționar `cheie → valoare` sau `cheie → {"valoare", "unitate"?, "data"?}`. Valorile lipsă
    (None, NaN) rămân None și ajung la model ca „N/A”; nu devin 0. Cheile trebuie să fie text."""
    pack = {}
    for key, raw in facts.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"cheie invalidă în pachetul de date: {key!r}")
        if isinstance(raw, dict):
            value, unit, when = raw.get("valoare"), raw.get("unitate"), raw.get("data")
        else:
            value, unit, when = raw, None, None
        value = _clean_value(value)
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            value = value.item()  # numpy scalar → Python
        when_d = _parse_date(when)
        pack[key.strip()] = {
            "valoare": value,
            "unitate": str(unit) if unit else None,
            "data": when_d.isoformat() if when_d else None,
        }
    return pack


def _fmt_value(value):
    if value is None:
        return NA_TEXT
    if isinstance(value, float):
        return repr(round(value, 6))
    return str(value)


def pack_to_text(pack):
    """Pachetul ca listă de rânduri `cheie = valoare unitate (data)`, cu „N/A” pentru lipsă. Pentru prompt."""
    lines = []
    for key, item in pack.items():
        line = f"{key} = {_fmt_value(item['valoare'])}"
        if item["valoare"] is not None and item["unitate"]:
            line += f" {item['unitate']}"
        if item["data"]:
            line += f" ({item['data']})"
        lines.append(line)
    return "\n".join(lines)


def _groups_ok(groups):
    return 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:])


def parse_number_candidates(num):
    """Citirile posibile ale unui șir de cifre și separatori: listă de (valoare, zecimale). Listă goală dacă
    șirul nu e un număr valid în niciun format."""
    num = num.replace("\u202f", "\u00a0")
    if "\u00a0" in num:
        parts = num.split("\u00a0")
        tail = parts[-1]
        dec = None
        for sep in (",", "."):
            if sep in tail:
                tail, dec = tail.split(sep, 1) if tail.count(sep) == 1 else (None, None)
                break
        if tail is None or not _groups_ok(parts[:-1] + [tail]):
            return []
        whole = "".join(parts[:-1]) + tail
        if dec is not None:
            return [(float(f"{whole}.{dec}"), len(dec))]
        return [(float(whole), 0)]
    has_c, has_d = "," in num, "." in num
    if not has_c and not has_d:
        return [(float(num), 0)]
    if has_c and has_d:
        last = max(num.rfind(","), num.rfind("."))
        dec_sep = num[last]
        thou_sep = "." if dec_sep == "," else ","
        int_part, dec = num[:last], num[last + 1:]
        if dec_sep in int_part:
            return []
        groups = int_part.split(thou_sep)
        if not _groups_ok(groups):
            return []
        return [(float(f"{''.join(groups)}.{dec}"), len(dec))]
    sep = "," if has_c else "."
    groups = num.split(sep)
    out = []
    if len(groups) == 2:
        out.append((float(f"{groups[0]}.{groups[1]}"), len(groups[1])))  # zecimal (RO cu „,”, EN cu „.”)
    if _groups_ok(groups) and len(groups) >= 2:
        out.append((float("".join(groups)), 0))                          # separator de mii (G1)
    return out


def extract_numbers(text):
    """Toate numerele din `text`, cu citirile lor posibile. Datele (21.12.2026, 2026-12-21, 2026-11) și anii
    (1900–2100 fără separatori și fără unitate) au tip separat. Cifrele lipite de litere (Q3, DGS10, 10Y) nu
    sunt numere de verificat; excepție „K” (mii), ca în „+412K”."""
    tokens = []
    taken = []

    def free(a, b):
        return all(b <= s or a >= e for s, e in taken)

    for m in _RO_DATE.finditer(text):
        d, mo, y = (int(g) for g in m.groups())
        try:
            when = date(y, mo, d)
        except ValueError:
            continue
        tokens.append(NumberToken(m.group(0), m.start(), "date", when=(when.year, when.month, when.day)))
        taken.append(m.span())
    for m in _ISO_DATE.finditer(text):
        if not free(*m.span()):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        d = int(m.group(3)) if m.group(3) else None
        try:
            date(y, mo, d or 1)
        except ValueError:
            continue
        tokens.append(NumberToken(m.group(0), m.start(), "date", when=(y, mo, d) if d else (y, mo)))
        taken.append(m.span())
    for m in _NUMBER.finditer(text):
        if not free(*m.span()):
            continue
        num, unit = m.group("num"), m.group("unit")
        cands = parse_number_candidates(num)
        if not cands:
            continue
        sign = -1.0 if m.group("sign") in ("-", "−") else 1.0
        cands = tuple((sign * v, d) for v, d in cands)
        kind, when = "number", ()
        if unit is None and num.isdigit() and len(num) == 4 and 1900 <= int(num) <= 2100 and sign > 0:
            kind, when = "year", (int(num),)
        elif unit is None and re.fullmatch(r"\d{1,2}\.\d{1,2}", num):
            day, mon = (int(x) for x in num.split("."))
            if 1 <= day <= 31 and 1 <= mon <= 12:
                kind, when = "daymonth", (mon, day)
        tokens.append(NumberToken(m.group(0).strip(), m.start(), kind, cands, unit, when))
        taken.append(m.span())
    tokens.sort(key=lambda t: t.start)
    return tokens


def _pack_numbers_and_dates(pack):
    values, dates = [], []
    for item in pack.values():
        v = item.get("valoare")
        if isinstance(v, bool):
            pass
        elif isinstance(v, (int, float)):
            if math.isfinite(v):
                values.append(float(v))
        elif isinstance(v, str):
            # numerele afișate în texte din pachet (de ex. „PROFIL 70”) sunt date afișate pe pagină
            for tok in extract_numbers(v):
                values.extend(c[0] for c in tok.candidates)
                if tok.kind == "date":
                    dates.append(tok.when)
        d = _parse_date(item.get("data"))
        if d:
            dates.append((d.year, d.month, d.day))
        dv = _parse_date(v) if isinstance(v, (str, date)) else None
        if dv:
            dates.append((dv.year, dv.month, dv.day))
    return values, dates


def _covered_value(value, decimals, refs):
    tol = 0.5 * 10 ** (-decimals) + 1e-9 * max(1.0, abs(value))
    return any(abs(abs(value) - abs(r)) <= tol for r in refs)


def _covered(tok, values, dates):
    if tok.kind == "date":
        return any(d[: len(tok.when)] == tok.when for d in dates)
    if tok.kind == "year" and any(d[0] == tok.when[0] for d in dates):
        return True
    if tok.kind == "daymonth" and any(len(d) >= 3 and (d[1], d[2]) == tok.when for d in dates):
        return True
    return any(_covered_value(v, dec, values) for v, dec in tok.candidates)


def verify_numbers(text, pack, allowed=()):
    """Numerele din `text` fără acoperire în `pack` (rezultatul lui `fact_pack`) sau în `allowed`.
    Listă goală = toate numerele sunt acoperite."""
    values, dates = _pack_numbers_and_dates(pack)
    values.extend(float(a) for a in allowed)
    return [tok for tok in extract_numbers(text or "") if not _covered(tok, values, dates)]


_QUOTE_MAP = str.maketrans({
    "„": '"', "”": '"', "“": '"', "«": '"', "»": '"', "‟": '"',
    "’": "'", "‘": "'", "‚": "'", "‛": "'",
})


def normalize_quote(text):
    """Normalizarea pentru compararea citatelor: Unicode NFC, ghilimele unificate, spații comprimate.
    Literele mari și mici, punctuația și diacriticele rămân neschimbate."""
    text = unicodedata.normalize("NFC", str(text)).translate(_QUOTE_MAP)
    return " ".join(text.split())


def verify_quotes(quotes, source_text):
    """Citatele care NU apar literal în sursă (după `normalize_quote`). Un citat gol e respins."""
    src = normalize_quote(source_text or "")
    missing = []
    for quote in quotes or []:
        q = normalize_quote(quote) if quote is not None else ""
        if not q or q not in src:
            missing.append(quote)
    return missing
