"""Sensul afirmațiilor modelului despre lățimea pieței: „RSP a rămas în urma SPY” față de semnul din date. Pur.

De ce: `llm_guard` compară numerele fără semn, deci „a rămas în urma SPY cu 6,7 pp” trece și când RSP e ÎNAINTE cu
6,7 pp. La proba din 23.12.2026 un model a inversat sensul în 3 texte din 3, cu verificarea ✅.

Se verifică doar perechile `PAIRS`. O afirmație = un cuvânt de sens (în urmă, înaintea, a depășit ...), cu subiectul
= ultimul ETF numit înainte, în aceeași propoziție. Semnul se ia din orizontul al cărui număr e citat; fără număr,
din orizontul numit („12 luni”); altfel e greșită doar dacă ambele orizonturi o contrazic. Când propoziția nu e
clară, nu se semnalează nimic: verificarea prinde inversările explicite, nu garantează sensul întregului text.

`small_cap_issues` (24.12.2026): RSP e S&P 500 cu ponderi egale, nu „companiile mici”; pentru ele există IWM. În 3 din
11 texte reale, „RSP a depășit SPY” a devenit „companiile mici rezistă mai bine”, cu IWM în urma SPY.
"""
import re
import unicodedata

from analytics.llm_guard import extract_numbers

HORIZONS = ("3_luni", "12_luni")
PAIRS = {"RSP": "latime.rsp_spy_diferenta_", "IWM": "latime.iwm_spy_diferenta_"}

_SENTENCE = re.compile(r"[.;!?](?=\s|$)|\n")
_TICKER = re.compile(r"\b(RSP|IWM|SPY|S&P 500)\b")
_AHEAD = r"inaintea?|depas\w+|supraperform\w+|bate|batut|mai bine decat|peste (?=SPY|S&P)"
_BEHIND = r"in urma|subperform\w+|mai slab decat|sub (?=SPY|S&P)"
_CLAIM = re.compile(rf"\b(?:(?P<sus>{_AHEAD})|(?P<jos>{_BEHIND}))", re.IGNORECASE)
_NEXT_IS_SPY = re.compile(r"\W*(?:(?:lui|fata de|ETF-ului)\s+)?(?:SPY|S&P 500)\b", re.IGNORECASE)
_NEGATED = re.compile(r"\bnu\s+(?:\w+\s+){0,2}$", re.IGNORECASE)


def _plain(text):
    """Fără diacritice; „în urmă” și „în urma” devin la fel."""
    text = unicodedata.normalize("NFKD", text.replace("−", "-"))
    return "".join(c for c in text if not unicodedata.combining(c))


def _numbers(text):
    return [c for tok in extract_numbers(text or "") for c in tok.candidates[:1]]


def _differences(facts, prefix):
    """`{orizont: (valoare cu semn, zecimale, textul afișat)}`, fără lipsuri și fără zero."""
    out = {}
    for h in HORIZONS:
        shown = facts.get(prefix + h)
        nums = _numbers(shown)
        if nums and nums[0][0] != 0:
            out[h] = (*nums[0], shown)
    return out


def _relevant(segment, diffs):
    """Orizonturile la care se referă segmentul și dacă numărul lor e citat."""
    nums = _numbers(segment)
    cited = [h for h, (v, d, _) in diffs.items() if any(nd == d and abs(abs(n) - abs(v)) < 1e-9 for n, nd in nums)]
    if cited:
        return cited, True
    named = [h for h in diffs if re.search(rf"\b{h.split('_')[0]} luni", segment)]
    return named or list(diffs), False


def width_sense_issues(text, facts):
    """Afirmațiile din `text` contrazise de date: listă de texte scurte cu valoarea din date
    (de ex. „RSP / SPY pe 3 luni: +6,7 pp”). Listă goală = nicio contradicție găsită."""
    issues = []
    for sentence in _SENTENCE.split(_plain(text or "")):
        claims = list(_CLAIM.finditer(sentence))
        for i, m in enumerate(claims):
            tickers = list(_TICKER.finditer(sentence, 0, m.start()))
            if not tickers or _NEGATED.search(sentence[:m.start()]):
                continue
            subject = tickers[-1].group(1)
            end = claims[i + 1].start() if i + 1 < len(claims) else len(sentence)
            after = sentence[m.end():end]
            if subject in PAIRS:
                etf, versus_spy = subject, bool(_NEXT_IS_SPY.match(after))
                other = next((t for t in _TICKER.finditer(after) if t.group(1) in PAIRS), None)
                if other:                                   # de aici vorbește despre alt ETF
                    after = after[:other.start()]
            else:                                           # „SPY a rămas în urma RSP”: subiectul e inversat
                other = re.match(r"\W*(?:lui\s+)?(RSP|IWM)\b", after)
                if not other:
                    continue
                etf, versus_spy = other.group(1), True
            diffs = _differences(facts, PAIRS[etf])
            horizons, cited = _relevant(after, diffs)
            if not horizons or not (versus_spy or cited):   # „în urma datelor” = din cauza datelor
                continue
            ahead = bool(m.group("sus")) == (subject in PAIRS)
            wrong = [h for h in horizons if (diffs[h][0] > 0) != ahead]
            if len(wrong) == len(horizons):
                issues += [f"{etf} / SPY pe {h.replace('_', ' ')}: {diffs[h][2]}" for h in wrong]
    return list(dict.fromkeys(issues))


_SMALL = re.compile(r"\b(?:(?:companii\w*|firme\w*|piete\w*|actiuni\w*|capitalizari\w*)\s+(?:mai\s+)?mici|small[- ]?caps?)\b"
                    r"(?!(?:\s+si\s+mijlocii)?\s+(?:din|ale|ale lui)\s+(?:S&P 500|indice))", re.IGNORECASE)


def small_cap_issues(text, facts):
    """Concluzii despre companiile mici trase din RSP și contrazise de IWM: valorile IWM din date
    (de ex. „IWM (companii mici) / SPY pe 3 luni: -0,5 pp”). Listă goală = nicio contradicție găsită.

    Se semnalează doar când propoziția numește RSP, nu și IWM, iar RSP și IWM au semne opuse față de SPY pe toate
    orizonturile la care se referă propoziția. „Companiile mai mici din S&P 500” e corect și nu se semnalează."""
    rsp, iwm = _differences(facts, PAIRS["RSP"]), _differences(facts, PAIRS["IWM"])
    issues = []
    for sentence in _SENTENCE.split(_plain(text or "")):
        first = re.search(r"\bRSP\b", sentence)
        small = _SMALL.search(sentence, first.end()) if first else None
        if not small or re.search(r"\bIWM\b", sentence) or _NEGATED.search(sentence[:small.start()]):
            continue
        horizons, _ = _relevant(sentence, rsp)
        if horizons and all(h in iwm and (iwm[h][0] > 0) != (rsp[h][0] > 0) for h in horizons):
            issues += [f"IWM (companii mici) / SPY pe {h.replace('_', ' ')}: {iwm[h][2]}" for h in horizons]
    return list(dict.fromkeys(issues))
