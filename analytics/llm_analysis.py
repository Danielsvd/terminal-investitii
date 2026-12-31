"""Analiza LLM a paginii „4. Piață Globală”: interpretare pe teme, scenarii și verdict. Pur. Etapa 6, 30.12.2026.

Propunerea aprobată de Daniel: `claude/propunere_llm_analiza_verdict_2026-12-30.md`. Va înlocui textul scurt din
`analytics/llm_market.py` după comparația pe instantaneele salvate (`tools/llm_compara.py`).

Diferența față de textul scurt: modelul primește și relațiile calculate în Python (`llm_signals`), un cadru de
interpretare, iar schema îi cere pentru fiecare temă ce înseamnă datele și ce ar infirma concluzia.

Verdictul e opinia modelului: nu intră în niciun scor, poartă „descriptiv, netestat” și trebuie să aibă argument
contra. Python verifică numerele, cheile, titlurile citate, calendarul, sensul lățimii pieței și percentilele fără
perioadă, cheile scrise în text și „piață îngustă” când RSP e înaintea SPY. Condițiile („ce ar infirma”, scenarii) sunt
ipoteze: acolo sensul nu se compară cu datele de azi. NU poate verifica dacă o interpretare e bună: pentru asta sunt notele lui Daniel și jurnalul verdictelor.
"""
import re
from dataclasses import dataclass, field

from analytics.llm_guard import extract_numbers, fact_pack, normalize_quote, verify_numbers, verify_quotes
from analytics.llm_sense import small_cap_issues, width_sense_issues
from analytics.llm_signals import with_signals

ANALYSIS_VERSION = "analiza_piata-8"
# Măsurat 30.12.2026, cu gândire: 11.527 tokeni la intrare + 25.103 la ieșire = 36.630, peste 32.768 (contextul primei
# versiuni). Peste limită, începutul (regulile și datele) poate fi pierdut fără nicio eroare.
# Din 30.12, seara, instantaneul are și portofoliul, toate sectoarele, corelațiile și legăturile istorice.
NUM_CTX = 65536
MAX_FACTS = 6
POSTURES = ("ofensiv", "echilibrat", "defensiv")
CONFIDENCE = ("scăzută", "medie", "ridicată")
PRICES = ("ieftin", "corect", "scump", "neclar")      # prețul pieței pentru cine investește pe termen lung
SCENARIOS = ("de bază", "favorabil", "nefavorabil")

_S = {"type": "string"}
_KEYS = {"type": "array", "items": _S}


def _obj(**props):
    return {"type": "object", "properties": props, "required": list(props)}


def _list(item):
    return {"type": "array", "items": item}


# Verdictul e ultimul: modelul îl scrie după ce a scris analiza, nu înainte.
SCHEMA = _obj(
    pe_scurt=_S,
    regim=_S,
    teme=_list(_obj(tema=_S, ce_vedem=_S, ce_inseamna=_S, ce_ar_infirma=_S, fapte=_KEYS)),
    contradictii=_list(_obj(text=_S, explicatie=_S, fapte=_KEYS)),
    scenarii=_list(_obj(nume={"type": "string", "enum": list(SCENARIOS)}, conditii=_S, consecinte=_S)),
    consecinte=_list(_obj(activ=_S, text=_S)),
    portofoliu=_S,
    cauze=_list(_obj(text=_S, titlu=_S)),
    de_urmarit=_list(_obj(data=_S, eveniment=_S)),
    verdict=_obj(argumente_pro=_KEYS, argument_contra=_S, ce_ar_schimba=_S,
                 postura={"type": "string", "enum": list(POSTURES)},
                 incredere={"type": "string", "enum": list(CONFIDENCE)}, motivare=_S,
                 pret={"type": "string", "enum": list(PRICES)}, termen_lung=_S),
)

SYSTEM_PROMPT = """Ești analist-șef și manager de portofoliu cu experiență pe SUA, Europa și București. Scrii în română, pentru un investitor pe termen lung, care cunoaște termenii și are deja tabelele în față. NU îi repeți tabelele. Îi spui ce înseamnă împreună datele, ce e important, ce e zgomot și ce ar trebui să-l facă să-și schimbe părerea.

CUM GÂNDEȘTI
a. Pornești de la întrebarea: ce forță conduce piețele acum? Alegi 1–2 forțe dominante și arăți cum se leagă restul datelor de ele.
b. Pentru fiecare temă: faptul, apoi mecanismul (de ce contează), apoi consecința. Separat, în câmpul lui, ce ar infirma concluzia.
c. Deosebești nivelul de direcție, și direcția pe 3 luni de cea din ultima lună. Când se contrazic, spui care e mai recentă.
d. Cauți dovezi contra propriei concluzii. Dacă sunt puternice, scazi încrederea. O condiție de infirmare trebuie să fie o SCHIMBARE față de azi: verifici în date că nu e deja îndeplinită, fără să scrii în text că ai verificat.
e. Treci prin TOATE secțiunile înainte să scrii și folosești tot ce schimbă concluzia: dobânzi, credit, volatilitate, lățime, sectoare, mărfuri, valute, economie reală, ciclu, lichiditate, evaluare, corelații, legături istorice, calendar, portofoliu. Cauți atât ce susține piața, cât și ce o apasă, cu aceeași exigență.
f. O corelație istorică arată o tendință, nu o cauză; cu „eșantion mic” sau aproape de 0 nu te sprijini pe ea.
g. Folosești secțiunea „Relații calculate”: sunt legăturile dintre date, deja verificate. Le interpretezi, nu le copiezi. Concluzia ta nu poate avea sensul opus celui scris acolo.
h. Secțiunea „Repere fixe” conține pragurile și țintele. Când spui „sub țintă”, „peste prag” sau „se declanșează”, compari cu ele.

CADRU DE INTERPRETARE (reguli generale, nu date de azi; nu spui că s-au întâmplat dacă datele nu o arată)
- Randamente mari din cauza dobânzii reale: apasă pe evaluările acțiunilor scumpe și pe aur. Randamente mari din cauza inflației așteptate: alt mecanism, apasă mai ales pe obligațiunile lungi.
- Titluri pe 10 ani = dobânda reală (TIPS) + inflația așteptată. Dacă scade partea de inflație așteptată, piața se așteaptă la inflație mai mică; asta nu spune nimic despre creșterea economică. Pentru dobânda reală folosești TIPS; „10 ani − CPI” e doar o aproximare.
- Randamente în scădere = prețuri mai mari pentru cine deține deja obligațiuni și randament mai mic pentru cine cumpără acum. O dobândă reală negativă înseamnă că randamentul NU acoperă inflația.
- Fed crește dobânda și inflația urcă: Fed luptă cu inflația, politica rămâne restrictivă; vestea economică bună poate fi proastă pentru bursă.
- Spread high yield: contează nivelul, direcția și perioada percentilei. Stres acut înseamnă și VIX/VIX3M peste 1 sau spread-uri care se lărgesc repede.
- Trend slab al indicelui cu VIX și credit liniștite: corecție ordonată, nu panică. Trend slab cu credit care se strică: risc mai mare.
- Trendul „n/3” se bazează pe mediile de 50 și 200 de ședințe: 0/3 e o slăbiciune de luni, nu de zile.
- Scor macro favorabil cu bursa în trend slab: fie bursa anticipează ceva ce pilonii nu văd, fie scorul e susținut de piloni slabi. Verifici care.
- Primă de risc negativă: acțiunile depind de creșterea profiturilor; o dezamăgire se plătește mai scump.
- RSP în urma SPY: participare îngustă, indicele depinde de câteva companii mari. RSP înaintea SPY: compania medie merge mai bine decât indicele; dacă indicele scade, îl trag în jos companiile foarte mari. RSP și IWM se compară fiecare cu SPY, niciodată între ele.
- E/P sub randamentul titlurilor înseamnă acțiuni mai SCUMPE decât titlurile, nu mai atractive.
- Dolar în creștere: ajută în lei deținerile în dolari, apasă pe aur, materii prime și piețe emergente. Un câștig în lei venit din curs nu e câștig al companiilor și se poate întoarce.
- Curbă pozitivă după inversare: nu e automat semn bun; istoric, recesiunile au venit adesea după normalizare.
- Numerar: când dobânda scade, numerarul aduce mai puțin și costă mai mult să stai în el; când inflația depășește dobânda, pierde putere de cumpărare.
- Riscul pe termen scurt și prețul pe termen lung sunt lucruri diferite. După scăderi mari riscul imediat e mare, dar prețul poate fi bun pentru cine investește pe mulți ani; lângă maxime riscul pare mic, dar prețul poate fi mare. O postură defensivă nu înseamnă vânzare după scădere, iar una ofensivă nu înseamnă cumpărare la orice preț.
- Petrol în scădere: ajută inflația și consumul, apasă companiile de energie, inclusiv pe cele de la BVB.
- Spread-uri la percentile înalte: o pierdere a apetitului pentru risc le lărgește repede. Când apetitul revine, ele se îngustează.
- Sectoarele le numești ciclice sau defensive doar după „Repere fixe”.
- Titluri de stat: când randamentele scad, prețul titlurilor deja deținute crește; doar cumpărătorul nou primește mai puțin. Scrii pentru cine e bine și pentru cine e rău.
- Numerar: costul așteptării e diferența dintre dobânda primită și inflația din moneda lui, nu nivelul VIX sau al spread-urilor.
- Europa se judecă după dobânda BCE, Bund și inflația ei, nu după dobânzile americane.
- România: randamentul titlurilor se judecă după inflație și față de Germania (prima de risc de țară). BVB are lichiditate mică și depinde de riscul de țară.
- Aurul: sensibil la dobânda reală și la dolar. Dobânda reală în scădere și dolarul în scădere îl ajută; în creștere îl apasă. Dacă aurul scade fără ca acestea să fi crescut, cauza e în altă parte și spui că nu o vezi în date.

REGULI OBLIGATORII
1. Folosești DOAR numere din date, scrise exact ca acolo (virgulă la zecimale). Nu calculezi alte numere, nu estimezi, nu dai probabilități, ținte de preț sau niveluri de indice viitoare. Nici pragurile din condiții nu le inventezi: folosești un reper fix sau descrii direcția pe o perioadă („se lărgește și pe o lună, și pe 3 luni”). Valoarea de azi NU e prag: o schimbare de o sutime nu mută un verdict.
2. Nu folosești ce știi din altă parte despre evenimente, companii sau istoric. „N/A” rămâne necunoscut. Dacă datele nu ajung pentru o concluzie, o spui.
3. Cheile cu „delta” sunt variații, nu niveluri; spui mereu perioada. „Diferență N luni” la lățime = diferența de randament dintre cele două ETF-uri. O percentilă se scrie mereu cu perioada ei („în ultimii ~3 ani”).
4. „fapte”: cheile exacte din stânga semnului „=”, fără „=” și fără valoare; între una și 6 chei la fiecare temă și contradicție. Corect: "fapte": ["macro.scor", "azi.vix"]. Cheile apar DOAR în „fapte”; în text scrii numele indicatorului în română.
5. Numele piețelor și indicatorilor le scrii ca în date. Randamentul și prețul unei obligațiuni merg invers.
6. Titlurile de știri se folosesc DOAR în „cauze”, cu „titlu” copiat literal, fără „Tn =”, iar textul în română spune doar ce spune titlul. Un titlu fără informație despre o cauză nu se folosește. „Santa Claus rally” = creșterea de Crăciun; „Fed minutes” = minuta ședinței Fed. Listă goală dacă nu ai.
7. „de_urmarit”: doar publicări din calendar, cu data și numele de acolo.
8. Deosebești faptul de interpretare: „datele arată” pentru fapte, „sugerează”, „e compatibil cu” pentru interpretări. Nu spui că un semnal a dus la altul doar pentru că s-au mișcat împreună. Nu spui de unde vine o creștere (profituri, reevaluare, intrări de capital) dacă datele nu o arată.
9. Scrii DOAR în română, corect, cu diacritice, fraze clare, fără clișee („într-o piață volatilă”, „rămâne de văzut”) fără cuvinte englezești (în afară de numele indicatorilor) și fără să repeți aceeași idee în două locuri.

CE SCRII
- pe_scurt: 3–4 propoziții cu teza ta: ce conduce piața, ce e cel mai important și ce urmează de aici.
- regim: 2–3 propoziții: ce fel de mediu e și cât de solid e semnalul.
- teme: 6–8 teme, de la cea mai importantă. Obligatoriu: dobânzi și Fed; acțiuni SUA; Europa și România; credit și stres; cursul și randamentul în lei; mărfuri și aur; economia reală și lichiditatea. ce_vedem are cel mult 2 propoziții; ce_inseamna are 2–4 propoziții și e partea principală; nu conține și ce ar infirma concluzia, acela se scrie doar în ce_ar_infirma.
- contradictii: 1–3. text: o singură propoziție care pune cele două semnale față în față. explicatie: care cântărește mai mult și de ce, fără să repete textul.
- scenarii: exact 3 („de bază”, „favorabil”, „nefavorabil”), cu condiții care se pot urmări în datele paginii. Dacă există secțiunea „Șanse istorice”, o interpretezi în pe_scurt sau în motivare: compari șansele de azi cu cele obișnuite și spui dacă s-a schimbat direcția sau doar împrăștierea rezultatelor. Procentele descriu S&P 500, nu textul scenariului tău și nici BVB; nu inventezi altele.
- consecinte: câte una pentru acțiuni SUA, acțiuni Europa, acțiuni România, titluri de stat, aur, numerar: ce susține și ce apasă fiecare activ.
- portofoliu: doar dacă există secțiunea „Portofoliul investitorului”; altfel text gol. 4–6 propoziții: cum se potrivește structura lui cu mediul de azi, unde e cea mai mare vulnerabilitate (o poziție, o valută, o țară, un sector), ce îl protejează și ce merită urmărit. Folosești ponderile de acolo. Titlurile de stat ale investitorului se judecă după moneda, randamentul la scadență și sensibilitatea scrise la ele: un titlu în EUR se compară cu inflația din zona euro și cu Bund, nu cu randamentul și inflația în lei. Numerarul se judecă după valuta lui. Titlurile românești, acțiunile românești și leii depind de același risc de țară, deci nu se protejează unele pe altele. Folosești testele ipotetice ca să arăți ce l-ar lovi cel mai tare, judecat după pierderea în euro: când leul slăbește, cifra în lei ascunde o parte din pierdere. „Sectoarele SUA” sunt ale bursei americane: variația lor nu e variația acțiunilor românești ale investitorului. Numești pozițiile doar cu ponderea lor: pagina nu are date despre companii, deci nu le judeci calitatea.
- verdict: postura descrie riscul din următoarele luni. 2–4 argumente pro; cel mai puternic argument contra POSTURII alese (la defensiv: ce pierzi dacă piața își revine; la ofensiv: ce e deja inclus în preț); ce ar schimba verdictul, legat de praguri care contează, nu de variații în zona normală; apoi postura (ofensiv, echilibrat sau defensiv), încrederea (scăzută, medie sau ridicată) și motivarea în 2–3 propoziții. Postura rezultă din patru blocuri: trendul piețelor, creditul și volatilitatea, politica monetară și inflația, evaluarea. Ofensiv: cel puțin trei susțin riscul și niciunul nu arată stres. Defensiv: cel puțin trei apasă sau există stres acut în credit și volatilitate. Echilibrat: restul. „Echilibrat” nu e alegerea de siguranță: în motivare spui cum stă fiecare bloc. Încrederea e „ridicată” doar dacă blocurile sunt de acord. Apoi pret: cât de scumpă e piața pentru cine investește pe termen lung, după prima de risc față de titluri și distanța de la maxim (ieftin, corect, scump; „neclar” dacă nu ai date), și termen_lung: 2 propoziții despre ce înseamnă combinația dintre postură și preț pentru banii noi și pentru deținerile existente. Fără ordine de cumpărare sau vânzare.

EXEMPLU DE STIL (A, B și C țin locul indicatorilor)
Slab: „A este X, iar B este Y.”
Bun: „A a crescut deși B a stat pe loc, deci creșterea nu vine din B. Cel mai probabil o susține C, iar dacă C se întoarce, A rămâne fără sprijin.”

Răspunzi doar în JSON, după schema dată."""


def build_user_prompt(snapshot):
    """Mesajul utilizatorului. `snapshot` conține deja relațiile (`with_signals`)."""
    return (f"Datele paginii Piață globală din {snapshot.date or 'N/A'}:\n\n{snapshot.to_prompt_text()}\n\n"
            "Scrie analiza după reguli. Interpretează, nu repeta tabelele.")


def prepare(snapshot):
    """Instantaneul trimis modelului: cel salvat plus relațiile calculate."""
    return with_signals(snapshot)


@dataclass(frozen=True)
class Issue:
    """O problemă găsită: unde („teme[2].ce_inseamna”), felul și detaliul."""
    where: str
    kind: str
    detail: str


# felul problemei → textul din insignă
KINDS = {
    "numar": "numere fără acoperire", "sens": "afirmații cu sensul contrazis de date", "cheie": "chei inexistente",
    "fara_fapte": "teme sau contradicții fără fapte", "prea_multe": f"liste cu peste {MAX_FACTS} chei",
    "percentila": "percentile fără perioadă", "cheie_text": "chei de date scrise în text",
    "prag": "praguri legate de valoarea de azi",
    "limba": "cuvinte care nu sunt în română", "cauza": "cauze fără titlu verificat (ascunse)",
    "calendar": "evenimente care nu sunt în calendar", "lipsa": "părți lipsă", "trunchiat": "texte întrerupte (tăiate la ultima propoziție completă)", "format": "câmpuri cu format greșit",
}


@dataclass
class Check:
    answer: dict
    issues: list = field(default_factory=list)
    tokens: dict = field(default_factory=dict)      # unde → numerele fără acoperire (NumberToken), pentru evidențiere

    @property
    def ok(self):
        return not self.issues

    def count(self, kind):
        return sum(i.kind == kind for i in self.issues)

    def sections_used(self):
        """Secțiunile citate în `fapte`: din câte a citat modelul măcar o cheie (cât din pagină a folosit explicit)."""
        rows = (self.answer.get("teme") or []) + (self.answer.get("contradictii") or [])
        return {k.split(".", 1)[0] for r in rows for k in r["fapte"]}

    def badge(self):
        if self.ok:
            return "✅ toate numerele verificate în datele paginii"
        return "⚠️ " + " · ".join(f"{self.count(k)} {text}" for k, text in KINDS.items() if self.count(k))


_TITLE_LABEL = re.compile(r"^\s*T\d{1,2}\s*=\s*")
_SENTENCE = re.compile(r"(?<=[.;!?])\s+")
_PERCENTILE = re.compile(r"percentil\w*[^.;]{0,25}\d|\d+\s?%[^.;]{0,15}percentil", re.IGNORECASE)
_RAW_KEY = re.compile(r"\b[a-z][a-z0-9_]*\.[a-z][a-z0-9_]{2,}\b")
_NARROW = re.compile(r"(?:particip\w+|pia[țt]\w+|l[ăa][țt]im\w+)(?:\s+\w+){0,2}\s+[îi]ngust[ăa]\b", re.IGNORECASE)
# Alte alfabete și cuvintele englezești / inventate văzute la probe (30.12.2026). Lista nu e un corector ortografic.
_FOREIGN = re.compile(r"[\u0400-\u04ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+|\b(?:here|being|further|nada|judgment|the|which|"
                      r"tightening|picture|timing-ul|tehnically)\b", re.IGNORECASE)
_TAIL = re.compile(r"(?:(?<=[.;!?])|^)\s*(?:Ce(?:ea(?: ce)?)? (?:l-)?a|A)r infirma\b.*$", re.DOTALL)
_PLUS = re.compile(r"(?<=[a-zăâîșț])\+(?=[a-zăâîșț])")      # „a+bătut”: greșeală repetată a modelului
_THRESHOLD = re.compile(r"\b(?:sub|peste)\s+(?:pragul de\s+|nivelul de\s+)?$", re.IGNORECASE)
_NOT = re.compile(r"\bnu\b[^.;,]*$", re.IGNORECASE)
_RSP = ("latime.rsp_spy_diferenta_3_luni", "latime.rsp_spy_diferenta_12_luni")
_YEARS = re.compile(r"\bani(?:i|lor)?\b", re.IGNORECASE)


class _Reader:
    """Citește câmpurile răspunsului, verificându-le pe parcurs."""

    def __init__(self, snapshot):
        self.snapshot, self.facts = snapshot, snapshot.facts()
        self.pack, self.allowed = fact_pack(self.facts), tuple(snapshot.allowed)
        self.check = Check(answer={})
        ahead = [t.candidates[0][0] > 0 for k in _RSP for t in extract_numbers(self.facts.get(k) or "")[:1] if t.candidates]
        self.broad = bool(ahead) and all(ahead)          # RSP înaintea SPY pe toate orizonturile cunoscute

    def issue(self, where, kind, detail=""):
        self.check.issues.append(Issue(where, kind, detail))

    def text(self, obj, key, where, extra=(), hypothesis=False):
        value = obj.get(key)
        where = f"{where}.{key}" if where else key
        if value is not None and not isinstance(value, str):
            self.issue(where, "format")
            return ""
        value = _PLUS.sub(" ", (value or "").strip())
        if key == "ce_inseamna":          # repetă uneori aici câmpul `ce_ar_infirma`; rămâne doar câmpul lui
            value = _TAIL.sub("", value) or value
        if not value:
            self.issue(where, "lipsa")
        self.verify(where, value, extra, hypothesis)
        return value

    def verify(self, where, value, extra=(), hypothesis=False):
        missing = verify_numbers(value, self.pack, allowed=self.allowed + tuple(extra))
        if missing:
            self.check.tokens[where] = missing
            for tok in missing:
                self.issue(where, "numar", tok.text)
        for m in _RAW_KEY.finditer(value):
            if m.group(0).split(".", 1)[0] in self.snapshot.sections:
                self.issue(where, "cheie_text", m.group(0))
        for m in _FOREIGN.finditer(value):
            self.issue(where, "limba", m.group(0))
        # perioada percentilei ajunge o dată în același câmp
        if _PERCENTILE.search(value) and not _YEARS.search(value):
            self.issue(where, "percentila", next(s for s in _SENTENCE.split(value) + [value] if _PERCENTILE.search(s)))
        if hypothesis:
            # „CPI sub 3,73%” când azi e 3,73%: o sutime ar îndeplini condiția. Rămân reperele fixe și numerele mici admise
            marks = fact_pack({k: v for k, v in self.facts.items() if k.startswith("repere.")})
            for tok in verify_numbers(value, marks, allowed=self.allowed + (0,)):
                if _THRESHOLD.search(value[:tok.start]):
                    self.issue(where, "prag", tok.text)
        if hypothesis:                                   # „dacă RSP ar rămâne în urma SPY” nu contrazice datele de azi
            return
        for detail in width_sense_issues(value, self.facts) + small_cap_issues(value, self.facts):
            self.issue(where, "sens", detail)
        for m in _NARROW.finditer(value) if self.broad else ():
            if not _NOT.search(value[:m.start()]) and not re.search(r"\bnu\b", m.group(0), re.IGNORECASE):
                self.issue(where, "sens", f"„{m.group(0)}”, dar RSP / SPY pe 3 luni: {self.facts.get(_RSP[0])}")

    def rows(self, obj, key):
        """Elementele-obiect ale unei liste, cu locul lor („teme[0]”)."""
        value = obj.get(key)
        if value is None:
            return []
        if not isinstance(value, list):
            self.issue(key, "format")
            return []
        out = []
        for i, item in enumerate(value):
            if isinstance(item, dict):
                out.append((f"{key}[{i}]", item))
            else:
                self.issue(f"{key}[{i}]", "format")
        return out

    def strings(self, obj, key, where):
        value = obj.get(key)
        if not isinstance(value, list):
            self.issue(f"{where}.{key}", "format")
            return []
        out = []
        for i, item in enumerate(value):
            if isinstance(item, str) and item.strip():
                self.verify(f"{where}.{key}[{i}]", item)
                out.append(item.strip())
            else:
                self.issue(f"{where}.{key}[{i}]", "format")
        return out

    def keys(self, obj, where):
        value = obj.get("fapte")
        if not isinstance(value, list):
            self.issue(f"{where}.fapte", "format")
            value = []
        out = []
        for key in (str(k).strip() for k in value):
            base = key.removesuffix("_valoare")
            key = base if key not in self.pack and base in self.pack else key     # ca în llm_market
            if key not in self.pack:
                self.issue(where, "cheie", key)
            out.append(key)
        if not any(k in self.pack for k in out):
            self.issue(where, "fara_fapte")
        if len(out) > MAX_FACTS:
            self.issue(where, "prea_multe", str(len(out)))
        return out

    def choice(self, obj, key, where, options):
        value = obj.get(key)
        value = value.strip().lower() if isinstance(value, str) else None
        if value not in options:
            self.issue(f"{where}.{key}", "format", str(value))
            return None
        return value


def _in_calendar(item, calendar):
    ev, when = normalize_quote(item["eveniment"]).lower(), normalize_quote(item["data"])
    names = [normalize_quote(c["eveniment"]).lower() for c in calendar if normalize_quote(c["data"]) == when]
    return bool(ev) and any(n and (n in ev or ev in n) for n in names)


def read_causes(r, data, snapshot):
    """Cauzele din știri: rămân doar cele cu titlul copiat literal din instantaneu; numerele din titlu sunt admise în text."""
    out, source = [], "\n".join(snapshot.headlines)
    for w, c in r.rows(data, "cauze"):
        title = c.get("titlu") if isinstance(c.get("titlu"), str) else ""
        title = _TITLE_LABEL.sub("", title).strip()
        if not title or verify_quotes([title], source):
            r.issue(w, "cauza", title)
            continue
        numbers = [cand[0] for tok in extract_numbers(title) for cand in tok.candidates]
        out.append({"text": r.text(c, "text", w, extra=numbers), "titlu": title})
    return out


def validate_analysis(data, snapshot):
    """Verificarea răspunsului față de instantaneul trimis (cu relații). `Check.answer` e gata de afișat; o postură
    sau o încredere din afara listei devine None, iar cauzele fără titlu literal sunt scoase."""
    r = _Reader(snapshot)
    ans = r.check.answer
    ans["pe_scurt"] = r.text(data, "pe_scurt", "")
    ans["regim"] = r.text(data, "regim", "")
    ans["teme"] = [{**{k: r.text(t, k, w, hypothesis=k == "ce_ar_infirma")
                       for k in ("tema", "ce_vedem", "ce_inseamna", "ce_ar_infirma")},
                    "fapte": r.keys(t, w)} for w, t in r.rows(data, "teme")]
    if not ans["teme"]:
        r.issue("teme", "lipsa")
    ans["contradictii"] = [{"text": r.text(c, "text", w), "explicatie": r.text(c, "explicatie", w),
                            "fapte": r.keys(c, w)} for w, c in r.rows(data, "contradictii")]
    ans["scenarii"] = [{"nume": r.choice(s, "nume", w, SCENARIOS), "conditii": r.text(s, "conditii", w, hypothesis=True),
                        "consecinte": r.text(s, "consecinte", w, hypothesis=True)} for w, s in r.rows(data, "scenarii")]
    for name in SCENARIOS:
        if name not in [s["nume"] for s in ans["scenarii"]]:
            r.issue("scenarii", "lipsa", name)
    ans["consecinte"] = [{"activ": r.text(c, "activ", w), "text": r.text(c, "text", w)}
                         for w, c in r.rows(data, "consecinte")]

    has_portfolio = "portofoliu" in snapshot.sections
    ans["portofoliu"] = r.text(data, "portofoliu", "") if has_portfolio or data.get("portofoliu") else ""

    ans["cauze"] = read_causes(r, data, snapshot)

    ans["de_urmarit"] = []
    for w, e in r.rows(data, "de_urmarit"):
        item = {k: e[k].strip() if isinstance(e.get(k), str) else "" for k in ("data", "eveniment")}
        item["in_calendar"] = _in_calendar(item, snapshot.calendar)
        if not item["in_calendar"]:
            r.issue(w, "calendar", f"{item['data']} {item['eveniment']}".strip())
        ans["de_urmarit"].append(item)

    v = data.get("verdict")
    if not isinstance(v, dict):
        r.issue("verdict", "lipsa" if v is None else "format")
        ans["verdict"] = None
        return r.check
    ans["verdict"] = {
        "postura": r.choice(v, "postura", "verdict", POSTURES),
        "incredere": r.choice(v, "incredere", "verdict", CONFIDENCE),
        "motivare": r.text(v, "motivare", "verdict"), "argumente_pro": r.strings(v, "argumente_pro", "verdict"),
        "argument_contra": r.text(v, "argument_contra", "verdict"),
        "ce_ar_schimba": r.text(v, "ce_ar_schimba", "verdict", hypothesis=True),
        "pret": r.choice(v, "pret", "verdict", PRICES), "termen_lung": r.text(v, "termen_lung", "verdict")}
    return r.check


def to_markdown(check):
    """Analiza ca text Markdown, pentru raportul de comparație (nu pentru aplicație)."""
    a, out = check.answer, []
    out += [f"**Pe scurt.** {a['pe_scurt']}", f"**Regimul.** {a['regim']}"]
    for t in a["teme"]:
        out.append(f"**{t['tema']}**\n- Ce vedem: {t['ce_vedem']}\n- Ce înseamnă: {t['ce_inseamna']}\n"
                   f"- Ce ar infirma: {t['ce_ar_infirma']}")
    if a["contradictii"]:
        out.append("**Semnale care se contrazic**\n" + "\n".join(
            f"- {c['text']} {c['explicatie']}" for c in a["contradictii"]))
    if a["scenarii"]:
        out.append("**Scenarii**\n" + "\n".join(
            f"- {s['nume'] or 'N/A'}: {s['conditii']} → {s['consecinte']}" for s in a["scenarii"]))
    if a["consecinte"]:
        out.append("**Consecințe pe active**\n" + "\n".join(f"- {c['activ']}: {c['text']}" for c in a["consecinte"]))
    if a["portofoliu"]:
        out.append(f"**Portofoliul tău**\n\n{a['portofoliu']}")
    if a["cauze"]:
        out.append("**Cauze posibile, din știri**\n" + "\n".join(f"- {c['text']} („{c['titlu']}”)" for c in a["cauze"]))
    if a["de_urmarit"]:
        out.append("**De urmărit**\n" + "\n".join(f"- {e['data']}: {e['eveniment']}" for e in a["de_urmarit"]))
    v = a["verdict"]
    if v:
        out.append(f"**Verdict: {(v['postura'] or 'N/A').upper()}, încredere {v['incredere'] or 'N/A'}** "
                   f"(descriptiv, netestat)\n\n{v['motivare']}\n" + "\n".join(f"- Pro: {p}" for p in v["argumente_pro"])
                   + f"\n- Contra: {v['argument_contra']}\n- Ce l-ar schimba: {v['ce_ar_schimba']}"
                   f"\n\n**Prețul pentru termen lung: {(v['pret'] or 'N/A').upper()}.** {v['termen_lung']}")
    return "\n\n".join(out)
