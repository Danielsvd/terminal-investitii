"""Analiza LLM a paginii „2. Analiză Companie”: teze pe teme, scenarii și verdict. Pur. Etapa 6, pasul B2, 31.12.2026.

Propunerea aprobată de Daniel: `claude/propunere_llm_analiza_verdict_2026-12-30.md`, §4 și §5. Datele vin din
`analytics/company_page.py`; verificarea folosește același cititor ca analiza pieței (`llm_analysis`).

Verdictul e opinia modelului: nu intră în niciun scor, poartă „descriptiv, netestat” și se afișează lângă verdictul pe
reguli; o diferență de sens între ele e semnalată (`rule_gap`). Treptele depind de poziție: companie nedeținută =
candidat / de urmărit / de evitat; deținută = de acumulat / de păstrat / de redus. Fără preț țintă și fără probabilități.
"""
import re

from analytics.company_page import RULES_ID, is_owned
from analytics.llm_analysis import CONFIDENCE, KINDS, PRICES, SCENARIOS, _KEYS, _list, _obj, _Reader, _S, read_causes  # noqa: F401  (KINDS: folosit de casetă)

COMPANY_VERSION = "analiza_companie-3"
NEW_VERDICTS = ("candidat", "de urmărit", "de evitat")
OWNED_VERDICTS = ("de acumulat", "de păstrat", "de redus")
SENSE = {"candidat": 1, "de acumulat": 1, "de urmărit": 0, "de păstrat": 0, "de evitat": -1, "de redus": -1}
RULE_SENSE = {"pozitiv": 1, "neutru": 0, "negativ": -1}


# Traduceri inventate la prima rulare (31.12.2026): „prețul câștigului e 37,72” în loc de P/E
_INVENTED = re.compile(r"\bpre[țt]ul(?:ui)?\s*/?\s*c[âa][șs]tig\w*(?:\s+anticipat)?|\bpeer\w*|\bmultipl(?:ul|ului)? câștigului|\bmultiplicator\w*", re.IGNORECASE)
_ENDS = re.compile(r"[.!?…](?:[”\")]*)(?=\s|$)")


class _CompanyReader(_Reader):
    """Cititorul pieței, plus două greșeli văzute la companii: texte întrerupte de ghilimele și termeni inventați."""

    def text(self, obj, key, where, extra=(), hypothesis=False):
        value = obj.get(key)
        if isinstance(value, str) and key != "tema":
            fixed = whole_sentences(value)
            if fixed != value.strip():
                self.issue(f"{where}.{key}" if where else key, "trunchiat", value.strip()[len(fixed):].strip()[:80])
                obj = {**obj, key: fixed}
        return super().text(obj, key, where, extra, hypothesis)

    def verify(self, where, value, extra=(), hypothesis=False):
        super().verify(where, value, extra, hypothesis)
        for m in _INVENTED.finditer(value):
            self.issue(where, "limba", m.group(0))


def whole_sentences(text):
    """Textul până la ultima propoziție încheiată, dacă finalul e rupt: ghilimele deschise și neînchise. (Modelul scrie „ și
    închide cu ghilimeaua dreaptă, care în JSON termină câmpul.) Un text cu o singură propoziție rămâne cum e."""
    text = text.strip()
    if text.count("„") <= text.count("”") + text.count('"'):
        return text
    last = None
    for m in _ENDS.finditer(text[:text.rindex("„")]):
        last = m
    return text[:last.end()] if last else text


def verdicts_for(snapshot):
    """Treptele permise. Poziție necunoscută: treptele pentru o companie nedeținută."""
    return OWNED_VERDICTS if is_owned(snapshot) else NEW_VERDICTS


def schema_for(snapshot):
    # verdictul e ultimul: modelul îl scrie după analiză
    return _obj(
        pe_scurt=_S,
        teme=_list(_obj(tema=_S, ce_vedem=_S, ce_inseamna=_S, ce_ar_infirma=_S, fapte=_KEYS)),
        contradictii=_list(_obj(text=_S, explicatie=_S, fapte=_KEYS)),
        criterii=_S,
        scenarii=_list(_obj(nume={"type": "string", "enum": list(SCENARIOS)}, conditii=_S, consecinte=_S)),
        pozitia=_S,
        cauze=_list(_obj(text=_S, titlu=_S)),
        de_urmarit=_KEYS,
        verdict=_obj(argumente_pro=_KEYS, argument_contra=_S, ce_ar_schimba=_S,
                     eticheta={"type": "string", "enum": list(verdicts_for(snapshot))},
                     incredere={"type": "string", "enum": list(CONFIDENCE)}, motivare=_S,
                     pret={"type": "string", "enum": list(PRICES)}, moment_intrare=_S, termen_lung=_S),
    )


SYSTEM_PROMPT = """Ești analist-șef și manager de portofoliu cu experiență pe SUA, Europa și București. Scrii în română, pentru un investitor pe termen lung, care cunoaște termenii și are deja tabelele în față. NU îi repeți tabelele. Îi spui ce fel de companie e, ce plătește la prețul de azi, ce poate merge prost și ce ar trebui să-l facă să-și schimbe părerea.

CUM GÂNDEȘTI
a. Pornești de la întrebarea: din ce va veni randamentul de aici înainte (creșterea profitului, dividend sau reevaluare) și cât din asta e deja în preț? Secțiunea „Aritmetica randamentului” și „Creșterea cerută de preț” răspund cu cifre: teza ta le folosește obligatoriu și compară creșterea necesară cu cea livrată pe 3, 5 și 10 ani.
b. Pentru fiecare temă: faptul, apoi mecanismul (de ce contează pentru companie), apoi consecința pentru investitor. Separat, în câmpul lui, ce ar infirma concluzia.
c. Baza e analiza fundamentală. Tehnicul spune doar dacă momentul intrării e bun; nu schimbă calitatea companiei și nu se amestecă în aceeași temă.
d. Cauți dovezi contra propriei concluzii. Dacă sunt puternice sau dacă lipsesc date importante, scazi încrederea. O condiție de infirmare trebuie să fie o SCHIMBARE față de azi, nu ceva deja îndeplinit.
e. Treci prin TOATE secțiunile înainte să scrii, inclusiv poziția investitorului și criteriile lui. Cauți cu aceeași exigență ce susține și ce apasă.
f. Folosești secțiunea „Relații calculate”: sunt legături deja verificate. Le interpretezi, nu le copiezi. Concluzia ta nu poate avea sensul opus celui scris acolo.
g. Cauți ce s-a schimbat recent: ultimul an față de anii dinainte, rezultatele față de estimări. O medie pe 3 ani poate ascunde un singur an foarte bun.
h. Două cifre diferite pentru același indicator înseamnă metode diferite, nu o contradicție: citești nota („medii pe 3 ani la capete”, „cap la cap”) înainte să tragi o concluzie. Compari doar cifre cu aceeași perioadă, aceeași metodă și același indicator (ritmul veniturilor nu e ritmul profitului pe acțiune).
i. Când spui „mic”, „mare”, „sub prag” sau „peste prag”, compari cu „Repere fixe” sau cu mediana comparabililor.

CADRU DE INTERPRETARE (reguli generale, nu date despre companie; nu spui că s-au întâmplat dacă datele nu o arată)
- E/P sub randamentul titlurilor de stat: prețul se justifică doar prin creștere. Întrebarea e dacă ritmul din trecut o susține.
- E/P față de titluri, DCF și Graham revizuit depind toate de nivelul dobânzilor: când toate trei spun „scump”, nu sunt trei dovezi independente. P/E față de istoricul propriu și față de sector sunt repere separate.
- P/E peste mediana proprie istorică: piața plătește mai mult decât plătea de obicei pentru aceeași companie. Fie s-a schimbat ceva în bine, fie prețul s-a întins.
- Creșterea profitului pe acțiune vine din vânzări, marjă și număr de acțiuni. Cea din vânzări e cea mai durabilă; marja are o limită; răscumpărările la preț mare aduc puțin.
- P/E mic nu înseamnă ieftin când profitul e la vârf de ciclu (energie, materiale, bănci) sau urmează să scadă. P/E mare nu înseamnă scump când profitul e temporar mic.
- P/E anticipat sub cel curent: analiștii presupun creșterea profitului; e o presupunere, nu un fapt.
- Creșterea acțiunii venită din P/E, nu din profit, se poate întoarce. Cea venită din profit și dividende e mai solidă.
- ROA de la Yahoo e calculat din profitul operațional după impozit, iar criteriul Piotroski din profitul net: nu le compari între ele.
- ROE mare cu ROA mic: vine din îndatorare sau din capital propriu mic (și din răscumpărări), nu neapărat dintr-o afacere mai bună. P/BV foarte mare din același motiv nu e informativ.
- Fluxul de numerar sub profit, repetat: profitul e de calitate slabă. FCF mic din cauza investițiilor mari poate fi bun sau rău, după cât aduc ele.
- Datorie mare e periculoasă când acoperirea dobânzii e mică; aceeași datorie e suportabilă la utilități cu venituri stabile.
- La bănci, asigurători și fonduri, DCF, Altman, Piotroski, datoria netă și FCF nu se aplică. Contează ROE față de costul capitalului și P/BV. „N/A” la ele nu e un semn rău.
- DCF-ul paginii are doar 5 ani de creștere, care scade până la ritmul terminal, deci e prudent cu companiile care cresc mult timp.
- DCF depinde de ipoteze. Dacă verdictul se schimbă între combinații vecine, nu susține o concluzie fermă. Creșterea folosită în DCF e aleasă de investitor, nu e o prognoză.
- Ținta analiștilor e opinie, cu tendință spre optimism; nu e argument principal.
- Scorul fundamental pe SUA și UE descrie compania, dar nu a prezis randamentul în test. Pe BVB, treapta a fost testată pe istoric.
- Medianele comparabililor vin din puține companii mari: arată poziția relativă, nu dacă acțiunea e scumpă în absolut. P/E de la București nu se compară direct cu cel din zone cu dobânzi mai mici.
- Cumpărările insiderilor pe piață, mai ales în grup, sunt un semn mai puternic decât vânzările. Vânzările prin plan 10b5-1 nu spun aproape nimic. Rapoartele 13F și Pilon II sunt vechi de câteva luni.
- La BVB lichiditatea e mică, iar statul sau un grup deține des pachetul majoritar: contează politica de dividend și riscul de țară.
- Opțiunile arată cât de mare e mișcarea așteptată, nu direcția.
- O companie bună la preț mare poate fi o investiție slabă; o companie slabă la preț mic poate rămâne slabă.

REGULI OBLIGATORII
1. Folosești DOAR numere din date, scrise exact ca acolo (virgulă la zecimale). Nu calculezi alte numere, nu estimezi, nu dai probabilități, prețuri țintă sau niveluri de preț pentru cumpărare. Nici pragurile din condiții nu le inventezi: folosești un reper fix sau descrii direcția („marja netă scade și în anul următor”). Valoarea de azi NU e prag.
2. Nu folosești ce știi din altă parte despre companie: produse, conducere, concurenți, procese, istoric. Folosești doar datele paginii. „N/A” rămâne necunoscut și îl numești când contează. Dacă datele nu ajung pentru o concluzie, o spui.
3. Spui mereu perioada unei creșteri („pe 5 ani”, „în ultimul an fiscal”). Deosebești profitul din ultimele 12 luni de cel anual.
4. „fapte”: cheile exacte din stânga semnului „=”, fără „=” și fără valoare; între una și 6 chei la fiecare temă și contradicție. Cheile apar DOAR în „fapte”; în text scrii numele indicatorului în română.
5. Titlurile de știri se folosesc DOAR în „cauze”, cu „titlu” copiat literal, fără „Tn =”, iar textul în română spune doar ce spune titlul. Titlurile pot fi despre altă companie: le folosești doar dacă titlul o numește pe aceasta. Listă goală dacă nu ai.
6. Deosebești faptul de interpretare: „datele arată” pentru fapte, „sugerează”, „e compatibil cu” pentru interpretări.
7. Scrii DOAR în română, corect, cu diacritice, fraze clare, fără clișee, fără cuvinte englezești și fără să repeți aceeași idee în două locuri. Numele indicatorilor rămân cele din date: P/E, P/E anticipat, P/BV, PEG, EPS, ROA, ROE, FCF, DCF, EBITDA, RSI. NU le traduci („prețul câștigului” și „multiplicatorul” sunt greșite: scrii P/E). Nu dai ordine de cumpărare sau vânzare.
8. NU folosești ghilimele în niciun text (în afară de „titlu”, copiat literal).
9. Un eveniment din știri apare o singură dată, chiar dacă îl spun mai multe titluri. Un titlu fără informație despre afacere nu se folosește.

CE SCRII
- pe_scurt: 3–4 propoziții cu teza ta: ce fel de companie arată cifrele, ce cere prețul de azi și care e riscul principal.
- teme: 5–7 teme, de la cea mai importantă. Obligatoriu: calitatea afacerii (rentabilitate și marje, față de comparabili); creșterea și din ce vine ea; evaluarea (creșterea cerută de preț, P/E față de istoricul propriu și de sector, ce ar însemna ținta de intrare a investitorului); sănătatea financiară; momentul tehnic. Insiderii, fondurile și opțiunile apar DOAR dacă schimbă ceva în concluzie; o temă care s-ar încheia cu „nu contează” nu o scrii. ce_vedem are cel mult 2 propoziții; ce_inseamna are 2–4 propoziții și e partea principală; ce ar infirma concluzia se scrie doar în ce_ar_infirma.
- contradictii: 1–3. text: o singură propoziție care pune cele două semnale față în față. explicatie: care cântărește mai mult și de ce.
- criterii: 1–2 propoziții: care dintre criteriile minime ale investitorului NU sunt îndeplinite și care dintre ACESTEA contează cu adevărat la companie. Nu le amesteci cu cele îndeplinite.
- scenarii: exact 3 („de bază”, „favorabil”, „nefavorabil”), pentru următorii 5 ani (orizontul aritmeticii), cu condiții care se pot urmări în raportări. consecinte: ce s-ar întâmpla cu profitul și cu P/E, legat de rândul potrivit din „Aritmetica randamentului” (cu cifra lui).
- pozitia: 2–4 propoziții. Dacă e deținută: cât cântărește, cât pierde portofoliul dacă ea scade, dacă se adună cu alte dețineri din același sector sau aceeași valută. Dacă nu e deținută: ce ar schimba o poziție nouă, după rândul calculat; cu cifrele de acolo, comparate cu cea mai mare expunere a portofoliului. Evaluarea și ținta de intrare NU se discută aici. Costul mediu nu e argument pentru a păstra sau a vinde. Dacă poziția e necunoscută, spui doar atât.
- de_urmarit: 3–5 lucruri concrete de verificat în următoarele raportări, fiecare într-o propoziție scurtă, fără date calendaristice inventate.
- verdict: 2–4 argumente pro; argument_contra = cel mai puternic motiv pentru care verdictul ales ar putea fi greșit, deci are sensul OPUS verdictului (la „de urmărit” sau „de evitat”: ce pierzi dacă aștepți; la „candidat” sau „de acumulat”: ce poate merge prost); ce_ar_schimba = cel mult două condiții, una în sus și una în jos, fiecare suficientă singură; apoi eticheta, din lista permisă în mesaj; încrederea (scăzută, medie sau ridicată) și motivarea în 2–3 propoziții. Verdictul rezultă din patru blocuri: calitatea, creșterea, evaluarea, sănătatea financiară. „Candidat” sau „de acumulat”: cel puțin trei susțin și evaluarea nu apasă puternic. „De evitat” sau „de redus”: cel puțin două apasă serios sau există risc financiar real. Altfel, treapta din mijloc; aceea nu e alegerea de siguranță: spui cum stă fiecare bloc. La o poziție deținută, o pondere foarte mare poate duce la „de redus” și la o companie bună, dar o spui explicit. Încrederea e „ridicată” doar dacă blocurile sunt de acord și datele sunt complete. pret: cât de scumpă e acțiunea (ieftin, corect, scump; „neclar” dacă modelele se contrazic sau lipsesc). moment_intrare: 1–2 propoziții despre ce spune tehnicul pentru cine ar intra acum, fără niveluri de preț inventate. termen_lung: 2 propoziții despre din ce ar veni randamentul pe mulți ani și ce trebuie să meargă bine.
- Verdictul pe reguli al aplicației e în date. Nu îl copiezi. Dacă ajungi la alt sens, spui în motivare de ce.

EXEMPLU DE STIL (A, B și C țin locul indicatorilor)
Slab: „A este X, iar B este Y.”
Bun: „A a crescut deși B a stat pe loc, deci creșterea nu vine din B. Cel mai probabil o susține C, iar dacă C se întoarce, A rămâne fără sprijin.”

Răspunzi doar în JSON, după schema dată."""


def build_user_prompt(snapshot):
    owned = is_owned(snapshot)
    state = {True: "Compania E în portofoliul investitorului", False: "Compania NU e în portofoliul investitorului",
             None: "Nu se știe dacă această companie e în portofoliu"}[owned]
    return (f"Datele paginii Analiză companie din {snapshot.date or 'N/A'}:\n\n{snapshot.to_prompt_text()}\n\n"
            f"{state}. Etichete permise la verdict: {', '.join(verdicts_for(snapshot))}.\n"
            "Scrie analiza după reguli. Interpretează, nu repeta tabelele.")


def validate_company(data, snapshot):
    """Verificarea răspunsului față de instantaneul trimis. O etichetă din afara listei permise devine None."""
    r = _CompanyReader(snapshot)
    ans = r.check.answer
    ans["pe_scurt"] = r.text(data, "pe_scurt", "")
    ans["teme"] = [{**{k: r.text(t, k, w, hypothesis=k == "ce_ar_infirma")
                       for k in ("tema", "ce_vedem", "ce_inseamna", "ce_ar_infirma")},
                    "fapte": r.keys(t, w)} for w, t in r.rows(data, "teme")]
    if not ans["teme"]:
        r.issue("teme", "lipsa")
    ans["contradictii"] = [{"text": r.text(c, "text", w), "explicatie": r.text(c, "explicatie", w),
                            "fapte": r.keys(c, w)} for w, c in r.rows(data, "contradictii")]
    has_criteria = "criterii" in snapshot.sections
    ans["criterii"] = r.text(data, "criterii", "") if has_criteria or data.get("criterii") else ""
    ans["scenarii"] = [{"nume": r.choice(s, "nume", w, SCENARIOS), "conditii": r.text(s, "conditii", w, hypothesis=True),
                        "consecinte": r.text(s, "consecinte", w, hypothesis=True)} for w, s in r.rows(data, "scenarii")]
    for name in SCENARIOS:
        if name not in [s["nume"] for s in ans["scenarii"]]:
            r.issue("scenarii", "lipsa", name)
    ans["pozitia"] = r.text(data, "pozitia", "")
    ans["cauze"] = read_causes(r, data, snapshot)
    ans["de_urmarit"] = r.strings(data, "de_urmarit", "raspuns")
    v = data.get("verdict")
    if not isinstance(v, dict):
        r.issue("verdict", "lipsa" if v is None else "format")
        ans["verdict"] = None
        return r.check
    ans["verdict"] = {
        "eticheta": r.choice(v, "eticheta", "verdict", verdicts_for(snapshot)),
        "incredere": r.choice(v, "incredere", "verdict", CONFIDENCE), "pret": r.choice(v, "pret", "verdict", PRICES),
        "argumente_pro": r.strings(v, "argumente_pro", "verdict"),
        "ce_ar_schimba": r.text(v, "ce_ar_schimba", "verdict", hypothesis=True),
        **{k: r.text(v, k, "verdict") for k in ("motivare", "argument_contra", "moment_intrare", "termen_lung")}}
    return r.check


def rule_verdict(snapshot):
    """(eticheta, sensul) verdictului pe reguli din instantaneu; None unde lipsesc."""
    values = (snapshot.sections.get(RULES_ID) or {}).get("valori", {})
    return values.get("verdict"), values.get("sensul")


def rule_gap(check, snapshot):
    """Textul diferenței dintre verdictul modelului și cel pe reguli; None când au același sens sau unul lipsește."""
    v = check.answer.get("verdict") or {}
    label, sense = rule_verdict(snapshot)
    mine, rule = SENSE.get(v.get("eticheta")), RULE_SENSE.get(sense)
    if mine is None or rule is None or mine == rule:
        return None
    side = "mai optimist" if mine > rule else "mai prudent"
    return f"Modelul e {side} decât verdictul pe reguli ({label}). Citește motivarea; niciunul nu îl corectează pe celălalt."
