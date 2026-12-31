"""Analiza LLM a paginii „2. Analiză Companie”: teze pe teme, scenarii și verdict. Pur. Etapa 6, pasul B2, 31.12.2026.

Propunerea aprobată de Daniel: `claude/propunere_llm_analiza_verdict_2026-12-30.md`, §4 și §5. Datele vin din
`analytics/company_page.py`; verificarea folosește același cititor ca analiza pieței (`llm_analysis`).

Verdictul e opinia modelului: nu intră în niciun scor, poartă „descriptiv, netestat” și se afișează lângă verdictul pe
reguli; o diferență de sens între ele e semnalată (`rule_gap`). Treptele depind de poziție: companie nedeținută =
candidat / de urmărit / de evitat; deținută = de acumulat / de păstrat / de redus. Fără preț țintă și fără probabilități.
"""
from analytics.company_page import RULES_ID, is_owned
from analytics.llm_analysis import CONFIDENCE, KINDS, PRICES, SCENARIOS, _KEYS, _list, _obj, _Reader, _S, read_causes  # noqa: F401  (KINDS: folosit de casetă)

COMPANY_VERSION = "analiza_companie-1"
NEW_VERDICTS = ("candidat", "de urmărit", "de evitat")
OWNED_VERDICTS = ("de acumulat", "de păstrat", "de redus")
SENSE = {"candidat": 1, "de acumulat": 1, "de urmărit": 0, "de păstrat": 0, "de evitat": -1, "de redus": -1}
RULE_SENSE = {"pozitiv": 1, "neutru": 0, "negativ": -1}


def verdicts_for(snapshot):
    """Treptele permise. Poziție necunoscută: treptele pentru o companie nedeținută."""
    return OWNED_VERDICTS if is_owned(snapshot) else NEW_VERDICTS


def schema_for(snapshot):
    # verdictul e ultimul: modelul îl scrie după analiză
    return _obj(
        pe_scurt=_S,
        teme=_list(_obj(tema=_S, ce_vedem=_S, ce_inseamna=_S, ce_ar_infirma=_S, fapte=_KEYS)),
        contradictii=_list(_obj(text=_S, explicatie=_S, fapte=_KEYS)),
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
a. Pornești de la întrebarea: din ce va veni randamentul de aici înainte (creșterea profitului, dividend sau reevaluare) și cât din asta e deja în preț?
b. Pentru fiecare temă: faptul, apoi mecanismul (de ce contează pentru companie), apoi consecința pentru investitor. Separat, în câmpul lui, ce ar infirma concluzia.
c. Baza e analiza fundamentală. Tehnicul spune doar dacă momentul intrării e bun; nu schimbă calitatea companiei și nu se amestecă în aceeași temă.
d. Cauți dovezi contra propriei concluzii. Dacă sunt puternice sau dacă lipsesc date importante, scazi încrederea. O condiție de infirmare trebuie să fie o SCHIMBARE față de azi, nu ceva deja îndeplinit.
e. Treci prin TOATE secțiunile înainte să scrii, inclusiv poziția investitorului și criteriile lui. Cauți cu aceeași exigență ce susține și ce apasă.
f. Folosești secțiunea „Relații calculate”: sunt legături deja verificate. Le interpretezi, nu le copiezi. Concluzia ta nu poate avea sensul opus celui scris acolo.
g. Când spui „mic”, „mare”, „sub prag” sau „peste prag”, compari cu „Repere fixe” sau cu mediana comparabililor.

CADRU DE INTERPRETARE (reguli generale, nu date despre companie; nu spui că s-au întâmplat dacă datele nu o arată)
- E/P sub randamentul titlurilor de stat: prețul se justifică doar prin creștere. Întrebarea e dacă ritmul din trecut o susține.
- P/E mic nu înseamnă ieftin când profitul e la vârf de ciclu (energie, materiale, bănci) sau urmează să scadă. P/E mare nu înseamnă scump când profitul e temporar mic.
- P/E anticipat sub cel curent: analiștii presupun creșterea profitului; e o presupunere, nu un fapt.
- Creșterea acțiunii venită din P/E, nu din profit, se poate întoarce. Cea venită din profit și dividende e mai solidă.
- ROE mare cu ROA mic: vine din îndatorare sau din capital propriu mic (și din răscumpărări), nu neapărat dintr-o afacere mai bună. P/BV foarte mare din același motiv nu e informativ.
- Fluxul de numerar sub profit, repetat: profitul e de calitate slabă. FCF mic din cauza investițiilor mari poate fi bun sau rău, după cât aduc ele.
- Datorie mare e periculoasă când acoperirea dobânzii e mică; aceeași datorie e suportabilă la utilități cu venituri stabile.
- La bănci, asigurători și fonduri, DCF, Altman, Piotroski, datoria netă și FCF nu se aplică. Contează ROE față de costul capitalului și P/BV. „N/A” la ele nu e un semn rău.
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
7. Scrii DOAR în română, corect, cu diacritice, fraze clare, fără clișee, fără cuvinte englezești (în afară de numele indicatorilor) și fără să repeți aceeași idee în două locuri. Nu dai ordine de cumpărare sau vânzare.

CE SCRII
- pe_scurt: 3–4 propoziții cu teza ta: ce fel de companie arată cifrele, ce cere prețul de azi și care e riscul principal.
- teme: 5–7 teme, de la cea mai importantă. Obligatoriu: calitatea afacerii (rentabilitate și marje, față de comparabili); creșterea și sursa randamentului; evaluarea; sănătatea financiară; momentul tehnic. Opțional, doar dacă datele spun ceva: insiderii și fondurile; opțiunile. ce_vedem are cel mult 2 propoziții; ce_inseamna are 2–4 propoziții și e partea principală; ce ar infirma concluzia se scrie doar în ce_ar_infirma.
- contradictii: 1–3. text: o singură propoziție care pune cele două semnale față în față. explicatie: care cântărește mai mult și de ce.
- scenarii: exact 3 („de bază”, „favorabil”, „nefavorabil”), pentru următorii 1–3 ani, cu condiții care se pot urmări în raportări. consecinte: ce s-ar întâmpla cu profitul și cu multiplul, fără cifre noi.
- pozitia: 2–4 propoziții. Dacă e deținută: cât cântărește, cât pierde portofoliul dacă ea scade, dacă se adună cu alte dețineri din același sector sau aceeași valută. Dacă nu e deținută: ce ar adăuga sau ar dubla în portofoliu. Costul mediu nu e argument pentru a păstra sau a vinde. Dacă poziția e necunoscută, spui doar atât.
- de_urmarit: 3–5 lucruri concrete de verificat în următoarele raportări, fiecare într-o propoziție scurtă, fără date calendaristice inventate.
- verdict: 2–4 argumente pro; cel mai puternic argument contra verdictului ales; ce ar schimba verdictul; apoi eticheta, din lista permisă în mesaj; încrederea (scăzută, medie sau ridicată) și motivarea în 2–3 propoziții. Verdictul rezultă din patru blocuri: calitatea, creșterea, evaluarea, sănătatea financiară. „Candidat” sau „de acumulat”: cel puțin trei susțin și evaluarea nu apasă puternic. „De evitat” sau „de redus”: cel puțin două apasă serios sau există risc financiar real. Altfel, treapta din mijloc; aceea nu e alegerea de siguranță: spui cum stă fiecare bloc. La o poziție deținută, o pondere foarte mare poate duce la „de redus” și la o companie bună, dar o spui explicit. Încrederea e „ridicată” doar dacă blocurile sunt de acord și datele sunt complete. pret: cât de scumpă e acțiunea (ieftin, corect, scump; „neclar” dacă modelele se contrazic sau lipsesc). moment_intrare: 1–2 propoziții despre ce spune tehnicul pentru cine ar intra acum, fără niveluri de preț inventate. termen_lung: 2 propoziții despre din ce ar veni randamentul pe mulți ani și ce trebuie să meargă bine.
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
    r = _Reader(snapshot)
    ans = r.check.answer
    ans["pe_scurt"] = r.text(data, "pe_scurt", "")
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
