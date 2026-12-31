"""Caseta LLM din „4. Piață Globală”: HTML-ul răspunsului și afișarea. Etapa 6, Faza 3b; din 30.12.2026 arată
analiza cu verdict (`analytics/llm_analysis.py`), în locul interpretării scurte.

Textul modelului și titlurile de știri sunt text extern: trec prin `html.escape`. „$” devine entitate, altfel
Markdown-ul din Streamlit citește „$ … $” ca formulă.

Folosirea în pagină: `open_panel` sus (rezervă locul și arată ultima interpretare), `close_panel` la sfârșitul rulării
(pornește generarea cerută, așteaptă și completează locul). Pagina nu așteaptă niciodată modelul ca să se afișeze.
"""
import html

import streamlit as st

from analytics import llm_analysis
from analytics.llm_extra import CHANCES_ID, LINKS_ID, MOVES_ID, PORTFOLIO_ID
from analytics.llm_market import build_user_prompt, highlight_uncovered
from analytics.llm_signals import MARKS_ID, SECTION_ID
from analytics.market_snapshot import slug

_NOTE = 'style="color:var(--tk-muted); font-size:13px;"'


def _safe(text):
    return html.escape(str(text)).replace("$", "&#36;")


def answer_html(interp):
    """Răspunsul verificat ca un singur bloc HTML, pe rânduri fără indentare și fără linii goale."""
    v = interp.verification
    ans = v.answer
    tokens = {i.where: i.tokens for i in v.number_issues}

    senses = {i.where: i.details for i in v.sense_issues}

    def txt(where, text):
        out = highlight_uncovered(text, tokens.get(where, [])).replace("$", "&#36;")
        if where in senses:
            out += f'<br><span {_NOTE}>⚠️ Sens contrazis de date: {_safe("; ".join(senses[where]))}</span>'
        return out

    def items(rows):
        return '<ul style="margin:4px 0 12px 0; padding-left:20px;">' + "".join(
            f'<li style="margin-bottom:8px;">{r}</li>' for r in rows) + "</ul>"

    out = [f'<p style="margin:0 0 12px 0;">{txt("rezumat", ans["rezumat"])}</p>']
    if ans["puncte"]:
        out.append(items(f'<b>{txt(f"puncte[{i}].tema", p["tema"])}:</b> {txt(f"puncte[{i}].text", p["text"])}'
                         for i, p in enumerate(ans["puncte"])))
    if ans["contradictii"]:
        out.append("<b>Semnale care se contrazic</b>" + items(
            txt(f"contradictii[{i}].text", c["text"]) for i, c in enumerate(ans["contradictii"])))
    if ans["cauze"]:
        # titlul original sub fiecare cauză: o inversare de sens a modelului se vede imediat
        out.append("<b>Cauze posibile, din știri</b>" + items(
            f'{txt(f"cauze[{i}].text", c["text"])}<br><span {_NOTE}>Titlul original: „{_safe(c["titlu"])}”</span>'
            for i, c in enumerate(ans["cauze"])))
    if ans["de_urmarit"]:
        out.append("<b>De urmărit</b>" + items(
            f'{_safe(w["data"])}: {_safe(w["eveniment"])}' + ("" if w["in_calendar"] else " ⚠️ nu e în calendarul paginii")
            for w in ans["de_urmarit"]))
    return ('<div class="llm-answer" style="font-size:15px; line-height:1.55; overflow-wrap:anywhere;">'
            + "".join(out) + "</div>")


_LIST = 'style="margin:4px 0 12px 0; padding-left:20px;"'
_TONE = {"ofensiv": "up", "echilibrat": "warn", "defensiv": "down", "ieftin": "up", "corect": "warn", "scump": "down",
         "candidat": "up", "de acumulat": "up", "de urmărit": "warn", "de păstrat": "warn", "de evitat": "down", "de redus": "down"}
VERDICT_HELP = ("Postura: cum arată următoarele luni după trend, credit și volatilitate, politica monetară și evaluare. "
                "Prețul: cât de scumpă e piața pentru cine investește pe termen lung. Opinia modelului, netestată; "
                "nu intră în niciun scor și nu e o recomandare de tranzacționare.")


class _Html:
    """Textele analizei ca HTML sigur, cu numerele fără acoperire evidențiate și avertismentele de sens sub text."""

    def __init__(self, check):
        self.tokens, self.senses = check.tokens, {}
        for i in check.issues:
            if i.kind == "sens":
                self.senses.setdefault(i.where, []).append(i.detail)

    def text(self, where, value):
        out = highlight_uncovered(value, self.tokens.get(where, [])).replace("$", "&#36;")
        if where in self.senses:
            out += f'<br><span {_NOTE}>⚠️ Sens contrazis de date: {_safe("; ".join(self.senses[where]))}</span>'
        return out


def _wrap(parts):
    return ('<div class="llm-answer" style="font-size:15px; line-height:1.6; overflow-wrap:anywhere; padding-bottom:14px;">'
            + "".join(parts) + "</div>")


def _bullets(rows):
    return f"<ul {_LIST}>" + "".join(f'<li style="margin-bottom:8px;">{r}</li>' for r in rows) + "</ul>"


def _chip(label, value):
    color = f"var(--tk-{_TONE[value]})" if value in _TONE else "var(--tk-muted)"
    return ('<div style="flex:1 1 150px; min-width:0; border:1px solid var(--tk-border); border-radius:12px; padding:10px 14px;">'
            f'<div style="color:var(--tk-muted); font-size:12px;">{label}</div>'
            f'<div style="color:{color}; font-weight:700; font-size:18px;">{_safe((value or "N/A").upper())}</div></div>')


def verdict_html(check):
    """Partea de sus: verdictul, „pe scurt” și motivele."""
    a, h = check.answer, _Html(check)
    v = a["verdict"]
    out = []
    if v:
        out.append('<div style="display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px;">'
                   + _chip("Postura în lunile următoare", v["postura"]) + _chip("Prețul pentru termen lung", v["pret"])
                   + _chip("Încrederea modelului", v["incredere"]) + "</div>")
    out.append(f'<p style="margin:0 0 12px 0;">{h.text("pe_scurt", a["pe_scurt"])}</p>')
    if v:
        out.append(f'<p style="margin:0 0 6px 0;"><b>De ce:</b> {h.text("verdict.motivare", v["motivare"])}</p>')
        out.append(_bullets([f'✅ {h.text(f"verdict.argumente_pro[{i}]", p)}' for i, p in enumerate(v["argumente_pro"])]
                            + [f'⚠️ <b>Contra:</b> {h.text("verdict.argument_contra", v["argument_contra"])}',
                               f'🔄 <b>Ce l-ar schimba:</b> {h.text("verdict.ce_ar_schimba", v["ce_ar_schimba"])}']))
        out.append(f'<p style="margin:0;"><b>Pe termen lung:</b> {h.text("verdict.termen_lung", v["termen_lung"])}</p>')
    return _wrap(out)


def _chance_line(chances, name):
    text = chances.get(slug(name)) if name else None
    return f'<br><span style="font-weight:600;">📊 {_safe(text)}</span>' if text else ""


def detail_sections(check, chances=None):
    """Restul analizei: listă de (titlu, HTML, deschis implicit). O parte goală nu apare. `chances`: secțiunea cu
    șansele istorice din instantaneu, calculate de Python (`scenario_history.chance_facts`)."""
    chances = chances or {}
    a, h = check.answer, _Html(check)
    out = []
    themes = [f'<p style="margin:0 0 12px 0;"><b>Regimul:</b> {h.text("regim", a["regim"])}</p>']
    for i, t in enumerate(a["teme"]):
        w = f"teme[{i}]"
        themes.append(f'<div style="border-left:3px solid var(--tk-border); padding-left:12px; margin-bottom:16px;">'
                      f'<b>{h.text(w + ".tema", t["tema"])}</b><br><span {_NOTE}>{h.text(w + ".ce_vedem", t["ce_vedem"])}</span><br>'
                      f'{h.text(w + ".ce_inseamna", t["ce_inseamna"])}<br>'
                      f'<span {_NOTE}><b>Ce ar infirma:</b> {h.text(w + ".ce_ar_infirma", t["ce_ar_infirma"])}</span></div>')
    out.append(("🔍 Analiza pe teme", _wrap(themes), True))
    if a["portofoliu"]:
        out.append(("💼 Portofoliul tău în mediul de azi", _wrap([f'<p style="margin:0;">{h.text("portofoliu", a["portofoliu"])}</p>']), True))
    if a["consecinte"]:
        out.append(("🧩 Consecințe pe active", _wrap([_bullets(
            f'<b>{h.text(f"consecinte[{i}].activ", c["activ"])}:</b> {h.text(f"consecinte[{i}].text", c["text"])}'
            for i, c in enumerate(a["consecinte"]))]), False))
    if a["scenarii"]:
        icon = {"de bază": "⚖️", "favorabil": "🟢", "nefavorabil": "🔴"}
        note = "" if not chances else (
            f'<p {_NOTE}>Procentele arată ce a făcut S&amp;P 500 în istoric, nu cât de probabil e textul scenariului. Azi: '
            f'{_safe(chances.get("starea_de_azi"))}. {_safe(chances.get("esantion"))}.</p>')
        out.append(("🧭 Scenarii", _wrap([note, _bullets(
            f'{icon.get(s["nume"], "")} <b>{_safe(s["nume"] or "N/A")}:</b> {h.text(f"scenarii[{i}].conditii", s["conditii"])}'
            f'<br><i>Ce ar însemna:</i> {h.text(f"scenarii[{i}].consecinte", s["consecinte"])}{_chance_line(chances, s["nume"])}'
            for i, s in enumerate(a["scenarii"]))]), False))
    rest = []
    if a["contradictii"]:
        rest.append("<b>Semnale care se contrazic</b>" + _bullets(
            f'{h.text(f"contradictii[{i}].text", c["text"])}<br>{h.text(f"contradictii[{i}].explicatie", c["explicatie"])}'
            for i, c in enumerate(a["contradictii"])))
    if a["cauze"]:
        # indicii afișați pot diferi de cei verificați (cauzele fără titlu sunt scoase): fără evidențiere aici
        rest.append("<b>Cauze posibile, din știri</b>" + _bullets(
            f'{_safe(c["text"])}<br><span {_NOTE}>Titlul original: „{_safe(c["titlu"])}”</span>' for c in a["cauze"]))
    if a["de_urmarit"]:
        rest.append("<b>De urmărit</b>" + _bullets(
            f'{_safe(e["data"])}: {_safe(e["eveniment"])}' + ("" if e["in_calendar"] else " ⚠️ nu e în calendarul paginii")
            for e in a["de_urmarit"]))
    if rest:
        out.append(("📰 Contradicții, știri și calendar", _wrap(rest), False))
    return out


def render_analysis(interp, stale=False):
    """Analiza cu verdict: verdictul și „pe scurt” sus, restul în secțiuni care se deschid."""
    c = interp.verification
    st.caption(header_text(interp).replace("Interpretare LLM", "Analiză LLM"), help=VERDICT_HELP)
    if stale:
        st.caption("ℹ️ Datele paginii s-au schimbat de la generare. Textul descrie datele de atunci.")
    with st.container(border=True):
        st.markdown(verdict_html(c), unsafe_allow_html=True)
    for title, body, opened in detail_sections(c, (interp.snapshot.sections.get(CHANCES_ID) or {}).get("valori")):
        with st.expander(title, expanded=opened):
            st.markdown(body, unsafe_allow_html=True)
    total = len([s for s in interp.snapshot.sections if s != MARKS_ID])
    st.caption(f"{c.badge()}. Secțiuni citate de model la teme și contradicții: {len(c.sections_used() - {MARKS_ID})} din {total}.")
    if interp.save_error:
        st.caption(f"⚠️ Analiza nu a putut fi salvată pe disc ({interp.save_error}).")
    with st.expander("🔎 Datele trimise modelului și verificarea", expanded=False):
        for i in c.issues:
            st.caption(f"⚠️ {i.where} · {llm_analysis.KINDS[i.kind]}" + (f": {i.detail}" if i.detail else ""))
        st.caption("Numere de context admise fără să fie în date: "
                   + ", ".join(str(x) for x in interp.snapshot.allowed) + ".")
        st.code(llm_analysis.build_user_prompt(interp.snapshot), language=None)


def header_text(interp):
    day = interp.snapshot.facts().get("azi.vix_data") or interp.snapshot.date or "N/A"   # ultima ședință SUA
    return (f"Interpretare LLM · {interp.model} · generat la {interp.generated:%d.%m %H:%M} · date din {day[:5]} · "
            "descriptiv, netestat")


def render_answer(interp, stale=False):
    """Ultima interpretare: antet, insignă, răspuns, note, datele trimise."""
    if isinstance(interp.verification, llm_analysis.Check):
        render_analysis(interp, stale)
        return
    v = interp.verification
    st.caption(header_text(interp))
    if stale:
        st.caption("ℹ️ Datele paginii s-au schimbat de la generare. Textul descrie datele de atunci.")
    with st.container(border=True):
        st.markdown(answer_html(interp), unsafe_allow_html=True)
        st.caption(v.badge() + (f". Notă: {v.uncited_note()}" if v.uncited_note() else ""))
    if interp.save_error:
        st.caption(f"⚠️ Interpretarea nu a putut fi salvată pe disc ({interp.save_error}).")
    with st.expander("🔎 Datele trimise modelului", expanded=False):
        st.caption("Numere de context admise fără să fie în date: "
                   + ", ".join(str(a) for a in interp.snapshot.allowed) + ".")
        st.code(build_user_prompt(interp.snapshot), language=None)


REQUEST_KEY = "llm_market_request"


def _request():
    st.session_state[REQUEST_KEY] = True


def reserve_slots():
    """(starea, locul analizei de la încărcare, locul celei noi). Două locuri: un container redesenat în aceeași rulare
    păstrează în browser elementele în plus ale celui vechi (31.12.2026: avertismentele vechi apăreau sub știrile noi)."""
    return st.empty(), st.empty(), st.empty()


def redraw(old, new):
    """Golește analiza veche și întoarce containerul celei noi."""
    old.empty()
    return new.container()


def open_panel(box):
    """Titlul, butonul și locurile rezervate. Cererea se ține în sesiune până la sfârșitul paginii, ca un clic pe
    alt control înainte de pornire să nu o piardă."""
    st.subheader("🧭 Analiza pieței (LLM local)")
    st.button("Generează" if box.last is None else "Regenerează", key="llm_market_btn", on_click=_request,
              help="Trimite modelului local din Ollama valorile de pe pagină, relațiile calculate dintre ele, legăturile "
                   "istorice și structura portofoliului tău (doar procente). Durează în jur de 6 minute. Python verifică "
                   "numerele din răspuns. Textul e descriptiv: nu intră în niciun scor și nu e o recomandare.")
    status, old, new = reserve_slots()
    if box.last is not None:
        with old.container():
            render_answer(box.last)
    elif not box.running:
        status.caption("Nicio analiză încă. Pagina se încarcă întâi complet, apoi modelul lucrează în jur de 6 minute.")
    return status, old, new, box.last


# Secțiunile adăugate doar la cererea analizei: nu există în instantaneul unei rulări obișnuite a paginii
ON_REQUEST = {CHANCES_ID, SECTION_ID, MARKS_ID, PORTFOLIO_ID, LINKS_ID, MOVES_ID}


def _same_data(a, b):
    own = lambda s: {k: v for k, v in s.facts().items() if k.split(".", 1)[0] not in ON_REQUEST}
    return own(a) == own(b) and a.headlines == b.headlines


def wait_job(status, box):
    """Așteaptă generarea în curs, cu timpul afișat."""
    while box.running:
        # apelul st.* din fiecare secundă lasă o rulare nouă (alt clic) să o oprească pe aceasta; firul continuă
        status.info(f"⏳ Modelul analizează datele ({box.elapsed_s:.0f} s din circa 360). Poți folosi aplicația între timp.")
        box.wait(1.0)


def close_panel(panel, box, snapshot, job, enrich=None):
    """La sfârșitul paginii: pornește `job(snapshot)` dacă s-a cerut, se reatașează la generarea în curs și afișează
    rezultatul sau motivul eșecului. `enrich(snapshot)` adaugă datele citite doar la cerere. `snapshot` None = instantaneul nu a putut fi construit."""
    status, old, new, drawn = panel
    requested = st.session_state.pop(REQUEST_KEY, False)
    if requested and snapshot is None:
        status.warning("Interpretarea nu se poate genera: datele paginii nu au putut fi adunate (vezi jurnalul).")
        return
    if requested and not box.running:
        if enrich is not None:
            status.info("⏳ Se citesc portofoliul și legăturile dintre piețe...")
            snapshot = enrich(snapshot)
        box.start(lambda: job(snapshot))
    wait_job(status, box)
    if box.error:
        status.warning(f"LLM indisponibil acum: {box.error}.")
    elif box.last is not None:
        status.empty()
    stale = box.last is not None and snapshot is not None and not _same_data(box.last.snapshot, snapshot)
    if box.last is not None and (stale or box.last is not drawn):
        with redraw(old, new):
            render_answer(box.last, stale=stale)
