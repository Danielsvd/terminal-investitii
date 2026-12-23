"""Caseta „Interpretare LLM” din „4. Piață Globală”: HTML-ul răspunsului și afișarea. Etapa 6, Faza 3b.

Textul modelului și titlurile de știri sunt text extern: trec prin `html.escape`. „$” devine entitate, altfel
Markdown-ul din Streamlit citește „$ … $” ca formulă.

Folosirea în pagină: `open_panel` sus (rezervă locul și arată ultima interpretare), `close_panel` la sfârșitul rulării
(pornește generarea cerută, așteaptă și completează locul). Pagina nu așteaptă niciodată modelul ca să se afișeze.
"""
import html

import streamlit as st

from analytics.llm_market import build_user_prompt, highlight_uncovered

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


def header_text(interp):
    day = interp.snapshot.facts().get("azi.vix_data") or interp.snapshot.date or "N/A"   # ultima ședință SUA
    return (f"Interpretare LLM · {interp.model} · generat la {interp.generated:%d.%m %H:%M} · date din {day[:5]} · "
            "descriptiv, netestat")


def render_answer(interp, stale=False):
    """Ultima interpretare: antet, insignă, răspuns, note, datele trimise."""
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


def open_panel(box):
    """Titlul, butonul și locurile rezervate. Cererea se ține în sesiune până la sfârșitul paginii, ca un clic pe
    alt control înainte de pornire să nu o piardă."""
    st.subheader("🧭 Interpretarea paginii (LLM local)")
    st.button("Generează" if box.last is None else "Regenerează", key="llm_market_btn", on_click=_request,
              help="Trimite valorile afișate pe pagină modelului local din Ollama. Python verifică fiecare număr din "
                   "răspuns față de pagină. Textul e descriptiv: nu intră în niciun scor și nu e o recomandare.")
    status, slot = st.empty(), st.empty()
    if box.last is not None:
        with slot.container():
            render_answer(box.last)
    elif not box.running:
        status.caption("Nicio interpretare încă. Pagina se încarcă întâi complet, apoi răspunde modelul.")
    return status, slot


def _same_data(a, b):
    return a.facts() == b.facts() and a.headlines == b.headlines


def close_panel(panel, box, snapshot, job):
    """La sfârșitul paginii: pornește `job(snapshot)` dacă s-a cerut, se reatașează la generarea în curs și afișează
    rezultatul sau motivul eșecului. `snapshot` None = instantaneul nu a putut fi construit."""
    status, slot = panel
    requested = st.session_state.pop(REQUEST_KEY, False)
    if requested and snapshot is None:
        status.warning("Interpretarea nu se poate genera: datele paginii nu au putut fi adunate (vezi jurnalul).")
        return
    if requested:
        box.start(lambda: job(snapshot))
    while box.running:
        # apelul st.* din fiecare secundă lasă o rulare nouă (alt clic) să o oprească pe aceasta; firul continuă
        status.info(f"⏳ Modelul scrie interpretarea ({box.elapsed_s:.0f} s). Poți folosi pagina între timp.")
        box.wait(1.0)
    if box.error:
        status.warning(f"LLM indisponibil acum: {box.error}.")
    elif box.last is not None:
        status.empty()
    if box.last is not None:
        with slot.container():
            render_answer(box.last, stale=snapshot is not None and not _same_data(box.last.snapshot, snapshot))
