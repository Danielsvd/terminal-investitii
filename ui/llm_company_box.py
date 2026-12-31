"""Caseta LLM din „2. Analiză Companie”: verdictul, analiza pe teme și poziția. Etapa 6, pasul B3, 31.12.2026.

Aceeași folosire ca `ui/llm_box.py`: `open_panel` sus (rezervă locul, arată ultima analiză a simbolului), `close_panel` la
sfârșitul rulării. Textul modelului și titlurile sunt text extern: trec prin escape (`_Html`, `_safe`).
"""
import streamlit as st

from analytics import llm_company
from analytics.company_page import ARITHMETIC_ID, MARKS_ID, is_owned
from ui.llm_box import _bullets, _chip, _Html, _NOTE, _safe, _wrap, redraw, reserve_slots, wait_job

REQUEST_KEY = "llm_company_request"
VERDICT_HELP = ("Verdictul: ce rezultă din calitatea companiei, creștere, evaluare și sănătatea financiară. Prețul: cât de scumpă "
                "e acțiunea. Opinia modelului, netestată; nu intră în niciun scor și nu e o recomandare de tranzacționare. "
                "„Verdictul pe reguli” e cel din secțiunea „Verdict final”, neschimbat.")


def verdict_html(check, snapshot):
    """Partea de sus: etichetele, teza, motivele și diferența față de verdictul pe reguli."""
    a, h = check.answer, _Html(check)
    v, out = a["verdict"], []
    if v:
        rule, _sense = llm_company.rule_verdict(snapshot)
        out.append('<div style="display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px;">'
                   + _chip("Verdictul modelului", v["eticheta"]) + _chip("Prețul acțiunii", v["pret"])
                   + _chip("Încrederea modelului", v["incredere"]) + _chip("Verdictul pe reguli", rule) + "</div>")
        gap = llm_company.rule_gap(check, snapshot)
        if gap:
            out.append(f'<p {_NOTE}>⚖️ {_safe(gap)}</p>')
    out.append(f'<p style="margin:0 0 12px 0;">{h.text("pe_scurt", a["pe_scurt"])}</p>')
    if v:
        out.append(f'<p style="margin:0 0 6px 0;"><b>De ce:</b> {h.text("verdict.motivare", v["motivare"])}</p>')
        out.append(_bullets([f'✅ {h.text(f"verdict.argumente_pro[{i}]", p)}' for i, p in enumerate(v["argumente_pro"])]
                            + [f'⚠️ <b>Contra:</b> {h.text("verdict.argument_contra", v["argument_contra"])}',
                               f'🔄 <b>Ce l-ar schimba:</b> {h.text("verdict.ce_ar_schimba", v["ce_ar_schimba"])}']))
        out.append(f'<p style="margin:0 0 6px 0;"><b>Momentul intrării (tehnic):</b> '
                   f'{h.text("verdict.moment_intrare", v["moment_intrare"])}</p>')
        out.append(f'<p style="margin:0;"><b>Pe termen lung:</b> {h.text("verdict.termen_lung", v["termen_lung"])}</p>')
    return _wrap(out)


def arithmetic_html(snapshot):
    """Aritmetica randamentului, scrisă de Python (nu de model). None când lipsește din instantaneu."""
    section = snapshot.sections.get(ARITHMETIC_ID)
    if not section:
        return None
    # cheile sunt prescurtate; eticheta lizibilă e la începutul textului
    rows = [_safe(v[:1].upper() + v[1:]) for v in section["valori"].values() if v]
    return _wrap([_bullets(rows), f'<p {_NOTE}>Calculat de aplicație pe 5 ani: (1 + creșterea profitului pe acțiune) × schimbarea '
                                  'P/E, plus dividendul. Aritmetică pe ipoteze, nu o prognoză.</p>'])


def detail_sections(check, snapshot):
    """Restul analizei: listă de (titlu, HTML, deschis implicit). O parte goală nu apare."""
    a, h, out = check.answer, _Html(check), []
    themes = []
    for i, t in enumerate(a["teme"]):
        w = f"teme[{i}]"
        themes.append(f'<div style="border-left:3px solid var(--tk-border); padding-left:12px; margin-bottom:16px;">'
                      f'<b>{h.text(w + ".tema", t["tema"])}</b><br><span {_NOTE}>{h.text(w + ".ce_vedem", t["ce_vedem"])}</span><br>'
                      f'{h.text(w + ".ce_inseamna", t["ce_inseamna"])}<br>'
                      f'<span {_NOTE}><b>Ce ar infirma:</b> {h.text(w + ".ce_ar_infirma", t["ce_ar_infirma"])}</span></div>')
    if themes:
        out.append(("🔍 Analiza pe teme", _wrap(themes), True))
    table = arithmetic_html(snapshot)
    if table:
        out.append(("🧮 Ce trebuie să se întâmple ca prețul să merite", table, True))
    if a.get("criterii"):
        out.append(("📋 Criteriile tale", _wrap([f'<p style="margin:0;">{h.text("criterii", a["criterii"])}</p>']), True))
    if a["pozitia"]:
        title = "💼 Poziția ta" if is_owned(snapshot) else "💼 Locul ei în portofoliul tău"
        out.append((title, _wrap([f'<p style="margin:0;">{h.text("pozitia", a["pozitia"])}</p>']), True))
    if a["scenarii"]:
        icon = {"de bază": "⚖️", "favorabil": "🟢", "nefavorabil": "🔴"}
        out.append(("🧭 Scenarii (până la 5 ani)", _wrap([_bullets(
            f'{icon.get(s["nume"], "")} <b>{_safe(s["nume"] or "N/A")}:</b> {h.text(f"scenarii[{i}].conditii", s["conditii"])}'
            f'<br><i>Ce ar însemna:</i> {h.text(f"scenarii[{i}].consecinte", s["consecinte"])}'
            for i, s in enumerate(a["scenarii"]))]), False))
    rest = []
    if a["contradictii"]:
        rest.append("<b>Semnale care se contrazic</b>" + _bullets(
            f'{h.text(f"contradictii[{i}].text", c["text"])}<br>{h.text(f"contradictii[{i}].explicatie", c["explicatie"])}'
            for i, c in enumerate(a["contradictii"])))
    if a["de_urmarit"]:
        rest.append("<b>De verificat în următoarele raportări</b>" + _bullets(
            h.text(f"raspuns.de_urmarit[{i}]", x) for i, x in enumerate(a["de_urmarit"])))
    if a["cauze"]:
        rest.append("<b>Din știri</b>" + _bullets(
            f'{_safe(c["text"])}<br><span {_NOTE}>Titlul original: „{_safe(c["titlu"])}”</span>' for c in a["cauze"]))
    if rest:
        out.append(("📰 Contradicții, raportări și știri", _wrap(rest), False))
    return out


def _price(snapshot):
    return ((snapshot.sections.get("companie") or {}).get("valori") or {}).get("pret")


def render_analysis(interp, price_now=None):
    c, snap = interp.verification, interp.snapshot
    then = _price(snap)
    st.caption(f"Analiză LLM · {interp.model} · generat la {interp.generated:%d.%m.%Y %H:%M} · preț atunci {then or 'N/A'}"
               + (f", acum {price_now}" if price_now and price_now != then else "") + " · descriptiv, netestat", help=VERDICT_HELP)
    if is_owned(snap) is None:
        st.caption("ℹ️ Portofoliul nu s-a putut citi la generare: verdictul e dat ca pentru o companie nedeținută.")
    with st.container(border=True):
        st.markdown(verdict_html(c, snap), unsafe_allow_html=True)
    for title, body, opened in detail_sections(c, snap):
        with st.expander(title, expanded=opened):
            st.markdown(body, unsafe_allow_html=True)
    total = len([s for s in snap.sections if s != MARKS_ID])
    st.caption(f"{c.badge()}. Secțiuni citate de model: {len(c.sections_used() - {MARKS_ID})} din {total}.")
    if interp.save_error:
        st.caption(f"⚠️ Analiza nu a putut fi salvată pe disc ({interp.save_error}).")
    with st.expander("🔎 Datele trimise modelului și verificarea", expanded=False):
        for i in c.issues:
            st.caption(f"⚠️ {i.where} · {llm_company.KINDS[i.kind]}" + (f": {i.detail}" if i.detail else ""))
        st.caption("Numere de context admise fără să fie în date: " + ", ".join(str(x) for x in snap.allowed) + ".")
        st.code(llm_company.build_user_prompt(snap), language=None)


def _request(symbol, preload=None):
    st.session_state[REQUEST_KEY] = symbol
    if preload is not None:
        preload()


def open_panel(box, symbol, price_now=None, preload=None):
    """Titlul, butonul și locurile rezervate. Cererea ține minte simbolul: schimbarea lui nu pornește altă companie."""
    st.subheader(f"🧭 Analiza companiei {symbol} (LLM local)")
    # etichetă fixă: butonul se desenează înainte de generare, deci „Reanalizează” ar apărea abia la clicul următor
    st.button("Analizează", key="llm_company_btn", on_click=_request, args=(symbol, preload),
              help="Trimite modelului local din Ollama valorile de pe pagină, relațiile calculate dintre ele și poziția ta "
                   "(doar procente). Durează în jur de 7 minute. Python verifică numerele din răspuns. La acțiunile din SUA "
                   "se încarcă și insiderii și deținătorii peste 5%; fondurile 13F intră doar dacă le-ai încărcat înainte.")
    status, old, new = reserve_slots()
    if box.last is not None:
        with old.container():
            render_analysis(box.last, price_now)
    elif not box.running:
        status.caption(f"Nicio analiză pentru {symbol}. Pagina se încarcă întâi complet, apoi modelul lucrează în jur de 7 minute.")
    return status, old, new, box.last


def close_panel(panel, box, symbol, snapshot, job, enrich, price_now=None):
    """La sfârșitul paginii: pornește `job(snapshot)` dacă s-a cerut pentru acest simbol, se reatașează la generarea în
    curs și afișează rezultatul sau motivul eșecului. `enrich(snapshot)` adaugă poziția, citită doar la cerere."""
    status, old, new, drawn = panel
    requested = st.session_state.pop(REQUEST_KEY, None) == symbol
    if requested and snapshot is None:
        status.warning("Analiza nu se poate genera: datele paginii nu au putut fi adunate (vezi jurnalul).")
        return
    if requested and not box.running:
        status.info("⏳ Se citește poziția din portofoliu...")
        snapshot = enrich(snapshot)
        box.start(lambda: job(snapshot))
    wait_job(status, box)
    if box.error:
        status.warning(f"LLM indisponibil acum: {box.error}.")
    elif box.last is not None:
        status.empty()
    if box.last is not None and box.last is not drawn:
        with redraw(old, new):
            render_analysis(box.last, price_now)
