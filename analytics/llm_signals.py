"""Relațiile dintre datele paginii „4. Piață Globală”, calculate în Python pentru analiza LLM. Pur. Etapa 6, 30.12.2026.

De ce: modelul nu are voie să calculeze, iar pagina îi dă valori izolate, deci textul lui doar le repeta. Aici se
calculează legăturile dintre ele (cât din câștigul în lei vine din curs, scorul fără pilonii discutabili etc.), iar
modelul le interpretează. Intră în instantaneu ca secțiune, deci verificatorul le acoperă ca pe orice valoare.

Se citește textul afișat (`PageSnapshot.facts`), nu o a doua sursă: merge și pe instantaneele salvate mai demult.
Limita: precizia e cea afișată. O relație căreia îi lipsește o intrare nu apare. Nu se introduc praguri noi: se
folosesc semnul valorilor și etichetele deja afișate de pagină.
"""
import math

from analytics.llm_guard import extract_numbers
from analytics.macro import MACRO_NAMES, MACRO_WEIGHTS
from analytics.market_snapshot import PageSnapshot, slug
from data.helpers import ro

SECTION_ID = "relatii"
SECTION_TITLE = "Relații calculate de aplicație din valorile de mai sus"
MARKS_ID = "repere"
MARKS_TITLE = "Repere fixe (praguri și ținte, nu date de azi)"
# Pragurile pe care pagina și glosarul le folosesc deja. La proba din 30.12.2026, fără ele, modelul a scris că o
# inflație de 2,70% e sub ținta BCE, că NFCI în scădere e rău și că regula Sahm se declanșează peste 0.
MARKS = {
    "Ținta de inflație Fed (PCE)": "2%", "Ținta de inflație BCE": "2%", "Ținta de inflație BNR": "2,5% ± 1 pp",
    "VIX": "sub 15 calm, 15–20 normal, 20–30 tensiune, peste 30 frică",
    "VIX / VIX3M": "peste 1 = stres acut pe termen scurt",
    "Regula Sahm": "se declanșează de la 0,50 pp; o valoare pozitivă mai mică nu e semnal de recesiune",
    "CFNAI-MA3": "0 = creștere la trend; sub −0,70 = zona care a însoțit recesiunile",
    "NFCI": "sub 0 = condiții financiare mai relaxate decât media, peste 0 = mai strânse; când SCADE, condițiile se relaxează",
    "Sectoare ciclice": "Tehnologie, Comunicații, Consum Discreționar, Financiar, Industrial, Materiale, Energie",
    "Sectoare defensive": "Utilități, Consum de Bază, Sănătate",
    "Dolarul larg (indicele Fed)": "variația din „Direcția” e în puncte de indice, nu în procente",
    "Trend n/3": "peste SMA 50, peste SMA 200, SMA 50 peste SMA 200",
}
# Pilonii cu metodologia în discuție (M1, M2 din verificarea paginii, 27.12.2026)
DEBATED = ("dolar", "curba")
SCORE_TOLERANCE = 1.0      # pilonii sunt afișați rotunjit la întreg
FOREIGN = ("S&P 500", "Nasdaq Composite", "STOXX Europe 600", "DAX", "Aur (futures)")
US_INDEXES = ("S&P 500", "Nasdaq Composite")
OTHER_INDEXES = ("STOXX Europe 600", "DAX", "BET (prin ETF TVBETETF)")


def _value(text):
    """Primul număr din textul afișat, cu semn; None la lipsă."""
    for tok in extract_numbers(text or ""):
        if tok.candidates:
            return tok.candidates[0][0]
    return None


def _pp(v, sign=True):
    return (f"{ro(v):+.2f}" if sign else f"{ro(v):.2f}") + " pp"


def _pct(v):
    return f"{ro(v):+.1f}%"


def _score_relations(num, facts):
    """Scorul fără pilonii din DEBATED și cât adaugă ei față de neutru. Doar cu toți pilonii prezenți."""
    out, pillars = {}, {}
    for key, name in MACRO_NAMES.items():
        score = num(f"piloni.{slug(name)}_scor")
        if score is None:
            return out
        pillars[key] = score
    total = sum(MACRO_WEIGHTS.values())
    pull = {k: (s - 50.0) * MACRO_WEIGHTS[k] / total for k, s in pillars.items()}
    shown = num("macro.scor")
    if shown is None or abs(50.0 + sum(pull.values()) - shown) > SCORE_TOLERANCE:
        return out                      # pilonii afișați nu dau scorul afișat: nu se construiește nimic pe ei
    rest = [k for k in pillars if k not in DEBATED]
    w = sum(MACRO_WEIGHTS[k] for k in rest)
    without = sum(MACRO_WEIGHTS[k] * pillars[k] for k in rest) / w
    out["Contribuția pilonilor Dolar și Curbă față de neutru (50)"] = (
        f"{ro(sum(pull[k] for k in DEBATED)):+.1f} puncte din {ro(sum(pull.values())):+.1f}; "
        "metodologia acestor doi piloni e în discuție")
    out["Scorul macro fără pilonii Dolar și Curbă"] = f"circa {ro(without):.0f}"
    trend = facts.get("piete.s_p_500_trend")
    if trend and facts.get("macro.eticheta"):
        out["Scorul macro față de trendul bursei"] = (
            f"scor {facts['macro.eticheta']}, S&P 500 trend {trend}; niciun pilon nu măsoară trendul indicelui")
    return out


def _currency_relations(num):
    """Cât din randamentul în lei vine din piață și cât din curs. Ponderea cursului: pe logaritmi (randamentele se
    compun), doar când ambele au ajutat."""
    out = {}
    for name in FOREIGN:
        base = f"randament_lei.{slug(name)}_"
        local, fx, total = (num(base + k) for k in ("randament_local", "efect_curs_fata_de_leu", "randament_in_lei"))
        if None in (local, fx, total) or min(local, fx, total) <= -100:
            continue
        text = f"{_pct(total)} în lei = piața {_pct(local)}, cursul {_pct(fx)}"
        if local > 0 and fx > 0:
            share = math.log1p(fx / 100) / (math.log1p(fx / 100) + math.log1p(local / 100))
            text += f"; cursul explică circa {ro(share * 100):.0f}% din câștig"
        elif local < 0 < fx:
            text += "; piața a pierdut, cursul a compensat " + ("tot" if total >= 0 else "doar o parte")
        elif fx < 0 < local:
            text += "; piața a câștigat, cursul a scăzut din câștig"
        out[f"{name}: piață și curs"] = text
    return out


def _credit_relations(num):
    out = {}
    for name in ("Spread high yield", "Spread investment grade"):
        key = f"stres.{slug(name)}"
        m1 = num(f"{key}_delta_o_luna")
        m3 = num(f"{key}_delta_3_luni")
        if m3 is None and name == "Spread high yield":
            m3 = num("directia.spread_high_yield_delta_3_luni")
        if m1 is not None and m3 is not None and m1 != 0 and m3 != 0:
            if m1 * m3 < 0:
                now = "s-a îngustat, deci tensiunea a slăbit" if m1 < 0 else "s-a lărgit, deci tensiunea crește din nou"
                text = f"pe 3 luni {_pp(m3)}, dar în ultima lună {_pp(m1)}: recent {now}"
            else:
                text = f"pe 3 luni {_pp(m3)} și în ultima lună {_pp(m1)}: " + (
                    "se lărgește pe ambele orizonturi" if m1 > 0 else "se îngustează pe ambele orizonturi")
            out[f"{name}: direcția"] = text
        pct = num(f"{key}_percentila_in_3_ani")
        if pct is not None:
            out[f"{name}: ce înseamnă percentila"] = (
                f"{ro(pct):.0f}% e poziția doar în ultimii ~3 ani (atât publică FRED), nu în istoricul lung; "
                "singură nu arată stres acut")
    return out


def _rate_relations(num):
    out = {}
    t10, d10 = num("dobanzi.sua_titluri_de_stat_10_ani_valoare"), num("dobanzi.sua_titluri_de_stat_10_ani_delta_3_luni_pp")
    r10, dr10 = num("directia.dobanda_reala_10_ani_tips_valoare"), num("directia.dobanda_reala_10_ani_tips_delta_3_luni")
    if t10 is not None and r10 is not None:
        out["Titluri SUA 10 ani: din ce se compun"] = (
            f"dobânda reală {_pp(r10, False)} + inflația așteptată circa {_pp(t10 - r10, False)}")
    if d10 is not None and dr10 is not None:
        out["Titluri SUA 10 ani: ce le-a mișcat în 3 luni"] = (
            f"total {_pp(d10)}: dobânda reală {_pp(dr10)}, inflația așteptată circa {_pp(d10 - dr10)}")
    fed, cpi = num("dobanzi.sua_dobanda_fed_efectiva_valoare"), num("dobanzi.sua_inflatia_cpi_an_an_valoare")
    if fed is not None and cpi is not None:
        gap = fed - cpi
        out["Dobânda Fed minus inflația CPI"] = (
            f"{_pp(gap)}: dobânda Fed e " + ("peste" if gap > 0 else "sub" if gap < 0 else "egală cu") + " inflația curentă")
    dfed, dcpi = num("dobanzi.sua_dobanda_fed_efectiva_delta_3_luni_pp"), num("dobanzi.sua_inflatia_cpi_an_an_delta_3_luni_pp")
    if dfed is not None and dcpi is not None and dfed != 0 and dcpi != 0:
        word = lambda d: "a crescut" if d > 0 else "a scăzut"
        out["Fed și inflația pe 3 luni"] = f"dobânda Fed {word(dfed)} ({_pp(dfed)}), inflația CPI {word(dcpi)} ({_pp(dcpi)})"
    for name in ("S&P 500", "BVB"):
        erp = num(f"prima_risc.{slug(name)}_prima_de_risc_pp")
        if erp:
            out[f"{name} față de titlurile de stat"] = f"profiturile la prețul de azi dau cu {_pp(abs(erp), False)} " + (
                "mai puțin decât titlurile pe 10 ani: acțiunile sunt mai scumpe decât titlurile, prețul se justifică "
                "doar prin creșterea profiturilor" if erp < 0 else
                "mai mult decât titlurile pe 10 ani: acțiunile sunt mai ieftine decât titlurile, înainte de creșterea "
                "profiturilor")
    return out


def _market_relations(num, facts):
    out = {}
    trend = lambda n: facts.get(f"piete.{slug(n)}_trend")
    us, other = [(n, trend(n)) for n in US_INDEXES if trend(n)], [(n, trend(n)) for n in OTHER_INDEXES if trend(n)]
    if us and other:
        show = lambda rows: ", ".join(f"{n} {t}" for n, t in rows)
        lo, hi = max(int(t[0]) for _, t in us), min(int(t[0]) for _, t in other)
        lo2, hi2 = max(int(t[0]) for _, t in other), min(int(t[0]) for _, t in us)
        verdict = ("SUA e mai slabă decât celelalte piețe" if lo < hi else
                   "SUA e mai puternică decât celelalte piețe" if lo2 < hi2 else "fără o separare clară între regiuni")
        out["Trendul pe regiuni"] = f"{show(us)}; {show(other)}: {verdict}"
    rsp, iwm = num("latime.rsp_spy_diferenta_3_luni"), num("latime.iwm_spy_diferenta_3_luni")
    if rsp and iwm:
        out["Lățimea pieței SUA pe 3 luni"] = {
            (True, True): "și RSP, și IWM înaintea SPY: participare largă, scăderea sau creșterea nu ține de câteva companii mari",
            (False, False): "și RSP, și IWM în urma SPY: piața e dusă de companiile mari",
            (True, False): "RSP înaintea SPY, IWM în urma SPY: compania medie din S&P 500 merge mai bine decât indicele, deci "
                           "companiile foarte mari îl trag în jos; participarea NU e îngustă, dar companiile mici rămân în urmă",
            (False, True): "RSP în urma SPY, IWM înaintea SPY: companiile mici merg mai bine decât media indicelui",
        }[(rsp > 0, iwm > 0)] + f" (RSP {ro(rsp):+.1f} pp față de SPY, IWM {ro(iwm):+.1f} pp față de SPY)"
    return out


def _stress_count(facts):
    """Câte dintre măsurile de stres sunt pe roșu, după etichetele paginii (fără praguri noi)."""
    checks = (
        ("VIX", facts.get("azi.vix_stare"), lambda t: t in ("tensiune", "frică")),
        ("VIX / VIX3M", facts.get("stres.vix_vix3m_stare"), lambda t: "tensiune" in t or "stres" in t),
        ("spread high yield pe 3 luni", facts.get("directia.spread_high_yield_efect"), lambda t: t == "nefavorabil"),
        ("condițiile financiare NFCI pe 3 luni", facts.get("directia.chicago_fed_nfci_peste_0_mai_stranse_efect"),
         lambda t: t == "nefavorabil"),
    )
    known = [(name, bad(label.lower())) for name, label, bad in checks if label]
    if len(known) < 3:
        return {}
    red = [n for n, is_red in known if is_red]
    return {"Semne de stres financiar": f"{len(red)} din {len(known)}" + (f" ({', '.join(red)})" if red else "")
            + "; verificate: " + ", ".join(n for n, _ in known)}


def derived_signals(facts):
    """`{eticheta: text}` cu relațiile care se pot calcula din `facts` (`PageSnapshot.facts()`)."""
    num = lambda key: _value(facts.get(key))
    out = {}
    for part in (_score_relations(num, facts), _market_relations(num, facts), _currency_relations(num),
                 _rate_relations(num), _credit_relations(num), _stress_count(facts)):
        out.update(part)
    return out


def with_signals(snapshot):
    """O copie a instantaneului, cu secțiunile `relatii` și `repere` la sfârșit. Originalul nu se modifică."""
    snap = PageSnapshot.from_dict(snapshot.to_dict())
    snap.sections = {k: v for k, v in snap.sections.items() if k not in (SECTION_ID, MARKS_ID)}
    signals = derived_signals(snap.facts())
    if signals:
        snap.add_metrics(SECTION_ID, SECTION_TITLE, signals)
    snap.add_metrics(MARKS_ID, MARKS_TITLE, MARKS)
    return snap
