"""Scorul fundamental pentru acțiunile din SUA și UE. Funcții pure (fără st.*, fără rețea).

Structura e aceeași ca la BVB (scorul fundamental = scorul companiei; momentul e separat și,
pe SUA/UE, fără verdict), dar etalonul e absolut, nu relativ la un univers: pragurile vin din
literatură și din convențiile proiectului și sunt NETESTATE pe datele noastre până la testul
istoric. Eticheta o spune.

Companii nefinanciare, trei piloni cu pondere egală (fiecare 0–1, media componentelor cu date):
  Evaluare   (decizia lui Daniel, 14.11.2026) DCF invers pe 10 ani comparat cu creșterea livrată:
             creșterea FCF pe care o cere prețul (5 ani constantă, apoi scade la g în anii 6–10) minus
             CAGR-ul cifrei de afaceri pe ultimii 2–3 ani fiscali (plafonat la 30%). Prețul e scump când
             cere mai mult decât a dovedit compania, nu doar când P/E e mare.
             PEG (P/E ÷ creșterea EPS) intră în notă DOAR când DCF-ul invers nu se poate calcula
             (FCF ≤ 0, DCF neaplicabil, creștere livrată lipsă); altfel e informativ.
             Informative (nu intră în notă): E/P față de AAA (reperul absolut al lui Graham) și
             GN = P/E × P/BV (la răscumpărări masive capitalul contabil e micșorat).
  Calitate   Piotroski F-Score (9 criterii, ultimii doi ani fiscali), pe criteriile evaluabile
  Sănătate   zona Altman, datorie netă / EBITDA, acoperirea dobânzii
Bănci și asigurători (bilanțul lor nu se citește ca al unei companii industriale):
  Evaluare       P/BV față de P/BV justificat = (ROE − g) / (ke − g)
  Rentabilitate  ROE față de costul capitalului propriu ke (CAPM)

O componentă fără date e None și nu intră în medie; nu devine 0. Scorul cere cel puțin
doi piloni cu date; eticheta de profil îi cere pe toți: cu un pilon lipsă scorul se arată ca „PROFIL INCOMPLET”
(decizia din 27.11.2026).

Testul istoric (Faza 3c, tools/backtest_sec.py, pre-înregistrat în tools/univers/varianta_fixata.json): pe membrii
S&P 500 cu situații SEC, verificarea 2020–2026 nu a găsit putere de predicție. Eticheta descrie deci profilul
companiei (PROFIL SOLID / MEDIU / SLAB), nu un verdict de randament (decizia lui Daniel, 01.12.2026).
"""
import math

from analytics.scoring import linear_score
from data.helpers import ro

TERMINAL_GROWTH = 0.02          # g terminal al DCF-ului invers și al P/BV justificat (ca valoarea implicită din calculator)
REVERSE_DCF_BOUNDS = (-0.50, 1.00)
REVERSE_DCF_SCALE = (0.20, 0.0)      # schema veche (5 ani, fără comparație): păstrată doar pentru referință
DCF_YEARS, DCF_HIGH_YEARS = 10, 5    # DCF invers: 5 ani creștere constantă, apoi scade liniar la g în anii 6–10
GROWTH_GAP_SCALE = (0.15, 0.0)       # creștere cerută − creștere livrată: ≥ +15 pp → 0; ≤ 0 pp → 1 (netestat)
DELIVERED_GROWTH_CAP = 0.30          # creșterea livrată peste 30%/an rar se menține 5 ani: se plafonează (netestat)
PEG_SCALE = (3.0, 1.0)               # PEG ≥ 3 → 0; ≤ 1 → 1 (Lynch: PEG ≈ 1 preț corect; netestat)
GN_LIMIT = 22.5                      # Graham: P/E × P/BV ≤ 22,5
GN_WORST = 90.0                      # de 4 ori pragul (de ex. P/E 30 × P/BV 3) → 0; scară logaritmică
GN_UNINFORMATIVE_PBV = 10.0          # peste acest P/BV, GN e marcat „neinformativ” (capital contabil micșorat)
EY_AAA_SCALE = (1.0, 2.0)            # E/P / AAA ≤ 1 → 0; ≥ 2 → 1 (Graham cerea E/P ≥ 2 × AAA)
ND_EBITDA_SCALE = (4.0, 1.0)         # datorie netă / EBITDA ≥ 4 → 0; ≤ 1 → 1
COVERAGE_SCALE = (1.5, 8.0)          # EBIT / dobânzi ≤ 1,5 → 0; ≥ 8 → 1
ALTMAN_SCORE = {"safe": 1.0, "grey": 0.5, "distress": 0.0}
PIOTROSKI_MIN_EVALUABLE = 6
PBV_RATIO_SCALE = (1.3, 0.7)         # P/BV / P/BV justificat ≥ 1,3 → 0; ≤ 0,7 → 1
ROE_SPREAD_SCALE = (-0.05, 0.05)     # ROE − ke: −5 pp → 0; +5 pp → 1
MIN_PILLARS = 2
# Benzile de profil (aceleași praguri 70 / 40 ca fostele FAVORABIL / NEUTRU / NEFAVORABIL). Descriu compania;
# testul SUA 2020–2026 nu le-a confirmat ca semnal de randament (decizia lui Daniel, 01.12.2026).
PROFILE_SOLID, PROFILE_MEDIUM, PROFILE_WEAK = "PROFIL SOLID", "PROFIL MEDIU", "PROFIL SLAB"
PROFILE_BANDS = ((70.0, PROFILE_SOLID, "#3FB950"), (40.0, PROFILE_MEDIUM, "#D29922"), (0.0, PROFILE_WEAK, "#F85149"))
NO_VERDICT_LABEL = "PROFIL INCOMPLET"   # scor cu piloni lipsă (decizia din 27.11): cifra da, eticheta de profil nu
NO_VERDICT_COLOR = "#8B949E"
PROFILE_LABELS = (PROFILE_SOLID, PROFILE_MEDIUM, PROFILE_WEAK, NO_VERDICT_LABEL)

PILLAR_LABELS = {"evaluare": "Evaluare", "calitate": "Calitate", "sanatate": "Sănătate financiară",
                 "rentabilitate": "Rentabilitate"}
# Testul istoric. Primul (tools/backtest_fundamental.py, Yahoo, 57 de companii, 2021–2026) era prea mic. Testul
# definitiv e Faza 3c (tools/backtest_sec.py, 01.12.2026): membrii S&P 500 la fiecare dată (universul C), situații
# din rapoartele SEC, același calcul ca aici, criteriile fixate înainte de verificare (varianta_fixata.json).
#   Construire 2012–2019: IC 12 luni +0,036 (t 2,0), dar în interiorul sectorului ≈ 0 (efect de sector).
#   Verificare 2020-01 – 2026-11 (38.158 de observații): IC −0,003 (t −0,13); cincimea de sus a bătut-o pe cea de jos
#   în 3 din 6 ani; exces median pe benzi: < 40 +1,6%, 40–70 −0,9%, ≥ 70 +0,3% (nemonoton). Respins la toate
#   criteriile (IC > 0 cu t ≥ 2, ≥ 4 din 6 ani, benzi monotone). Pilonii separat: |t| < 1.
TEST_NOTE = ("Scor descriptiv: arată cum stă compania pe evaluare, calitate și sănătate financiară, nu cât va câștiga "
             "acțiunea. Testul istoric (membrii S&P 500 la fiecare dată, situații din rapoartele SEC, același calcul): "
             "pe 2012–2019 corelația scor → randament la 12 luni a fost +0,036, dar venea din alegerea sectoarelor "
             "(în interiorul sectorului ≈ 0); pe 2020–2026, verificarea fixată dinainte (38.158 de observații), "
             "corelația a fost −0,003 (t −0,13), cincimea cu scor mare a bătut-o pe cea cu scor mic în 3 din 6 ani, "
             "iar profilul slab a avut cel mai bun exces median (+1,6%, față de +0,3% la profil solid). "
             "Concluzie: fără putere de predicție. UE: netestat; rezultatul din SUA e doar orientativ.")


def _num(x):
    return x is not None and not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def _pct(x, digits=1):
    return f"{ro(x * 100):+.{digits}f}%" if _num(x) else "N/A"


def _component(label, value_txt, score, text, info=False):
    """info=True: componenta se afișează, dar nu intră în scor (score rămâne None)."""
    return {"label": label, "value": value_txt, "score": None if info else score, "text": text, "info": info}


# --- Evaluare -----------------------------------------------------------------

def _equity_per_share(fcf0, growth, r, g, net_debt, shares, years, high_years=0):
    """Valoarea capitalului pe acțiune din DCF (poate fi negativă).
    high_years = 0: schema din fund.dcf_fcf (creșterea scade liniar din anul 1 până la g în ultimul an).
    high_years > 0: creștere constantă `high_years` ani, apoi scade liniar până la g în anul `years`."""
    fcf, pv = fcf0, 0.0
    step = (g - growth) / (years - 1) if years > 1 else 0.0
    fade = years - high_years
    for t in range(1, years + 1):
        if high_years <= 0:
            gt = growth + step * (t - 1)
        elif t <= high_years:
            gt = growth
        else:
            gt = growth + (g - growth) * (t - high_years) / fade
        fcf *= 1 + gt
        pv += fcf / (1 + r) ** t
    tv = fcf * (1 + g) / (r - g)
    return (pv + tv / (1 + r) ** years - net_debt) / shares


def reverse_dcf_growth(price, fcf0, discount_rate, net_debt, shares, terminal_growth=TERMINAL_GROWTH, years=5,
                       high_years=0):
    """Creșterea FCF din primul an pe care o cere prețul (DCF invers).

    Implicit, aceeași schemă ca DCF-ul din calculator: creșterea scade liniar până la g terminal în anul 5,
    apoi Gordon. Scorul folosește years=10, high_years=5 (vezi _equity_per_share). Se caută prin bisecție creșterea pentru care valoarea pe acțiune = prețul.
    Întoarce {"growth", "bound"}: bound = "low" dacă și cu −50% valoarea depășește prețul,
    "high" dacă nici cu +100% nu ajunge la preț, altfel None. None dacă datele nu permit modelul.
    """
    if not all(_num(x) for x in (price, fcf0, discount_rate, net_debt, shares, terminal_growth)):
        return None
    if price <= 0 or fcf0 <= 0 or shares <= 0 or discount_rate <= terminal_growth:
        return None
    if not (0 <= high_years < years):
        return None
    lo, hi = REVERSE_DCF_BOUNDS
    f = lambda gr: _equity_per_share(fcf0, gr, discount_rate, terminal_growth, net_debt, shares, years,
                                     high_years) - price
    if f(lo) >= 0:
        return {"growth": lo, "bound": "low"}
    if f(hi) <= 0:
        return {"growth": hi, "bound": "high"}
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return {"growth": (lo + hi) / 2, "bound": None}


def gn_score(pe, pbv):
    """(GN, notă 0–1) pentru GN = P/E × P/BV, pe scară logaritmică: ≤ 22,5 → 1, ≥ 90 → 0.
    P/E sau P/BV lipsă ori ≤ 0 (pierdere, capital negativ) → (None, None)."""
    if not (_num(pe) and _num(pbv)) or pe <= 0 or pbv <= 0:
        return None, None
    gn = pe * pbv
    return gn, linear_score(math.log(gn), math.log(GN_WORST), math.log(GN_LIMIT))


def earnings_yield(pe, eps):
    """(E/P, pierdere): E/P = 1 / P/E când P/E > 0. Fără P/E, dar cu EPS ≤ 0 → (None, True):
    compania e pe pierdere, randamentul profitului e negativ. Altfel (None, False) = date lipsă."""
    if _num(pe) and pe > 0:
        return 1.0 / pe, False
    if _num(eps) and eps <= 0:
        return None, True
    return None, False


def earnings_yield_vs_aaa(ey, aaa_pct):
    """(raport E/P / AAA, notă 0–1). aaa_pct e în procente (5,3 = 5,3%). ≤ 1 → 0, ≥ 2 → 1.
    Date lipsă sau AAA ≤ 0 → (None, None)."""
    if not (_num(ey) and _num(aaa_pct)) or aaa_pct <= 0:
        return None, None
    ratio = ey / (aaa_pct / 100)
    return ratio, linear_score(ratio, *EY_AAA_SCALE)


def ey_component(inp):
    """„E/P față de AAA” (criteriul lui Graham pe randament): informativ din 14.11.2026, nu intră în notă.
    E reperul absolut: cât câștigi față de o obligațiune AAA; arată cât de scumpă e toată piața."""
    label = "E/P față de AAA"
    aaa, aaa_label = inp.get("aaa"), inp.get("aaa_label") or "randament AAA"
    ey, loss = earnings_yield(inp.get("pe"), inp.get("eps"))
    if loss:
        return _component(label, "pierdere", None,
                          "E/P față de AAA: compania e pe pierdere în ultimele 12 luni, randamentul profitului e negativ. "
                          "Informativ, nu intră în notă.", info=True)
    if ey is None:
        return _component(label, "N/A", None, "E/P față de AAA: N/A (lipsește P/E). Informativ.", info=True)
    if not _num(aaa) or aaa <= 0:
        return _component(label, "N/A", None, f"E/P față de AAA: N/A ({aaa_label}). Informativ.", info=True)
    ratio, _ = earnings_yield_vs_aaa(ey, aaa)
    rel = "peste" if ratio >= 2 else "sub"
    return _component(label, f"{ro(ratio):.2f}×", None,
                      f"Randamentul profitului E/P = 1 / P/E = {ro(ey * 100):.2f}% față de {ro(aaa):.2f}% ({aaa_label}): "
                      f"{ro(ratio):.2f}×, {rel} pragul lui Graham de 2×. Reper absolut (cât câștigi față de o obligațiune "
                      "AAA), informativ: nu intră în notă; evaluarea se face prin DCF-ul invers față de creșterea livrată.",
                      info=True)


def gn_component(inp):
    """GN = P/E × P/BV, doar informativ (nu intră în scor). Marcat „neinformativ” peste P/BV 10."""
    pe, pbv = inp.get("pe"), inp.get("pbv")
    gn, _ = gn_score(pe, pbv)
    if gn is None:
        return _component("GN (Graham)", "N/A", None,
                          "GN = P/E × P/BV: N/A (P/E sau P/BV lipsă sau negativ: pierdere ori capital propriu negativ). "
                          "Informativ, nu intră în scor.", info=True)
    if pbv > GN_UNINFORMATIVE_PBV:
        return _component("GN (Graham)", f"{ro(gn):.1f} (neinformativ)", None,
                          f"GN = P/E × P/BV = {ro(gn):.1f}, neinformativ: P/BV {ro(pbv):.1f} > {ro(GN_UNINFORMATIVE_PBV):.0f}, "
                          "capitalul propriu contabil e micșorat (răscumpărări de acțiuni, pierderi acumulate), "
                          "deci P/BV nu mai măsoară evaluarea. Nu intră în scor.", info=True)
    rel = "sub" if gn <= GN_LIMIT else "peste"
    return _component("GN (Graham)", f"{ro(gn):.1f}", None,
                      f"GN = P/E × P/BV = {ro(gn):.1f}, {rel} pragul lui Graham de 22,5. Informativ: nu intră în scor "
                      "(evaluarea pe profit se face prin E/P față de AAA).", info=True)


def _growth_txt(g):
    return f"{ro(g * 100):+.1f}%" if _num(g) else "N/A"


def peg_component(inp, scored):
    """PEG = P/E ÷ (creșterea anuală a EPS în %). `scored`: intră în notă (doar când DCF-ul invers lipsește).
    Pierdere (EPS ≤ 0 fără P/E): notă zero dacă e în notă. Creștere ≤ 0 sau lipsă: N/A (PEG nu are sens)."""
    label = "PEG"
    role = ("Intră în notă pentru că DCF-ul invers nu se poate calcula." if scored
            else "Informativ: nota vine din DCF-ul invers.")
    pe, eps, eg = inp.get("pe"), inp.get("eps"), inp.get("eps_growth")
    span = inp.get("eps_growth_years")
    span_txt = f"{ro(span):.0f} ani" if _num(span) else "ultimii ani fiscali"
    if not (_num(pe) and pe > 0) and _num(eps) and eps <= 0:
        return _component(label, "pierdere", 0.0 if scored else None,
                          f"PEG: compania e pe pierdere, P/E nu există. {role}", info=not scored)
    if not (_num(pe) and pe > 0):
        return _component(label, "N/A", None, f"PEG: N/A (lipsește P/E). {role}", info=not scored)
    if not _num(eg):
        return _component(label, "N/A", None, f"PEG: N/A (lipsește creșterea EPS pe {span_txt}). {role}",
                          info=not scored)
    if eg <= 0:
        return _component(label, "N/A", None,
                          f"PEG: N/A (EPS a scăzut, {_growth_txt(eg)}/an pe {span_txt}: PEG nu are sens). {role}",
                          info=not scored)
    peg = pe / (eg * 100.0)
    return _component(label, f"{ro(peg):.2f}", linear_score(peg, *PEG_SCALE) if scored else None,
                      f"PEG = P/E {ro(pe):.1f} ÷ creșterea EPS {ro(eg * 100):.1f}%/an (pe {span_txt}) = {ro(peg):.2f} "
                      f"(≤ 1 → notă maximă, ≥ 3 → zero; reperul lui Peter Lynch, netestat). {role}", info=not scored)


def valuation_components(inp):
    """Evaluarea SUA/UE (decizia lui Daniel, 14.11.2026): DCF invers pe 10 ani față de creșterea livrată;
    PEG în notă doar când DCF-ul invers lipsește; E/P față de AAA și GN informative.
    Întoarce (componente, rezultatul DCF-ului invers sau None)."""
    out = []
    dcf_na = inp.get("dcf_na")
    wacc = inp.get("wacc")
    rev = None
    label = "DCF invers"
    if dcf_na:
        dcf = _component(label, "N/A", None, f"DCF invers: nu se aplică ({dcf_na}).")
    elif not _num(wacc):
        dcf = _component(label, "N/A", None,
                         "DCF invers: N/A (WACC nu se poate calcula: lipsește rata fără risc, beta sau capitalizarea).")
    else:
        rev = reverse_dcf_growth(inp.get("price"), inp.get("fcf"), wacc, inp.get("net_debt"), inp.get("shares"),
                                 years=DCF_YEARS, high_years=DCF_HIGH_YEARS)
        if rev is None:
            reason = ("FCF negativ sau zero" if _num(inp.get("fcf")) and inp["fcf"] <= 0
                      else "lipsesc FCF, datoria netă sau numărul de acțiuni")
            dcf = _component(label, "N/A", None, f"DCF invers: N/A ({reason}).")
        else:
            g = rev["growth"]
            if rev["bound"] == "low":
                need_val, need_txt = "< −50%", "prețul e sub valoarea FCF-ului actual chiar cu o scădere de 50% pe an"
            elif rev["bound"] == "high":
                need_val, need_txt = "> +100%", "prețul cere o creștere a FCF de peste 100% pe an"
            else:
                need_val, need_txt = _pct(g), f"prețul cere o creștere a FCF de {ro(g * 100):.1f}% pe an"
            base = inp.get("fcf_basis") or "FCF"
            scheme = (f"{need_txt} timp de {DCF_HIGH_YEARS} ani, apoi scăzând spre {ro(TERMINAL_GROWTH * 100):.0f}% "
                      f"în anul {DCF_YEARS} (WACC {ro(wacc * 100):.1f}%, pornind de la {base})")
            delivered = inp.get("rev_growth")
            span = inp.get("rev_growth_years")
            span_txt = f"{ro(span):.0f} ani" if _num(span) else "ultimii ani fiscali"
            if not _num(delivered):
                dcf = _component(label, need_val, None,
                                 f"DCF invers: {scheme}. Fără creșterea livrată a cifrei de afaceri (lipsesc "
                                 f"situațiile pe {span_txt}), comparația nu se poate face: N/A.")
            else:
                used = min(delivered, DELIVERED_GROWTH_CAP)
                cap_txt = (f", plafonată la {ro(DELIVERED_GROWTH_CAP * 100):.0f}%" if delivered > DELIVERED_GROWTH_CAP
                           else "")
                if rev["bound"] == "low":
                    gap, score = None, 1.0
                    gap_txt = "prețul cere mai puțin decât orice scenariu plauzibil"
                elif rev["bound"] == "high":
                    gap, score = None, 0.0
                    gap_txt = "prețul cere mai mult decât orice scenariu plauzibil"
                else:
                    gap = g - used
                    score = linear_score(gap, *GROWTH_GAP_SCALE)
                    gap_txt = f"diferență {ro(gap * 100):+.1f} pp"
                dcf = _component(label, f"{need_val} / {_growth_txt(delivered)}", score,
                                 f"DCF invers: {scheme}. Compania a livrat {_growth_txt(delivered)}/an la cifra de afaceri "
                                 f"pe {span_txt}{cap_txt}: {gap_txt} (≤ 0 pp → notă maximă, ≥ +15 pp → zero; "
                                 "praguri netestate).")
    out.append(dcf)
    out.append(peg_component(inp, scored=not _num(dcf["score"])))
    out.append(ey_component(inp))
    out.append(gn_component(inp))
    return out, rev


# --- Calitate și sănătate -----------------------------------------------------

def quality_components(inp):
    p = inp.get("piotroski") or {}
    passed, evaluable = p.get("passed"), p.get("evaluable")
    if not _num(passed) or not _num(evaluable) or evaluable < PIOTROSKI_MIN_EVALUABLE:
        n = int(evaluable) if _num(evaluable) else 0
        return [_component("Piotroski F-Score", "N/A", None,
                           f"Piotroski: N/A ({n} criterii evaluabile din 9; minimum {PIOTROSKI_MIN_EVALUABLE}).")]
    score = passed / evaluable
    return [_component("Piotroski F-Score", f"{ro(passed):.0f}/{ro(evaluable):.0f}", score,
                       f"Piotroski: {ro(passed):.0f} din {ro(evaluable):.0f} criterii evaluabile îndeplinite "
                       "(ultimul an fiscal față de cel precedent).")]


def health_components(inp):
    out = []
    alt = inp.get("altman") or {}
    zone = alt.get("zone")
    if zone in ALTMAN_SCORE:
        names = {"safe": "zona sigură", "grey": "zona gri", "distress": "zona de dificultate"}
        out.append(_component(f"Altman {alt.get('variant') or 'Z'}", f"{ro(alt['value']):.2f}", ALTMAN_SCORE[zone],
                              f"Altman {alt.get('variant') or 'Z'} = {ro(alt['value']):.2f}: {names[zone]} "
                              "(sigură → notă maximă, gri → jumătate, dificultate → zero)."))
    else:
        out.append(_component("Altman", "N/A", None, "Altman: N/A (date insuficiente în bilanț)."))

    nd, ebitda = inp.get("net_debt"), inp.get("ebitda")
    if _num(nd) and _num(ebitda) and ebitda > 0:
        ratio = nd / ebitda
        txt = (f"Datorie netă / EBITDA = {ro(ratio):.2f}" + (" (numerar net)" if ratio < 0 else "")
               + " (≤ 1 → notă maximă, ≥ 4 → zero).")
        out.append(_component("Datorie netă / EBITDA", f"{ro(ratio):.2f}", linear_score(ratio, *ND_EBITDA_SCALE), txt))
    elif _num(nd) and _num(ebitda):
        if nd <= 0:
            out.append(_component("Datorie netă / EBITDA", "numerar net", 1.0,
                                  "EBITDA negativ, dar compania are numerar net: datoria nu e o problemă."))
        else:
            out.append(_component("Datorie netă / EBITDA", "EBITDA ≤ 0", 0.0,
                                  "EBITDA negativ sau zero, cu datorie netă: datoria nu e acoperită de rezultatul operațional."))
    else:
        out.append(_component("Datorie netă / EBITDA", "N/A", None, "Datorie netă / EBITDA: N/A (lipsește datoria netă sau EBITDA)."))

    cov = inp.get("coverage")
    if _num(cov):
        out.append(_component("Acoperirea dobânzii", f"{ro(cov):.1f}x", linear_score(cov, *COVERAGE_SCALE),
                              f"Acoperirea dobânzii (EBIT / dobânzi) = {ro(cov):.1f}x (≤ 1,5 → zero, ≥ 8 → notă maximă)."))
    else:
        out.append(_component("Acoperirea dobânzii", "N/A", None,
                              "Acoperirea dobânzii: N/A (dobânda nu e raportată sau rândul include alte costuri financiare)."))
    return out


# --- Bănci și asigurători ------------------------------------------------------

def justified_pbv(roe, ke, g=TERMINAL_GROWTH):
    """P/BV justificat = (ROE − g) / (ke − g) (Gordon pe valoarea contabilă). None dacă ke ≤ g sau lipsesc date."""
    if not (_num(roe) and _num(ke) and _num(g)) or ke <= g:
        return None
    return (roe - g) / (ke - g)


def financial_components(inp):
    roe, ke, pbv = inp.get("roe"), inp.get("ke"), inp.get("pbv")
    val, prof = [], []
    if not _num(ke):
        msg = "lipsește costul capitalului propriu (rata fără risc sau beta)"
        val.append(_component("P/BV față de ROE", "N/A", None, f"P/BV față de ROE: N/A ({msg})."))
        prof.append(_component("ROE − ke", "N/A", None, f"ROE față de costul capitalului: N/A ({msg})."))
        return val, prof
    if not _num(roe):
        val.append(_component("P/BV față de ROE", "N/A", None, "P/BV față de ROE: N/A (lipsește ROE)."))
        prof.append(_component("ROE − ke", "N/A", None, "ROE față de costul capitalului: N/A (lipsește ROE)."))
        return val, prof
    just = justified_pbv(roe, ke)
    if not _num(pbv) or pbv <= 0:
        val.append(_component("P/BV față de ROE", "N/A", None, "P/BV față de ROE: N/A (lipsește P/BV)."))
    elif just is None or just <= 0:
        val.append(_component("P/BV față de ROE", f"P/BV {ro(pbv):.2f}", 0.0,
                              f"ROE {ro(roe * 100):.1f}% e sub creșterea pe termen lung ({ro(TERMINAL_GROWTH * 100):.0f}%): "
                              "capitalul nu se remunerează, orice P/BV pozitiv e scump."))
    else:
        ratio = pbv / just
        val.append(_component("P/BV față de ROE", f"{ro(pbv):.2f} / {ro(just):.2f}", linear_score(ratio, *PBV_RATIO_SCALE),
                              f"P/BV {ro(pbv):.2f} față de P/BV justificat {ro(just):.2f} = (ROE {ro(roe * 100):.1f}% − "
                              f"{ro(TERMINAL_GROWTH * 100):.0f}%) / (ke {ro(ke * 100):.1f}% − {ro(TERMINAL_GROWTH * 100):.0f}%): "
                              f"raport {ro(ratio):.2f} (≤ 0,7 → notă maximă, ≥ 1,3 → zero)."))
    spread = roe - ke
    prof.append(_component("ROE − ke", f"{ro(spread * 100):+.1f} pp", linear_score(spread, *ROE_SPREAD_SCALE),
                           f"ROE {ro(roe * 100):.1f}% față de costul capitalului propriu {ro(ke * 100):.1f}%: "
                           f"{ro(spread * 100):+.1f} pp (−5 pp → zero, +5 pp → notă maximă)."))
    return val, prof


# --- Scorul -------------------------------------------------------------------

def _pillar(key, components):
    scores = [c["score"] for c in components if _num(c["score"])]
    return {"key": key, "label": PILLAR_LABELS[key], "score": sum(scores) / len(scores) if scores else None,
            "components": components}


def fundamental_score(inp):
    """Scorul fundamental SUA/UE dintr-un dict de intrări deja calculate (vezi app.py).

    Chei: financial (bool), price, dcf_na, wacc, fcf, fcf_basis, net_debt, shares, pe, eps, aaa (procente),
    aaa_label, pbv, rev_growth / rev_growth_years (CAGR cifra de afaceri), eps_growth / eps_growth_years, piotroski
    ({passed, evaluable}), altman ({value, variant, zone}), ebitda, coverage, roe, ke.
    Întoarce {score (0–100 sau None), label, color, note, pillars, financial, reverse_dcf}.
    """
    financial = bool(inp.get("financial"))
    rev = None
    if financial:
        val, prof = financial_components(inp)
        pillars = [_pillar("evaluare", val), _pillar("rentabilitate", prof)]
    else:
        val, rev = valuation_components(inp)
        pillars = [_pillar("evaluare", val), _pillar("calitate", quality_components(inp)),
                   _pillar("sanatate", health_components(inp))]
    present = [p["score"] for p in pillars if _num(p["score"])]
    out = {"score": None, "label": "DATE INSUFICIENTE", "color": "#8B949E", "pillars": pillars,
           "financial": financial, "reverse_dcf": rev,
           "note": f"Sub {MIN_PILLARS} piloni cu date: fără scor."}
    if len(present) < MIN_PILLARS:
        return out
    score = round(sum(present) / len(present) * 100, 1)
    out.update(score=score, note=TEST_NOTE)
    missing = [p["label"] for p in pillars if not _num(p["score"])]
    out["missing_pillars"] = missing
    if missing:
        # Decizia lui Daniel (27.11.2026): scorul se arată, dar fără verdict când lipsește un pilon. Media pe pilonii
        # cu date poate sări peste o treaptă doar pentru că pilonul slab n-a avut date (AAPL: 66,7 NEUTRU cu 3 piloni,
        # 100 FAVORABIL fără Evaluare, când Yahoo n-a trimis datele).
        out.update(label=NO_VERDICT_LABEL, color=NO_VERDICT_COLOR,
                   note=f"Profil incomplet — lipsește pilonul {', '.join(missing)} (fără date). Scorul e media celor "
                        f"{len(present)} piloni cu date și s-ar putea schimba cu pilonul lipsă. " + TEST_NOTE)
        return out
    for floor, label, color in PROFILE_BANDS:
        if score >= floor:
            out.update(label=label, color=color)
            break
    return out


def explain(result, good=0.67, bad=0.33):
    """(puncte tari, la mijloc, puncte slabe, fără date): textele componentelor după notă.
    Componentele informative (care nu intră în scor) sunt în info_notes."""
    strong, middle, weak, missing = [], [], [], []
    for p in result["pillars"]:
        for c in p["components"]:
            if c.get("info"):
                continue
            if not _num(c["score"]):
                missing.append(c["text"])
            elif c["score"] >= good:
                strong.append(c["text"])
            elif c["score"] <= bad:
                weak.append(c["text"])
            else:
                middle.append(c["text"])
    return strong, middle, weak, missing


def info_notes(result):
    """Textele componentelor informative (afișate, dar fără notă în scor)."""
    return [c["text"] for p in result["pillars"] for c in p["components"] if c.get("info")]


__all__ = ["fundamental_score", "explain", "info_notes", "reverse_dcf_growth", "justified_pbv", "gn_score",
           "earnings_yield", "earnings_yield_vs_aaa", "TEST_NOTE", "PROFILE_BANDS", "PROFILE_LABELS",
           "PROFILE_SOLID", "PROFILE_MEDIUM", "PROFILE_WEAK", "NO_VERDICT_LABEL"]
