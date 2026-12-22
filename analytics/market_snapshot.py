"""Instantaneul paginii „4. Piață Globală” pentru interpretarea LLM. Pur (fără `st.*`, fără rețea). Etapa 6, Faza 3a.

Regula: modelul primește exact ce vede Daniel pe pagină. Fiecare secțiune adaugă valorile ei **ca text afișat**
(același format românesc, aceleași zecimale și unități ca în tabel sau card), nu valorile brute. Așa:
- datele trimise sunt exact cele afișate, fără a doua descărcare și fără a doua formatare;
- verificatorul (`analytics/llm_guard.py`) extrage numerele din aceste texte, deci acoperirea e față de pagină (G3);
- „N/A”, „—”, gol, None, NaN devin None și ajung la model ca „N/A”.

Titlurile de știri sunt păstrate separat: sunt singura sursă admisă pentru `cauze`, dar numerele din ele nu acoperă
restul textului. Calendarul intră și ca fapte (datele și numele publicărilor), și ca listă pentru `de_urmarit`.

Lista `allowed` (G2, decizia H3 din 22.12.2026): constantele de structură ale paginii, explicite.
"""
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field

SNAPSHOT_VERSION = 1

# H3 (aprobat 22.12.2026): scadențe (2, 10 ani; 3 luni), orizonturi (1, 3, 12 luni), săptămâni (4, 13, 52),
# SMA 50/200, S&P 500, STOXX 600, „/100”, trend „n/3”, cei 6 piloni.
ALLOWED_CONTEXT = (1, 2, 3, 4, 6, 10, 12, 13, 50, 52, 100, 200, 500, 600)

MAX_HEADLINES = 10
NA_TOKENS = {"", "n/a", "na", "—", "-", "–", "none", "nan"}


def slug(text):
    """Cheie ASCII scurtă: fără diacritice, litere mici, „_” între cuvinte. „Titluri SUA 10 ani” → „titluri_sua_10_ani”.
    „Δ” devine „delta”, ca variațiile să nu arate ca niveluri („Δ 3 luni (pp)” → „delta_3_luni_pp”; proba 22.12)."""
    text = str(text).replace("Δ", " delta ").replace("∆", " delta ")
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "x"


def display_value(value):
    """Valoarea afișată ca text, sau None pentru lipsă. Numerele brute nu sunt acceptate: secțiunile trimit textul
    formatat al paginii (altfel modelul ar vedea alt format decât Daniel)."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bool) or not isinstance(value, str):
        raise TypeError(f"valoare neformatată în instantaneu: {value!r} (se trimite textul afișat)")
    text = " ".join(value.split())
    return None if text.lower() in NA_TOKENS else text


@dataclass
class PageSnapshot:
    """Instantaneul paginii: secțiuni (`id → {titlu, valori}`), titluri de știri, calendar, constante admise."""
    date: str | None = None
    sections: dict = field(default_factory=dict)
    headlines: list = field(default_factory=list)
    calendar: list = field(default_factory=list)
    allowed: tuple = ALLOWED_CONTEXT

    # ---------- adăugare ----------

    def _section(self, sec_id, title):
        sec_id = slug(sec_id)
        if sec_id not in self.sections:
            self.sections[sec_id] = {"titlu": title, "valori": {}}
        return sec_id, self.sections[sec_id]["valori"]

    def _put(self, values, key, value):
        key = slug(key)
        base, n = key, 2
        while key in values:          # etichete repetate în tabel → sufix numeric, nu suprascriere
            key, n = f"{base}_{n}", n + 1
        values[key] = display_value(value)

    def add_metrics(self, sec_id, title, mapping):
        """Valori izolate (carduri): `{eticheta: text afișat}`."""
        _, values = self._section(sec_id, title)
        for label, value in mapping.items():
            self._put(values, label, value)

    def add_table(self, sec_id, title, rows, label_cols, value_cols):
        """Un tabel afișat: `rows` = listă de dicționare (sau `DataFrame.to_dict("records")`), cu celulele ca text.
        Cheia unei celule = eticheta rândului (coloanele `label_cols` unite) + numele coloanei."""
        _, values = self._section(sec_id, title)
        for row in rows:
            label = " ".join(str(row.get(c, "")) for c in label_cols if row.get(c) is not None) or "rand"
            for col in value_cols:
                self._put(values, f"{label} {col}", row.get(col))

    def add_headlines(self, titles):
        """Titlurile de știri (maximum `MAX_HEADLINES`, fără dubluri, în ordinea primită)."""
        for t in titles or []:
            t = " ".join(str(t or "").split())
            if t and t not in self.headlines and len(self.headlines) < MAX_HEADLINES:
                self.headlines.append(t)

    def add_calendar(self, items):
        """Publicările din calendar: `[{"data": "23.12.2026", "eveniment": "..."}]`, ca text afișat.
        Intră și ca fapte (secțiunea `calendar`), ca datele să fie acoperite de verificator."""
        sec_id, values = self._section("calendar", "Calendar macro SUA (următoarele zile)")
        for item in items or []:
            when, name = display_value(item.get("data")), display_value(item.get("eveniment"))
            if not when or not name:
                continue
            self.calendar.append({"data": when, "eveniment": name})
            self._put(values, f"{len(self.calendar)}", f"{when} · {name}")

    # ---------- citire ----------

    def facts(self):
        """Dicționar plat `secțiune.cheie → text afișat | None`, pentru `llm_guard.fact_pack`."""
        return {f"{sid}.{k}": v for sid, sec in self.sections.items() for k, v in sec["valori"].items()}

    def to_prompt_text(self):
        """Datele pentru prompt, grupate pe secțiuni: `cheie = valoare` (lipsa = „N/A”)."""
        blocks = []
        for sid, sec in self.sections.items():
            lines = [f"## {sec['titlu']}"]
            lines += [f"{sid}.{k} = {'N/A' if v is None else v}" for k, v in sec["valori"].items()]
            blocks.append("\n".join(lines))
        if self.headlines:
            blocks.append("## Titluri de știri (singura sursă admisă pentru cauze)\n"
                          + "\n".join(f"T{i} = {t}" for i, t in enumerate(self.headlines, 1)))
        return "\n\n".join(blocks)

    # ---------- salvare ----------

    def to_dict(self):
        return {"versiune": SNAPSHOT_VERSION, "data": self.date, "sectiuni": self.sections,
                "titluri": self.headlines, "calendar": self.calendar, "allowed": list(self.allowed)}

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=1)

    @classmethod
    def from_dict(cls, d):
        if d.get("versiune") != SNAPSHOT_VERSION:
            raise ValueError(f"versiune de instantaneu necunoscută: {d.get('versiune')!r}")
        snap = cls(date=d.get("data"), allowed=tuple(d.get("allowed") or ALLOWED_CONTEXT))
        for sid, sec in (d.get("sectiuni") or {}).items():
            snap.sections[sid] = {"titlu": sec["titlu"],
                                  "valori": {k: display_value(v) for k, v in sec["valori"].items()}}
        snap.headlines = list(d.get("titluri") or [])
        snap.calendar = [dict(c) for c in d.get("calendar") or []]
        return snap

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))
