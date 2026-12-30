"""Textul scurt de azi față de analiza nouă, pe aceleași instantanee salvate (Etapa 6, 30.12.2026). Pe Mac.

Pentru ultimele ședințe din `LLM_SNAPSHOT_DIR` rulează trei variante și scrie un raport care se citește cap la cap:
    vechi         promptul din aplicație (`analytics/llm_market.py`)
    nou           analiza nouă (`analytics/llm_analysis.py`), fără gândire
    nou-gandire   aceeași analiză, cu gândirea modelului pornită (`think`)
Instantaneele nu se modifică. Rezultatele: `evaluare/comparatie/`; raportul: `evaluare/comparatie/raport.md`.
O rulare întreruptă se reia: ce s-a făcut deja se sare (`--refa` rulează din nou).

Utilizare (din rădăcina repo-ului):
    .venv/bin/python -m tools.llm_compara                     # ultimele 2 ședințe, modelul din secrets.toml
    .venv/bin/python -m tools.llm_compara --sedinte 1 --model qwen3.8:27b-mlx
    .venv/bin/python -m tools.llm_compara --raport            # doar raportul, fără model

Raportul măsoară corectitudinea și timpul. Calitatea interpretării o judecă cititorul.

Coduri de ieșire: 0 = gata; 1 = configurare; 2 = Ollama indisponibil sau model lipsă; 3 = conexiune întreruptă.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics import llm_analysis as new, llm_market as old  # noqa: E402
from analytics.llm_eval import session_of  # noqa: E402
from data.helpers import now_ro  # noqa: E402
from data.llm_client import LlmConfig, LlmError, chat, load_config, ping  # noqa: E402
from tools.llm_eval import MODEL_FAILURES, load_sources, loaded_gb, read_settings, unload, write_json  # noqa: E402

VARIANTS = ("vechi", "nou", "nou-gandire")


def version_of(variant):
    return old.PROMPT_VERSION if variant == "vechi" else new.ANALYSIS_VERSION


def last_sessions(sources, n):
    """Ultimul instantaneu al fiecăreia dintre ultimele `n` ședințe: listă de (nume, PageSnapshot), cele noi primele."""
    out, seen = [], set()
    for name, _, snap in sorted(sources, key=lambda s: s[0], reverse=True):
        session = session_of(snap)
        if session not in seen:
            seen.add(session)
            out.append((name, snap))
        if len(out) == n:
            break
    return out


def result_path(out_dir, source, model, variant):
    safe = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    return out_dir / f"{Path(source).stem}__{safe}__{variant}__{version_of(variant)}.json"


def run_variant(cfg, snapshot, variant, timeout):
    """O generare. Un eșec al modelului intră în rezultat; `LlmError` de conexiune se ridică."""
    if variant == "vechi":
        system, user, schema, ctx = old.SYSTEM_PROMPT, old.build_user_prompt(snapshot), old.SCHEMA, old.DEFAULT_NUM_CTX
    else:
        system, user, schema, ctx = new.SYSTEM_PROMPT, new.build_user_prompt(new.prepare(snapshot)), new.SCHEMA, new.NUM_CTX
    rec = {"model": cfg.model, "varianta": variant, "prompt_version": version_of(variant),
           "generat": now_ro().isoformat(timespec="seconds")}
    t0 = time.perf_counter()
    try:
        res = chat(cfg, system, user, schema=schema, num_ctx=ctx, timeout=timeout, think=variant == "nou-gandire")
    except LlmError as exc:
        if not str(exc).startswith(MODEL_FAILURES):
            raise
        return {**rec, "raspuns_brut": None, "eroare": str(exc), "ceas_s": round(time.perf_counter() - t0, 1)}
    thinking = (res.raw.get("message") or {}).get("thinking") or ""
    return {**rec, "raspuns_brut": res.data, "eroare": None, "ceas_s": round(time.perf_counter() - t0, 1),
            "tokeni_intrare": res.prompt_tokens, "tokeni_iesire": res.output_tokens, "num_ctx": ctx,
            "gandire_caractere": len(thinking), "memorie_gb": loaded_gb(cfg.url, cfg.model)}


def old_markdown(ver):
    a = ver.answer
    parts = [a["rezumat"], "\n".join(f"- **{p['tema']}:** {p['text']}" for p in a["puncte"])]
    if a["contradictii"]:
        parts.append("**Semnale care se contrazic**\n" + "\n".join(f"- {c['text']}" for c in a["contradictii"]))
    if a["cauze"]:
        parts.append("**Cauze posibile, din știri**\n" + "\n".join(f"- {c['text']}" for c in a["cauze"]))
    return "\n\n".join(p for p in parts if p)


def judge(rec, snapshot):
    """(insigna, problemele pe rânduri, textul Markdown) pentru un rezultat salvat."""
    if rec["raspuns_brut"] is None:
        return f"❌ fără răspuns valid: {rec['eroare']}", [], ""
    if rec["varianta"] == "vechi":
        v = old.validate_answer(rec["raspuns_brut"], snapshot)
        lines = [f"{i.where}: {', '.join(t.text for t in i.tokens)}" for i in v.number_issues]
        lines += [f"{i.where}: {'; '.join(i.details)}" for i in v.sense_issues]
        return v.badge(), lines, old_markdown(v)
    c = new.validate_analysis(rec["raspuns_brut"], new.prepare(snapshot))
    return c.badge(), [f"{i.where} · {new.KINDS[i.kind]}: {i.detail}".rstrip(": ") for i in c.issues], new.to_markdown(c)


def report(chosen, model, out_dir):
    shown = lambda x: "N/A" if x is None else str(x).replace(".", ",")
    table = ["| Ședința | Varianta | Verificare | Timp (s) | Tokeni intrare / ieșire | Gândire (caractere) | Memorie (GB) |",
             "|---|---|---|---|---|---|---|"]
    texts = []
    for name, snap in chosen:
        for variant in VARIANTS:
            path = result_path(out_dir, name, model, variant)
            if not path.exists():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            badge, issues, text = judge(rec, snap)
            mem = rec.get("memorie_gb")
            table.append(f"| {session_of(snap)} | {variant} | {badge} | {shown(rec['ceas_s'])} | "
                         f"{shown(rec.get('tokeni_intrare'))} / {shown(rec.get('tokeni_iesire'))} | "
                         f"{shown(rec.get('gandire_caractere'))} | {shown(None if mem is None else round(mem, 1))} |")
            texts.append(f"## {session_of(snap)} · {variant}\n\n{badge}\n\n"
                         + ("".join(f"- {i}\n" for i in issues) + "\n" if issues else "") + text)
    head = f"# Comparația analizelor LLM · {model} · {now_ro():%d.%m.%Y %H:%M}"
    return "\n".join([head, "", *table]), "\n\n---\n\n".join(texts)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Textul scurt față de analiza nouă, pe instantaneele salvate.")
    ap.add_argument("--folder", help="folderul cu instantanee (implicit LLM_SNAPSHOT_DIR)")
    ap.add_argument("--sedinte", type=int, default=2, help="câte ședințe distincte, de la cea mai nouă")
    ap.add_argument("--model", help="modelul (implicit LLM_MODEL)")
    ap.add_argument("--raport", action="store_true", help="doar raportul din ce există")
    ap.add_argument("--refa", action="store_true", help="rulează din nou și ce există")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--secrets", default=str(ROOT / ".streamlit" / "secrets.toml"))
    args = ap.parse_args(argv)
    if args.sedinte < 1:
        ap.error("--sedinte trebuie să fie cel puțin 1")

    cfg = load_config(args.secrets)
    if cfg is None:
        print("LLM neconfigurat: lipsește LLM_URL sau LLM_MODEL (mediu sau secrets.toml).")
        return 1
    cfg = LlmConfig(cfg.url, args.model or cfg.model)
    folder = args.folder or read_settings(args.secrets)[1]
    if not folder:
        print("Lipsește folderul: LLM_SNAPSHOT_DIR în secrets.toml sau --folder.")
        return 1
    folder = Path(folder).expanduser()
    chosen = last_sessions(load_sources(folder), args.sedinte)
    if not chosen:
        print(f"Niciun instantaneu în {folder}.")
        return 1
    out_dir, code = folder / "evaluare" / "comparatie", 0

    todo = [(n, s, v) for n, s in chosen for v in VARIANTS
            if args.refa or not result_path(out_dir, n, cfg.model, v).exists()]
    if todo and not args.raport:
        pr = ping(cfg)
        if not pr.ok:
            print(f"Ping: EȘEC · {pr.reason}")
            return 2
        try:
            for i, (name, snap, variant) in enumerate(todo, 1):
                print(f"{i}/{len(todo)} · ședința {session_of(snap)} · {variant} ... ", end="", flush=True)
                rec = run_variant(cfg, snap, variant, args.timeout)
                write_json(result_path(out_dir, name, cfg.model, variant), {"sursa": name, **rec})
                print(rec["eroare"] or f"{rec['ceas_s']} s")
        except LlmError as exc:
            print(f"EȘEC: {exc}. Rulează din nou comanda; continuă de aici.")
            code = 3
        finally:
            unload(cfg.url, cfg.model)

    table, texts = report(chosen, cfg.model, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raport.md").write_text(f"{table}\n\n{texts}\n", encoding="utf-8")
    print(f"\n{table}\n\nTextele complete: {out_dir / 'raport.md'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
