"""Compararea modelelor locale pe instantaneele salvate ale paginii Piață globală (Etapa 6, Faza 4). Pe Mac.

Ia fișierele `piata_globala_*.json` scrise de aplicație în `LLM_SNAPSHOT_DIR`, trimite aceleași date fiecărui model
și face un tabel (numere fără acoperire, chei, schemă, timp, memorie, omisiuni). Instantaneele nu se modifică:
rezultatele se scriu în subfolderul `evaluare/`, iar notele de utilitate în `evaluare/note.csv`.
O rulare întreruptă se reia: perechile (instantaneu, model, versiune de prompt) deja făcute se sar.

Utilizare (din rădăcina repo-ului):
    python3 tools/llm_eval.py --raport                       # fără model: doar tabelul din ce există
    python3 tools/llm_eval.py                                # rulează ce lipsește, apoi tabelul
    python3 tools/llm_eval.py --modele qwen4:35b-a3b-nvfp4   # doar un model
    python3 tools/llm_eval.py --nota 4 --comentariu "clar, dar omite creditul"   # ultima interpretare
    python3 tools/llm_eval.py --nota 3 --fisier piata_globala_2026-12-22_173713_qwen4-35b-a3b-nvfp4.json

După fiecare model, unealta îl descarcă din memorie, ca al doilea să nu fie măsurat cu ambele încărcate.

Coduri de ieșire: 0 = gata; 1 = configurare sau argumente (folder, instantanee, LLM_URL); 2 = Ollama indisponibil sau
model lipsă; 3 = rulare incompletă (conexiune sau HTTP); ce s-a făcut până atunci e salvat.
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
import tomllib
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.llm_eval import Run, notes_report, report, summarize  # noqa: E402
from analytics.llm_market import (  # noqa: E402
    DEFAULT_NUM_CTX, PROMPT_VERSION, SCHEMA, SYSTEM_PROMPT, build_user_prompt, snapshot_from_json,
)
from data.helpers import now_ro  # noqa: E402
from data.llm_client import LlmConfig, LlmError, chat, ping  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODELS = ("qwen4:35b-a3b-nvfp4", "qwen3.8:27b-mlx")     # candidații Fazei 4
PATTERN = "piata_globala_*.json"
NOTE_FIELDS = ("fisier", "nota", "comentariu", "data")
# Eșecuri ale modelului (se salvează și se numără); restul sunt ale conexiunii și opresc rularea.
MODEL_FAILURES = ("răspuns", "timeout")


def read_settings(secrets_path, environ=None):
    """`LLM_URL` și `LLM_SNAPSHOT_DIR`: mediul are prioritate, apoi `secrets.toml`. Lipsa = None."""
    env = os.environ if environ is None else environ
    try:
        with open(secrets_path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        data = {}
    return tuple((str(env.get(k) or data.get(k) or "").strip() or None) for k in ("LLM_URL", "LLM_SNAPSHOT_DIR"))


def load_sources(folder):
    """Instantaneele aplicației: listă de (nume, înregistrare, PageSnapshot). Un fișier ilizibil se anunță și se sare."""
    out = []
    for path in sorted(folder.glob(PATTERN)):
        try:
            text = path.read_text(encoding="utf-8")
            out.append((path.name, json.loads(text), snapshot_from_json(text)))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Sărit {path.name}: ilizibil ({type(exc).__name__})")
    return out


def result_path(out_dir, source, model):
    safe = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    return out_dir / f"{Path(source).stem}__{safe}__{PROMPT_VERSION}.json"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def loaded_gb(url, model):
    """Memoria modelului încărcat, după `/api/ps` (GB = 10⁹ octeți). None dacă Ollama nu o raportează."""
    try:
        resp = requests.get(f"{url}/api/ps", timeout=5)
        resp.raise_for_status()
        for m in resp.json().get("models") or []:
            if m.get("name") in (model, f"{model}:latest") and m.get("size"):
                return m["size"] / 1e9
    except (requests.RequestException, ValueError, AttributeError, TypeError) as exc:
        logger.info("memoria modelului: %s", type(exc).__name__)
    return None


def unload(url, model):
    """Descarcă modelul din memorie (`keep_alive: 0`). Un eșec nu oprește evaluarea."""
    try:
        requests.post(f"{url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30).raise_for_status()
    except requests.RequestException as exc:
        print(f"Modelul {model} nu a putut fi descărcat din memorie ({type(exc).__name__}).")


def run_one(cfg, source, snapshot, timeout):
    """O generare. Întoarce înregistrarea de salvat; ridică `LlmError` la erorile de conexiune."""
    rec = {"sursa": source, "model": cfg.model, "prompt_version": PROMPT_VERSION,
           "generat": now_ro().isoformat(timespec="seconds")}
    try:
        res = chat(cfg, SYSTEM_PROMPT, build_user_prompt(snapshot), schema=SCHEMA, num_ctx=DEFAULT_NUM_CTX,
                   timeout=timeout)
    except LlmError as exc:
        if not str(exc).startswith(MODEL_FAILURES):
            raise
        return {**rec, "raspuns_brut": None, "eroare": str(exc)}
    load_s = (res.raw.get("load_duration") or 0) / 1e9
    return {**rec, "raspuns_brut": res.data, "eroare": None,
            "generare_s": None if res.total_s is None else round(res.total_s - load_s, 2),
            "incarcare_s": round(load_s, 2), "token_s": res.tokens_per_s, "tokeni_intrare": res.prompt_tokens,
            "tokeni_iesire": res.output_tokens, "memorie_gb": loaded_gb(cfg.url, cfg.model)}


def run_models(url, models, sources, out_dir, timeout, redo=False):
    """Rulează perechile lipsă, câte un model pe rând. Întoarce codul de ieșire."""
    todo = {m: [(n, s) for n, _, s in sources if redo or not result_path(out_dir, n, m).exists()] for m in models}
    for model in models:                       # întâi toate verificările: o etichetă greșită se vede imediat
        if todo[model]:
            pr = ping(LlmConfig(url, model))
            if not pr.ok:
                print(f"{model}: {pr.reason}")
                return 2
    for model in models:
        if not todo[model]:
            print(f"{model}: totul e deja rulat.")
            continue
        try:
            for i, (name, snap) in enumerate(todo[model], 1):
                print(f"{model} · {i}/{len(todo[model])} · {name} ... ", end="", flush=True)
                try:
                    rec = run_one(LlmConfig(url, model), name, snap, timeout)
                except LlmError as exc:
                    print(f"EȘEC: {exc}. Rulează din nou comanda; continuă de aici.")
                    return 3
                write_json(result_path(out_dir, name, model), rec)
                print(rec["eroare"] or f"{rec['generare_s']} s")
        finally:
            unload(url, model)
    return 0


def app_runs(sources):
    """Răspunsurile date în aplicație (criteriul Fazei 3). Timpul rămâne N/A: aplicația salvează doar totalul, care
    poate include încărcarea modelului."""
    return [Run(n, f"{r.get('model')} · {r.get('prompt_version')}", s, r["raspuns_brut"],
                tokens_per_s=r.get("token_s"))
            for n, r, s in sources if isinstance(r.get("raspuns_brut"), dict)]


def eval_runs(sources, models, out_dir):
    """Rezultatele salvate în `evaluare/` pentru promptul curent."""
    out = []
    for model in models:
        for name, _, snap in sources:
            path = result_path(out_dir, name, model)
            if not path.exists():
                continue
            try:
                r = json.loads(path.read_text(encoding="utf-8"))
                out.append(Run(name, model, snap, r["raspuns_brut"], r.get("eroare"), r.get("generare_s"),
                               r.get("token_s"), r.get("memorie_gb")))
            except (OSError, ValueError, KeyError) as exc:
                print(f"Sărit {path.name}: ilizibil ({type(exc).__name__})")
    return out


def by_model(runs):
    groups = {}
    for r in runs:
        groups.setdefault(r.model, []).append(r)
    return [summarize(g) for g in groups.values()]


def read_notes(path):
    """`{fișier: (notă, comentariu)}`; ultima notă a unui fișier câștigă."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["fisier"]: (int(r["nota"]), r["comentariu"]) for r in csv.DictReader(f)}


def add_note(path, source, mark, comment):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(NOTE_FIELDS)
        w.writerow([source, mark, comment, now_ro().isoformat(timespec="seconds")])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compară modelele locale pe instantaneele Pieței globale.")
    ap.add_argument("--folder", help="folderul cu instantanee (implicit LLM_SNAPSHOT_DIR)")
    ap.add_argument("--modele", default=",".join(DEFAULT_MODELS), help="modelele, separate prin virgulă")
    ap.add_argument("--raport", action="store_true", help="doar tabelul, fără apel la modele")
    ap.add_argument("--refa", action="store_true", help="rulează din nou și ce există deja")
    ap.add_argument("--nota", type=int, choices=range(1, 6), help="nota de utilitate, 1–5")
    ap.add_argument("--fisier", help="interpretarea notată (implicit ultima)")
    ap.add_argument("--comentariu", default="")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--secrets", default=str(ROOT / ".streamlit" / "secrets.toml"))
    args = ap.parse_args(argv)

    url, folder = read_settings(args.secrets)
    folder = args.folder or folder
    if not folder:
        print("Lipsește folderul: LLM_SNAPSHOT_DIR în secrets.toml sau --folder.")
        return 1
    folder = Path(folder).expanduser()
    sources = load_sources(folder)
    if not sources:
        print(f"Niciun instantaneu {PATTERN} în {folder}.")
        return 1
    out_dir, names = folder / "evaluare", [n for n, _, _ in sources]
    notes_path = out_dir / "note.csv"

    if args.nota is not None:
        target = Path(args.fisier).name if args.fisier else names[-1]
        if target not in names:
            print(f"Nu există {target} în {folder}.")
            return 1
        add_note(notes_path, target, args.nota, args.comentariu)
        print(f"Nota {args.nota} salvată pentru {target}.\n" + notes_report(read_notes(notes_path), names))
        return 0

    models = list(dict.fromkeys(m.strip() for m in args.modele.split(",") if m.strip()))
    code = 0
    if not args.raport:
        if not url:
            print("LLM neconfigurat: lipsește LLM_URL (mediu sau secrets.toml).")
            return 1
        code = run_models(url.rstrip("/"), models, sources, out_dir, args.timeout, args.refa)

    text = "\n\n".join([
        f"# Evaluarea LLM · Piață globală · {now_ro():%d.%m.%Y %H:%M} · {PROMPT_VERSION}",
        report(by_model(app_runs(sources)), "Răspunsurile din aplicație (criteriul Fazei 3)"),
        notes_report(read_notes(notes_path), names),
        report(by_model(eval_runs(sources, models, out_dir)), "Comparația modelelor pe aceleași instantanee (Faza 4)"),
    ])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raport.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\nSalvat: {out_dir / 'raport.md'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
