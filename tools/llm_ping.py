"""Proba modelului local (Etapa 6, Faza 2). Rulează pe Mac, în afara aplicației.

Pași:
1. citește `LLM_URL` și `LLM_MODEL` (variabile de mediu, altfel `.streamlit/secrets.toml`);
2. `GET /api/tags`: serverul Ollama răspunde și modelul e instalat;
3. o cerere mică cu schemă JSON și un pachet de 4 fapte sintetice;
4. tipărește timpul, tokenii, token/s, dacă JSON-ul e valid și rezultatul verificatorului de numere.

Utilizare (din rădăcina repo-ului):
    python3 tools/llm_ping.py
    python3 tools/llm_ping.py --timeout 300 --num-ctx 4096

Coduri de ieșire: 0 = totul în regulă; 1 = LLM neconfigurat; 2 = Ollama indisponibil sau model lipsă;
3 = cererea a eșuat (timeout, HTTP, JSON invalid); 4 = răspuns cu numere fără acoperire în date.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.llm_guard import fact_pack, pack_to_text, verify_numbers  # noqa: E402
from data.llm_client import LlmError, chat, load_config, ping  # noqa: E402

FACTS = {
    "vix": {"valoare": 15.2, "data": "2026-12-18"},
    "dgs10": {"valoare": 4.99, "unitate": "%", "data": "2026-12-18"},
    "dgs2": {"valoare": 4.81, "unitate": "%", "data": "2026-12-18"},
    "panta_10a_2a": {"valoare": 0.18, "unitate": "pp", "data": "2026-12-18"},
}

# G2: contextul legitim se declară explicit. Scadențele seriilor din date (DGS10 = 10 ani, DGS2 = 2 ani) apar în
# text ca „la 10 ani” / „la 2 ani” fără să fie valori din date (prima probă pe Mac, 21.12: „10”, „2” semnalate).
ALLOWED = (10, 2)

SCHEMA = {
    "type": "object",
    "properties": {"rezumat": {"type": "string"}, "chei_folosite": {"type": "array", "items": {"type": "string"}}},
    "required": ["rezumat", "chei_folosite"],
}

SYSTEM = (
    "Ești un analist. Răspunzi în română, doar în JSON după schema dată. "
    "Folosește doar numerele din date, exact cum sunt scrise; nu calcula și nu estima alte numere. "
    "Valorile N/A nu se completează."
)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Proba modelului local Ollama.")
    ap.add_argument("--secrets", default=str(ROOT / ".streamlit" / "secrets.toml"))
    ap.add_argument("--timeout", type=float, default=300.0, help="secunde pentru cererea /api/chat")
    ap.add_argument("--num-ctx", type=int, default=4096)
    args = ap.parse_args(argv)

    cfg = load_config(args.secrets)
    if cfg is None:
        print("LLM neconfigurat: lipsește LLM_URL sau LLM_MODEL (mediu sau secrets.toml).")
        return 1
    print(f"Server: {cfg.url} · model: {cfg.model}")

    t0 = time.perf_counter()
    pr = ping(cfg)
    print(f"Ping: {'OK' if pr.ok else 'EȘEC'} în {time.perf_counter() - t0:.2f} s"
          + (f" · {pr.reason}" if pr.reason else ""))
    if not pr.ok:
        if pr.models:
            print("Modele instalate: " + ", ".join(pr.models))
        return 2

    pack = fact_pack(FACTS)
    user = ("Date (cheie = valoare unitate (data)):\n" + pack_to_text(pack)
            + "\n\nScrie în `rezumat` două propoziții despre randamentele SUA și volatilitate. "
            "În `chei_folosite` pune cheile din date pe care te sprijini.")
    t0 = time.perf_counter()
    try:
        res = chat(cfg, SYSTEM, user, schema=SCHEMA, num_ctx=args.num_ctx, timeout=args.timeout)
    except LlmError as exc:
        print(f"Cerere: EȘEC după {time.perf_counter() - t0:.1f} s · {exc}")
        return 3
    wall = time.perf_counter() - t0

    def fmt(v, spec):
        return "N/A" if v is None else format(v, spec)

    print(f"Cerere: OK · ceas {wall:.1f} s · Ollama total {fmt(res.total_s, '.1f')} s · "
          f"tokeni intrare {fmt(res.prompt_tokens, 'd')} · ieșire {fmt(res.output_tokens, 'd')} · "
          f"{fmt(res.tokens_per_s, '.1f')} token/s")
    print("Răspuns JSON:")
    print(json.dumps(res.data, ensure_ascii=False, indent=2))

    bad_keys = [k for k in res.data.get("chei_folosite") or [] if k not in pack]
    if bad_keys:
        print("Chei inexistente în date: " + ", ".join(map(str, bad_keys)))
    missing = verify_numbers(str(res.data.get("rezumat", "")), pack, allowed=ALLOWED)
    if missing:
        print("Numere fără acoperire: " + ", ".join(t.text for t in missing))
        return 4
    print("Verificator: toate numerele din rezumat există în date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
