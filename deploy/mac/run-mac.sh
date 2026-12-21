#!/bin/bash
# Pornește instanța aplicației de pe Mac (Etapa 6, varianta E): doar pe 127.0.0.1:8501.
# Folosire:  "$HOME/Documente Pyton/Aplicatie Financiara/terminal-investitii/deploy/mac/run-mac.sh"     (oprire: Ctrl + C în aceeași fereastră)
# Nu scrie nimic în repo; copiile seriilor (FRED, BCE) merg în ~/Documente Pyton/Aplicatie Financiara/data/series_store.
set -euo pipefail

BASE="$HOME/Documente Pyton/Aplicatie Financiara"   # tot ce ține de aplicație stă aici (cerința lui Daniel)
REPO="${TERMINAL_REPO:-$BASE/terminal-investitii}"
PORT="${TERMINAL_PORT:-8501}"
cd "$REPO"

[ -x .venv/bin/python ] || { echo "EROARE: lipsește $REPO/.venv (vezi deploy/README.md, „Instanța de pe Mac”)"; exit 1; }
[ -f .streamlit/secrets.toml ] || { echo "EROARE: lipsește .streamlit/secrets.toml (se copiază de pe server)"; exit 1; }

# macOS dă implicit 256 de fișiere deschise pe proces; descărcările în paralel (yfinance, preîncărcare)
# o depășesc și cad cu „unable to open database file”, curl (77)/(6)/(27). Pe server limita e mare.
ulimit -n 10240 2>/dev/null || ulimit -n "$(ulimit -Hn)"
echo "Limita de fișiere deschise: $(ulimit -n)"

if curl -fs "http://127.0.0.1:$PORT/_stcore/health" >/dev/null 2>&1; then
    echo "EROARE: pe portul $PORT rulează deja o aplicație. Oprește-o întâi (Ctrl + C în fereastra ei)."
    exit 1
fi

export TERMINAL_SERIES_STORE="${TERMINAL_SERIES_STORE:-$BASE/data/series_store}"
mkdir -p "$TERMINAL_SERIES_STORE"
# Modelul FinBERT (~420 MB, Hugging Face) și cache-ul de fonturi matplotlib tot în folderul aplicației.
export HF_HOME="${HF_HOME:-$BASE/cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$BASE/cache/matplotlib}"
mkdir -p "$HF_HOME" "$MPLCONFIGDIR"
echo "Branch: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port "$PORT"
