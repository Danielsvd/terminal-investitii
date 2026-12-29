#!/bin/bash
# Actualizează instanța de pe Mac din `main` (echivalentul lui deploy-terminal.sh de pe server).
# Folosire:  "$HOME/Documente Pyton/Aplicatie Financiara/terminal-investitii/deploy/mac/update-mac.sh"
# Pornirea e manuală (decizia D3): după actualizare, repornește cu deploy/mac/run-mac.sh.
set -euo pipefail

BASE="$HOME/Documente Pyton/Aplicatie Financiara"   # tot ce ține de aplicație stă aici (cerința lui Daniel)
REPO="${TERMINAL_REPO:-$BASE/terminal-investitii}"
PORT="${TERMINAL_PORT:-8501}"
cd "$REPO"

UV="$(command -v uv || true)"
[ -n "$UV" ] || { echo "EROARE: uv lipsește (brew install uv)"; exit 1; }

branch="$(git rev-parse --abbrev-ref HEAD)"
[ "$branch" = "main" ] || { echo "EROARE: ești pe '$branch', nu pe main. Rulează: git switch main"; exit 1; }
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "EROARE: modificări locale în fișiere urmărite; nu actualizez peste ele:"
    git status --short --untracked-files=no
    exit 1
fi

before="$(git rev-parse --short HEAD)"
git fetch --quiet origin main
git merge --ff-only --quiet origin/main
after="$(git rev-parse --short HEAD)"
echo "main: $before -> $after"

# Aceeași instalare ca pe server (deploy-terminal.sh): indexul PyTorch e al doilea index.
"$UV" pip install --quiet --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt

.venv/bin/python -c "import sys, streamlit, torch, transformers, prophet; print('Python', sys.version.split()[0], '| streamlit', streamlit.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__)"
.venv/bin/python -m py_compile app.py ai_engine.py
echo "Compilare app.py și ai_engine.py: OK"

if curl -fs "http://127.0.0.1:$PORT/_stcore/health" >/dev/null 2>&1; then
    echo "ATENȚIE: aplicația rulează încă pe codul vechi. Oprește-o (Quit pe iconița „Terminal Mac” sau Ctrl + C în fereastra ei) și pornește-o din iconiță sau cu:"
else
    echo "Pornește aplicația:"
fi
echo "  \"$REPO/deploy/mac/run-mac.sh\""
