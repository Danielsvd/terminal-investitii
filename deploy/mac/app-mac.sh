#!/bin/bash
# Motorul iconiței „Terminal Mac” (install-app.sh îl copiază în aplicație). Se poate folosi și din terminal:
#   app-mac.sh start   pornește aplicația în fundal, dacă nu rulează deja (se întoarce imediat)
#   app-mac.sh ready   „ready” / „starting”; dacă pornirea a eșuat, ultimele rânduri din jurnal și cod 1
#   app-mac.sh open    deschide fereastra (sau aduce Chrome în față, dacă fereastra e deja deschisă)
#   app-mac.sh stop    oprește DOAR procesul pornit de iconiță; unul pornit din terminal rămâne neatins
set -euo pipefail

BASE="${TERMINAL_BASE:-$HOME/Documente Pyton/Aplicatie Financiara}"
REPO="${TERMINAL_REPO:-$BASE/terminal-investitii}"
PORT="${TERMINAL_PORT:-8501}"
URL="http://127.0.0.1:$PORT"
PIDFILE="$BASE/data/terminal-mac.pid"
LOG="$BASE/data/log/terminal-mac.log"

healthy() { curl -fs --max-time 3 "$URL/_stcore/health" >/dev/null 2>&1; }

# PID-ul pornit de iconiță, doar dacă procesul trăiește și e chiar aplicația (un PID poate fi refolosit de sistem)
our_pid() {
    local pid
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    case "$pid" in ''|*[!0-9]*) return 1 ;; esac
    case "$(ps -ww -p "$pid" -o args= 2>/dev/null || true)" in
        *defunct*) return 1 ;;      # proces încheiat, rămas încă în listă
        *"streamlit run app.py"*|*run-mac.sh*) echo "$pid" ;;
        *) return 1 ;;
    esac
}

case "${1:-}" in
start)
    if healthy || our_pid >/dev/null; then exit 0; fi
    [ -x "$REPO/deploy/mac/run-mac.sh" ] || { echo "Lipsește $REPO/deploy/mac/run-mac.sh" >&2; exit 1; }
    mkdir -p "$(dirname "$LOG")"
    if [ -f "$LOG" ]; then mv -f "$LOG" "$LOG.anterior"; fi
    # O aplicație pornită din Dock nu are limba setată; headless: Streamlit nu deschide și el o pagină în browser
    export LANG="${LANG:-en_US.UTF-8}" PYTHONUNBUFFERED=1 STREAMLIT_SERVER_HEADLESS=true
    nohup "$REPO/deploy/mac/run-mac.sh" >"$LOG" 2>&1 </dev/null &
    echo $! >"$PIDFILE"
    ;;
ready)
    if healthy; then echo ready
    elif our_pid >/dev/null; then echo starting
    else
        { echo "Aplicația nu a pornit. Ultimele rânduri din jurnal:"; tail -n 8 "$LOG" 2>/dev/null || true; echo "Jurnalul: $LOG"; } >&2
        exit 1
    fi
    ;;
open)
    if lsof -nP -iTCP:"$PORT" -sTCP:ESTABLISHED >/dev/null 2>&1; then
        open -a "Google Chrome" 2>/dev/null || open "$URL"
    else
        open -na "Google Chrome" --args --app="$URL" 2>/dev/null || open "$URL"
    fi
    ;;
stop)
    if pid="$(our_pid)"; then
        kill "$pid" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            our_pid >/dev/null || break
            sleep 0.5
        done
        if our_pid >/dev/null; then kill -9 "$pid" 2>/dev/null || true; fi
    fi
    rm -f "$PIDFILE"
    ;;
*)
    echo "Folosire: app-mac.sh start | ready | open | stop" >&2
    exit 2
    ;;
esac
