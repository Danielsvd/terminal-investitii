#!/bin/bash
# Creează (sau recreează) iconița „Terminal Mac” în folderul aplicației. Se rulează o singură dată, pe Mac.
# Folosire:  "$HOME/Documente Pyton/Aplicatie Financiara/terminal-investitii/deploy/mac/install-app.sh"
# Nu pornește nimic automat și nu scrie în afara folderului aplicației.
set -euo pipefail

[ "$(uname)" = "Darwin" ] || { echo "EROARE: scriptul e doar pentru Mac"; exit 1; }
BASE="${TERMINAL_BASE:-$HOME/Documente Pyton/Aplicatie Financiara}"
SRC="$(cd "$(dirname "$0")" && pwd)"
APP="$BASE/Terminal Mac.app"
PLIST="$APP/Contents/Info.plist"
RES="$APP/Contents/Resources"

if pgrep -f "Terminal Mac.app/Contents/MacOS" >/dev/null; then
    echo "EROARE: „Terminal Mac” e deschisă. Închide-o (clic dreapta pe iconiță, Quit) și rulează din nou."; exit 1
fi
rm -rf "$APP"
osacompile -s -o "$APP" "$SRC/terminal-mac.applescript"      # -s: rămâne deschisă până la Quit
install -m 755 "$SRC/app-mac.sh" "$RES/app-mac.sh"
install -m 644 "$SRC/terminal-mac.icns" "$RES/applet.icns"
rm -f "$RES/Assets.car"                                      # altfel macOS nou arată iconița standard de script
/usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$PLIST" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Delete :CFBundleIdentifier" "$PLIST" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string ro.svd.terminal-mac" "$PLIST"
xattr -cr "$APP"
codesign --force --deep --sign - "$APP"                       # semnătură locală, refăcută după schimbarea resurselor
codesign --verify "$APP" && echo "OK: $APP"
open -R "$APP"
echo "Trage „Terminal Mac” din fereastra Finder în Dock."
