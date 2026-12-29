# Rulare pe serverul propriu (Ubuntu)

Aplicația oficială rulează din `~/apps/terminal-investitii` (branch `main`), ca serviciu
`terminal-investitii.service`, accesibilă doar prin Tailscale. Cheia (`.streamlit/secrets.toml`) stă
doar pe server și nu intră niciodată în repo.

## Jobul IV_istoric

- Cod: `tools/iv_snapshot.py` (aceleași calcule ca aplicația: expirarea 20–45 de zile, IV la bani).
- Simboluri: cele SUA din foaia `Portofoliu` (Currency USD) și din `watchlist`, citite la fiecare rulare.
- Programare: `systemd/iv-snapshot.timer`, luni–vineri 15:30 ora New York. Scrie cel mult un rând pe
  (zi, simbol); dacă aplicația a salvat deja în ziua respectivă, sare. În afara ședinței nu scrie nimic.
- Probă fără scriere: `.venv/bin/python -m tools.iv_snapshot --dry-run`.
- Jurnal: `journalctl -u iv-snapshot -n 50 --no-pager`. Următoarea rulare: `systemctl list-timers iv-snapshot.timer`.

## Jobul Pilon II (deținerile fondurilor de pensii)

- Cod: `tools/pilon2/` (`fetch.py` descarcă rapoartele Anexa 12, `parse.py` le citește, `run.py` scrie foile
  `Pilon2_detineri` și `ISIN_map`). Folder dedicat: `~/apps/pilon2/` (mediul `.venv`, arhiva `pdf/`,
  `surse.json` opțional pentru adresele paginilor de rapoarte).
- Mediul separat, cu același Python ca aplicația:
  ```bash
  ~/apps/terminal-investitii/.venv/bin/python -m venv ~/apps/pilon2/.venv
  ~/apps/pilon2/.venv/bin/pip install -r ~/apps/terminal-investitii/tools/pilon2/requirements.txt
  ```
- Probă fără scriere: `cd ~/apps/terminal-investitii && ~/apps/pilon2/.venv/bin/python -m tools.pilon2.run --data-dir ~/apps/pilon2 --proba`.
- Istoricul (o singură dată): `... -m tools.pilon2.run --data-dir ~/apps/pilon2 --luni 30 --istoric`.
- Programare: `systemd/pilon2-snapshot.timer`, pe 5 și pe 20 ale lunii. Un raport cu probleme nu se scrie (apare
  „RESPINS” în jurnal). Jurnal: `journalctl -u pilon2-snapshot -n 80 --no-pager`.
- Timerul se instalează doar după ce codul e în `main` (rulează din checkout-ul aplicației).
- Notificare Telegram (opțională): `~/apps/pilon2/telegram.json` cu `{"token": "<tokenul botului>", "chat_id": "<id-ul tău>"}`,
  drepturi `chmod 600`. După fiecare rulare care scrie (nu și la `--proba`) vine un rezumat: rapoarte noi, RESPINSE,
  rânduri scrise; la o eroare, mesajul ei. Fișierul nu intră în repo.
- NN publică pe pagină doar raportul curent; lunile vechi se scot din arhiva `.zip` a fondului Pilon II
  („…fond pensii private 2021 - 2026.zip”; pagina are și arhivele NN Activ/Optim, excluse prin `filtru_zip`).
  Arhiva se păstrează în `pdf/nn/_arhiva.zip` + `_arhiva.url` și se descarcă din nou cel mult o dată la 30 de zile.

## Jobul SEC (insideri + fonduri 13F → jurnal + Telegram)

- Cod: `tools/sec/run.py` (logica în `analytics/sec_alerts.py`). Folosește mediul jobului Pilon II
  (`~/apps/pilon2/.venv`: aceleași pachete) și botul lui (`~/apps/pilon2/telegram.json`). Starea alertelor 13F:
  `~/apps/sec/state.json` (creat la prima rulare).
- Ce face, luni–vineri la 07:43: ia acțiunile americane deținute (`Tranzactii`) + `watchlist`; scrie în foaia
  `SEC_insideri_jurnal` (creată la prima rulare) tranzacțiile din rapoartele Form 4 noi; trimite pe Telegram doar
  dacă: un insider a cumpărat pe piață (cod P) ≥ 50.000 $ într-un raport, sau un fond concentrat (13F) a deschis
  sau închis poziția. Prima rulare doar înregistrează (mesaj „Rulare inițială”).
- Probă fără scriere și fără Telegram (afișează mesajul care ar pleca):
  `cd ~/apps/terminal-investitii && ~/apps/pilon2/.venv/bin/python -m tools.sec.run --state-dir ~/apps/sec --proba`.
- Programare: `systemd/sec-snapshot.timer`. Jurnal: `journalctl -u sec-snapshot -n 80 --no-pager`.

# Instanța de pe Mac (Etapa 6, LLM local)

A doua instanță a aplicației, pe MacBook, pentru funcțiile LLM (Ollama local). Același cod (`main`), aceleași
foi; joburile programate (IV, Pilon II, SEC, Telegram) rămân DOAR pe server. Accesibilă doar de pe Mac
(`127.0.0.1:8501`).

- Tot ce ține de aplicație pe Mac stă în `~/Documente Pyton/Aplicatie Financiara/` (cerința lui Daniel).
- Cod: `~/Documente Pyton/Aplicatie Financiara/terminal-investitii` (clonă `main`), Python 3.11 prin `uv` în `.venv`
  (interpretorul în `~/Documente Pyton/Aplicatie Financiara/.python`, prin `UV_PYTHON_INSTALL_DIR`).
- Secretele: `.streamlit/secrets.toml` copiat de pe server, `chmod 600`; nu intră în repo.
- Copiile seriilor (FRED, BCE): `~/Documente Pyton/Aplicatie Financiara/data/series_store` (`TERMINAL_SERIES_STORE`).
- Cache-uri: FinBERT în `.../cache/huggingface` (`HF_HOME`), fonturile matplotlib în `.../cache/matplotlib`
  (`MPLCONFIGDIR`), setate de `run-mac.sh`. Rămân în afară: `uv` (Homebrew), cache-ul mic de fusuri orare al
  yfinance (`~/Library/Caches/py-yfinance`) și modelele Ollama (`~/.ollama`, existente dinainte).
- Pornire (manuală, decizia D3): `"$HOME/Documente Pyton/Aplicatie Financiara/terminal-investitii/deploy/mac/run-mac.sh"`; oprire: Ctrl + C.
  Scriptul ridică limita de fișiere deschise la 10240 (implicit pe macOS: 256), altfel descărcările în paralel
  de la Yahoo cad cu `unable to open database file` și erori curl (77)/(6)/(27).
- Pornire din Dock: `deploy/mac/install-app.sh` (o singură dată) creează `Terminal Mac.app` în folderul aplicației. Clic pe
  iconiță = pornește aplicația și deschide fereastra; Quit pe iconiță (clic dreapta sau Cmd + Q) = o oprește. Închiderea
  ferestrei Chrome NU oprește aplicația. Nimic nu pornește la login. Jurnalul: `data/log/terminal-mac.log`.
  O instanță pornită din terminal nu e oprită de iconiță. După o schimbare a lui `app-mac.sh` se rulează din nou instalarea.
- Actualizare din `main`: `"$HOME/Documente Pyton/Aplicatie Financiara/terminal-investitii/deploy/mac/update-mac.sh"`, apoi repornire cu `run-mac.sh`.
  Refuză dacă nu ești pe `main` sau dacă ai modificări locale.
- Testarea unui branch de funcție: `git switch feat/...` și `run-mac.sh`; la final `git switch main`.
