"""Iconița „Terminal Mac”: deploy/mac/app-mac.sh pornește, deschide și oprește aplicația (server fals, fără Streamlit)."""
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "mac" / "app-mac.sh"
pytestmark = pytest.mark.skipif(any(shutil.which(x) is None for x in ("bash", "curl", "ps")), reason="lipsesc uneltele de sistem")

SERVER = """import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


@pytest.fixture
def mac(tmp_path):
    """Folder cu spații în nume (ca pe Mac), run-mac.sh fals și un `open` care doar notează ce i s-a cerut."""
    base = tmp_path / "Documente Pyton" / "Aplicatie Financiara"
    run = base / "terminal-investitii" / "deploy" / "mac" / "run-mac.sh"
    run.parent.mkdir(parents=True)
    (base / "server.py").write_text(SERVER)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    run.write_text(f'#!/bin/bash\nexec "{sys.executable}" "{base}/server.py" {port} streamlit run app.py\n')
    run.chmod(0o755)
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, body in (("open", f'echo "$@" >> "{tmp_path}/open.txt"'), ("lsof", f'test -f "{tmp_path}/conectat"')):
        (fake / name).write_text(f"#!/bin/bash\n{body}\n")
        (fake / name).chmod(0o755)
    env = {**os.environ, "TERMINAL_BASE": str(base), "TERMINAL_PORT": port, "PATH": f"{fake}:{os.environ['PATH']}"}
    env.pop("TERMINAL_REPO", None)

    def call(verb):
        return subprocess.run(["bash", str(SCRIPT), verb], env=env, capture_output=True, text=True, timeout=30)

    call.base, call.run, call.tmp, call.port = base, run, tmp_path, port
    yield call
    call("stop")


def _wait_ready(mac, strict=True):
    for _ in range(50):
        out = mac("ready")
        if out.stdout.strip() == "ready":
            return
        assert out.returncode == 0 or not strict, out.stderr
        time.sleep(0.1)
    raise AssertionError("serverul fals nu a pornit")


def test_porneste_o_singura_data_si_se_opreste(mac):
    pidfile = mac.base / "data" / "terminal-mac.pid"
    assert mac("start").returncode == 0
    _wait_ready(mac)
    pid = pidfile.read_text()
    assert mac("start").returncode == 0 and pidfile.read_text() == pid      # al doilea clic nu mai pornește una
    assert mac("stop").returncode == 0 and not pidfile.exists()
    assert mac("ready").returncode == 1


def test_fereastra_noua_doar_daca_nu_e_una_deschisa(mac):
    mac("open")
    (mac.tmp / "conectat").touch()
    mac("open")
    first, second = (mac.tmp / "open.txt").read_text().splitlines()
    assert f"--app=http://127.0.0.1:{mac.port}" in first and "--app" not in second


def test_pornirea_esuata_arata_jurnalul(mac):
    mac.run.write_text("#!/bin/bash\necho 'EROARE: lipseste .venv'\nexit 1\n")
    assert mac("start").returncode == 0
    time.sleep(0.5)
    out = mac("ready")
    assert out.returncode == 1 and "EROARE: lipseste .venv" in out.stderr


def test_stop_nu_atinge_alt_proces(mac):
    """Instanța pornită din terminal (fără PID salvat) și un PID refolosit de alt program rămân în viață."""
    other = subprocess.Popen(["bash", str(mac.run)])
    sleeper = subprocess.Popen(["sleep", "60"])
    try:
        _wait_ready(mac, strict=False)
        assert mac("start").returncode == 0 and not (mac.base / "data" / "terminal-mac.pid").exists()
        mac("stop")
        assert other.poll() is None
        (mac.base / "data").mkdir(exist_ok=True)
        (mac.base / "data" / "terminal-mac.pid").write_text(str(sleeper.pid))
        mac("stop")
        assert sleeper.poll() is None
    finally:
        for p in (other, sleeper):
            p.kill()
            p.wait()

