"""data/prefetch.py și data/global_sources.py: rulare în paralel, erori izolate, inițializarea firelor, lista seriilor."""
import threading
import time

from data import prefetch
from data.global_sources import GLOBAL_ECB, GLOBAL_FRED


def test_paralel_asteapta_cea_mai_lenta_nu_suma():
    tasks = [(f"s{i}", lambda: time.sleep(0.3)) for i in range(6)]
    res = prefetch.run_parallel(tasks, max_workers=6)
    assert res["ok"] == 6 and res["failed"] == []
    assert res["seconds"] < 1.0          # secvențial ar fi 1,8 s


def test_eroarea_unei_serii_nu_le_opreste_pe_celelalte():
    done = []

    def ok(name):
        return lambda: done.append(name)

    def bad():
        raise TimeoutError("BCE read timed out")
    res = prefetch.run_parallel([("a", ok("a")), ("bce", bad), ("b", ok("b"))], max_workers=2)
    assert sorted(done) == ["a", "b"] and res["failed"] == ["bce"] and res["ok"] == 2


def test_initializarea_ruleaza_in_fiecare_fir():
    marks, lock = set(), threading.Lock()

    def init():
        with lock:
            marks.add(threading.current_thread().name)
    seen = set()

    def task():
        time.sleep(0.05)
        seen.add(threading.current_thread().name)
    prefetch.run_parallel([(str(i), task) for i in range(4)], max_workers=4, thread_init=init)
    assert seen and seen <= marks          # fiecare fir care a lucrat a fost inițializat


def test_lista_goala():
    assert prefetch.run_parallel([]) == {"ok": 0, "failed": [], "seconds": 0.0}


def test_lista_seriilor_forma_si_fara_dubluri():
    assert len(GLOBAL_FRED) == len(set(GLOBAL_FRED)) and len(GLOBAL_ECB) == len(set(GLOBAL_ECB))
    assert all(isinstance(c, str) and c and isinstance(d, int) and d > 0 for c, d in GLOBAL_FRED)
    assert all("/" in k and isinstance(n, int) and n > 0 for k, n in GLOBAL_ECB)
    # seriile care au costat cel mai mult pe test1 (21.12.2026) sunt în listă
    for key in ("HICP/M.DE.N.000000.4D0.ANR", "IRS/M.DE.L.L40.CI.0000.EUR.N.Z", "FM/B.U2.EUR.4F.KR.DFR.LEV"):
        assert any(k == key for k, _ in GLOBAL_ECB), key
