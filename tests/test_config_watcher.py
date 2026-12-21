"""Configurația Streamlit: file watcher-ul e oprit (zgomot transformers/torchvision în jurnal, 21.12.2026), iar tema
rămâne neatinsă."""
import tomllib
from pathlib import Path

CFG = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"


def test_file_watcher_oprit_si_tema_pastrata():
    cfg = tomllib.loads(CFG.read_text(encoding="utf-8"))
    assert cfg["server"]["fileWatcherType"] == "none"
    assert {"dark", "light"} <= set(cfg["theme"])
