from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from kijun.config import Config  # noqa: E402


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config()
    root = tmp_path / "myrec-test"
    c.paths.inbox = root / "inbox"
    c.paths.processed = root / "processed"
    c.paths.transcripts = root / "transcripts"
    c.paths.minutes = root / "minutes"
    c.paths.work_dir = tmp_path / "data" / "work"
    c.paths.state_file = tmp_path / "data" / "minutes_state.json"
    c.paths.log_dir = tmp_path / "data" / "logs"
    c.paths.inbox.mkdir(parents=True)
    return c


def put_audio(cfg: Config, name: str, age_minutes: float = 60, content: bytes = b"audio") -> Path:
    p = cfg.paths.inbox / name
    p.write_bytes(content)
    t = time.time() - age_minutes * 60
    os.utime(p, (t, t))
    return p
