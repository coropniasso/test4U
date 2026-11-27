"""失敗回数の記録（data/minutes_state.json）と、同時実行を防ぐロックファイル。"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .transcript import atomic_write_text

log = logging.getLogger(__name__)


class FailureLedger:
    """キーは "transcribe:<ファイル名>" または "minutes:<conversation_id>"。"""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                log.warning("状態ファイル %s を読めなかったため、空として扱います", path)

    def attempts(self, key: str) -> int:
        return int(self.data.get(key, {}).get("attempts", 0))

    def record_failure(self, key: str, error: str) -> int:
        entry = self.data.setdefault(key, {"attempts": 0})
        entry["attempts"] = int(entry.get("attempts", 0)) + 1
        entry["last_error"] = error[:2000]
        entry["last_attempt_at"] = datetime.now().isoformat(timespec="seconds")
        self.save()
        return entry["attempts"]

    def clear(self, key: str) -> None:
        if self.data.pop(key, None) is not None:
            self.save()

    def reset_all(self) -> int:
        n = len(self.data)
        self.data = {}
        self.save()
        return n

    def save(self) -> None:
        atomic_write_text(self.path, json.dumps(self.data, ensure_ascii=False, indent=1))


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def run_lock(path: Path, stale_hours: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        age_h = (time.time() - path.stat().st_mtime) / 3600
        if age_h < stale_hours:
            raise AlreadyRunning(
                f"別の実行が進行中です（{path}、{age_h:.1f}時間前に作成）。"
                f"前回の実行が異常終了した場合は、このファイルを削除してください。"
            )
        log.warning("古いロックファイル（%.1f時間前）を削除して続行します", age_h)
        path.unlink()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, f"pid={os.getpid()} started={datetime.now().isoformat(timespec='seconds')}\n".encode())
        os.close(fd)
        yield
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
