"""音声の保存期間の管理（作業表 #9、CLAUDE.md 2章「音声は文字起こし完了後30日で削除」）。

削除するのは processed にある音声だけで、文字起こし（JSON）と議事録（Markdown）は削除しない。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..config import Config

log = logging.getLogger(__name__)


@dataclass
class PurgeTarget:
    conversation_id: str
    audio_path: Path
    transcript_path: Path
    transcribed_at: datetime
    age_days: int


def find_purge_targets(cfg: Config, now: datetime) -> list[PurgeTarget]:
    from ..minutes.transcript import TranscriptRecord

    targets: list[PurgeTarget] = []
    if not cfg.paths.transcripts.is_dir():
        return targets
    for tpath in sorted(cfg.paths.transcripts.glob("*.json")):
        try:
            rec = TranscriptRecord.load(tpath)
        except Exception as e:
            log.warning("%s を読めませんでした: %s", tpath.name, e)
            continue
        age = (now - rec.transcribed_at).days
        audio = cfg.paths.processed / rec.processed_path
        if age >= cfg.retention.audio_days and audio.exists():
            targets.append(PurgeTarget(rec.conversation_id, audio, tpath, rec.transcribed_at, age))
    return targets


def purge(cfg: Config, targets: list[PurgeTarget], now: datetime) -> list[Path]:
    from ..minutes.transcript import TranscriptRecord

    deleted: list[Path] = []
    for t in targets:
        try:
            t.audio_path.unlink()
        except FileNotFoundError:
            continue
        except OSError as e:
            log.error("%s を削除できませんでした: %s", t.audio_path, e)
            continue
        deleted.append(t.audio_path)
        log.info("保存期間（%d日）を過ぎた音声を削除しました: %s", cfg.retention.audio_days, t.audio_path.name)
        rec = TranscriptRecord.load(t.transcript_path)
        rec.audio_purged_at = now
        rec.save(t.transcript_path)
    return deleted
