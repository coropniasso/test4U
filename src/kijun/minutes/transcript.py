"""文字起こし結果のファイル（transcripts/<conversation_id>.json）の読み書き。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..transcribe.base import Utterance


@dataclass
class TranscriptRecord:
    conversation_id: str
    source_file: str
    source_size: int
    processed_path: str
    recorded_at: datetime
    recorded_at_source: str
    setting_format: str | None
    setting_kind: str | None
    duration_sec: float
    transcribed_at: datetime
    transcriber: dict
    diarization: dict
    utterances: list[Utterance]
    timing_sec: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    audio_purged_at: datetime | None = None

    def to_json(self) -> str:
        d = {
            "conversation_id": self.conversation_id,
            "source_file": self.source_file,
            "source_size": self.source_size,
            "processed_path": self.processed_path,
            "recorded_at": self.recorded_at.isoformat(),
            "recorded_at_source": self.recorded_at_source,
            "setting_format": self.setting_format,
            "setting_kind": self.setting_kind,
            "duration_sec": self.duration_sec,
            "transcribed_at": self.transcribed_at.isoformat(timespec="seconds"),
            "transcriber": self.transcriber,
            "diarization": self.diarization,
            "timing_sec": self.timing_sec,
            "warnings": self.warnings,
            "audio_purged_at": self.audio_purged_at.isoformat(timespec="seconds") if self.audio_purged_at else None,
            "utterances": [u.to_dict() for u in self.utterances],
        }
        return json.dumps(d, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: Path) -> "TranscriptRecord":
        d = json.loads(path.read_text(encoding="utf-8"))
        purged = d.get("audio_purged_at")
        return cls(
            conversation_id=d["conversation_id"],
            source_file=d["source_file"],
            source_size=int(d.get("source_size", 0)),
            processed_path=d["processed_path"],
            recorded_at=datetime.fromisoformat(d["recorded_at"]),
            recorded_at_source=d["recorded_at_source"],
            setting_format=d.get("setting_format"),
            setting_kind=d.get("setting_kind"),
            duration_sec=float(d["duration_sec"]),
            transcribed_at=datetime.fromisoformat(d["transcribed_at"]),
            transcriber=d.get("transcriber", {}),
            diarization=d.get("diarization", {}),
            utterances=[Utterance.from_dict(u) for u in d.get("utterances", [])],
            timing_sec=d.get("timing_sec", {}),
            warnings=list(d.get("warnings", [])),
            audio_purged_at=datetime.fromisoformat(purged) if purged else None,
        )

    def save(self, path: Path) -> None:
        atomic_write_text(path, self.to_json())


def atomic_write_text(path: Path, text: str) -> None:
    """一時ファイルに書いてから置き換える。書き込み途中のファイルを iCloud が同期しないようにするため。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
