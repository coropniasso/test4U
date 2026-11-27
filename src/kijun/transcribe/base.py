"""文字起こしと話者分離の共通の型。

GPU に触る実装（faster_whisper_impl.py、pyannote_impl.py）はこのファイルを import するが、
このファイル自体は torch も faster-whisper も import しない。テストと議事録作成側から安全に使うため。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class TranscribedSegment:
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class SpeakerTurn:
    start_sec: float
    end_sec: float
    speaker_label: str


@dataclass
class Utterance:
    seq: int
    speaker_label: str | None
    start_sec: float
    end_sec: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Utterance":
        return cls(
            seq=int(d["seq"]),
            speaker_label=d.get("speaker_label"),
            start_sec=float(d["start_sec"]),
            end_sec=float(d["end_sec"]),
            text=str(d["text"]),
        )


class Transcriber(Protocol):
    model_name: str

    def transcribe(self, audio: np.ndarray) -> list[TranscribedSegment]:
        """16kHz モノラルの float32 波形を受け取り、区間ごとの文字起こしを返す。"""
        ...


class Diarizer(Protocol):
    model_name: str

    def diarize(self, audio: np.ndarray) -> list[SpeakerTurn]:
        """16kHz モノラルの float32 波形を受け取り、話者の区間を返す。"""
        ...


def format_timestamp(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
