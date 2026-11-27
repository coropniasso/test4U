"""GPU・外部サービスの代わりに使う偽の実装。"""

from __future__ import annotations

import json
from pathlib import Path

from kijun.minutes.llm import LLMError, LLMUnavailable
from kijun.minutes.models import ActionItem, Decision, MinutesDraft, OpenIssue, Point, Topic


def fake_raw(n_utt: int = 6, step: float = 30.0, diar_status: str = "ok") -> dict:
    utts = [
        {
            "seq": i,
            "speaker_label": f"SPEAKER_0{i % 2}" if diar_status == "ok" else None,
            "start_sec": i * step,
            "end_sec": i * step + step - 1,
            "text": f"発言{i}です。",
        }
        for i in range(n_utt)
    ]
    return {
        "duration_sec": n_utt * step,
        "transcriber": {"model": "faster-whisper/fake", "device": "cpu"},
        "diarization": {"status": diar_status, "model": "fake-diar" if diar_status == "ok" else None, "error": None},
        "timing_sec": {"transcribe": 1.0, "diarize": 0.5},
        "utterances": utts,
    }


class FakeTranscriber:
    def __init__(self, raw: dict | None = None, fail: bool = False):
        self.raw = raw or fake_raw()
        self.fail = fail
        self.calls: list[Path] = []

    def __call__(self, audio: Path, out: Path) -> dict:
        self.calls.append(audio)
        assert audio.exists(), "作業用コピーが存在すること"
        if self.fail:
            raise RuntimeError("偽の文字起こしの失敗")
        out.write_text(json.dumps(self.raw, ensure_ascii=False), encoding="utf-8")
        return self.raw


def draft_for_seqs(seqs: list[int], label: str = "") -> MinutesDraft:
    return MinutesDraft(
        title=f"題名{label}",
        summary=[f"要旨{label}"],
        topics=[Topic(title=f"議題{label}", points=[Point(text="要点", seq=seqs[:1])])],
        decisions=[Decision(text=f"決定{label}", seq=seqs[:1])],
        action_items=[ActionItem(task=f"作業{label}", owner=None, due=None, seq=seqs[-1:])],
        open_issues=[OpenIssue(text="未決", seq=[])],
    )


class FakeLLM:
    name = "fake/llm"

    def __init__(self, available: bool = True, fail_reduce: bool = False, fail_all: bool = False, extra_seq: int | None = None):
        self.available = available
        self.fail_reduce = fail_reduce
        self.fail_all = fail_all
        self.extra_seq = extra_seq
        self.calls: list[tuple[str, str]] = []

    def check_available(self) -> None:
        if not self.available:
            raise LLMUnavailable("偽の LLM は使えない")

    def generate(self, system, user, schema):
        self.calls.append((system, user))
        if self.fail_all:
            raise LLMError("偽の失敗")
        if "区間ごとの下書き" in user:
            if self.fail_reduce:
                raise LLMError("まとめの失敗")
            return draft_for_seqs([0, 1], "全体")
        seqs = [int(line[1:].split("]")[0]) for line in user.splitlines() if line.startswith("[")]
        if self.extra_seq is not None:
            seqs = seqs + [self.extra_seq]
        return draft_for_seqs(seqs)
