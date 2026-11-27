"""文字起こしの区間と話者の区間を突き合わせ、発話（Utterance）の列を作る。"""

from __future__ import annotations

from .base import SpeakerTurn, TranscribedSegment, Utterance


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers(
    segments: list[TranscribedSegment], turns: list[SpeakerTurn]
) -> list[tuple[TranscribedSegment, str | None]]:
    """各区間に、時間の重なりが最も長い話者を割り当てる。重なりが無ければ None。"""
    turns = sorted(turns, key=lambda t: t.start_sec)
    result: list[tuple[TranscribedSegment, str | None]] = []
    for seg in segments:
        totals: dict[str, float] = {}
        for t in turns:
            if t.start_sec >= seg.end_sec:
                break
            ov = _overlap(seg.start_sec, seg.end_sec, t.start_sec, t.end_sec)
            if ov > 0:
                totals[t.speaker_label] = totals.get(t.speaker_label, 0.0) + ov
        label = max(totals, key=lambda k: totals[k]) if totals else None
        result.append((seg, label))
    return result


def build_utterances(
    segments: list[TranscribedSegment],
    turns: list[SpeakerTurn],
    merge_gap_sec: float = 1.0,
    max_utterance_sec: float = 60.0,
) -> list[Utterance]:
    """話者を割り当て、同じ話者の連続する区間を1つの発話にまとめる。

    まとめる条件：同じ話者で、前の区間の終わりから次の区間の始まりまでが merge_gap_sec 以下で、
    まとめた後の長さが max_utterance_sec 以下。話者が不明（None）の区間同士もまとめる。
    """
    assigned = assign_speakers(
        [s for s in segments if s.text.strip()], turns
    )
    utterances: list[Utterance] = []
    for seg, label in assigned:
        text = seg.text.strip()
        if utterances:
            last = utterances[-1]
            if (
                last.speaker_label == label
                and seg.start_sec - last.end_sec <= merge_gap_sec
                and seg.end_sec - last.start_sec <= max_utterance_sec
            ):
                last.end_sec = seg.end_sec
                last.text = last.text + text
                continue
        utterances.append(
            Utterance(
                seq=len(utterances),
                speaker_label=label,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                text=text,
            )
        )
    return utterances
