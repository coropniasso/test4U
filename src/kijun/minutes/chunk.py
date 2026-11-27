"""文字起こしを、LLM に1回で渡せる長さの区間（チャンク）に分ける。

CLAUDE.md 4-4「20〜30分ごとに区切り、前後を2分程度重ねて分割処理する」と同じ方針。
発話の途中では切らない。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..transcribe.base import Utterance


@dataclass
class Chunk:
    index: int
    utterances: list[Utterance]

    @property
    def seq_from(self) -> int:
        return self.utterances[0].seq

    @property
    def seq_to(self) -> int:
        return self.utterances[-1].seq


def split_into_chunks(
    utterances: list[Utterance], chunk_minutes: float, overlap_minutes: float
) -> list[Chunk]:
    if not utterances:
        return []
    chunk_sec = chunk_minutes * 60
    overlap_sec = overlap_minutes * 60
    chunks: list[Chunk] = []
    start_idx = 0
    n = len(utterances)
    while start_idx < n:
        window_start = utterances[start_idx].start_sec
        end_idx = start_idx
        # 少なくとも1発話は入れる。長い独話が chunk_minutes を超えても分割しない。
        while end_idx + 1 < n and utterances[end_idx + 1].end_sec - window_start <= chunk_sec:
            end_idx += 1
        chunks.append(Chunk(index=len(chunks), utterances=utterances[start_idx : end_idx + 1]))
        if end_idx + 1 >= n:
            break
        # 次のチャンクは、このチャンクの終わりから overlap_sec 戻った位置の発話から始める。
        boundary = utterances[end_idx].end_sec - overlap_sec
        next_idx = end_idx + 1
        while next_idx - 1 > start_idx and utterances[next_idx - 1].start_sec >= boundary:
            next_idx -= 1
        start_idx = next_idx
    return chunks
