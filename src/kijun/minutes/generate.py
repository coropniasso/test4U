"""文字起こしから議事録の下書き（MinutesDraft）を作る。

長い会議は区間ごとに下書きを作り（map）、最後に1つにまとめる（reduce）。
区間が1つだけなら reduce は行わない。reduce に失敗した場合は、区間ごとの下書きを機械的につなげる。
"""

from __future__ import annotations

import logging

from ..transcribe.base import Utterance
from .chunk import split_into_chunks
from .llm import LLMError, StructuredLLM
from .models import MinutesDraft
from .prompt import MeetingInfo, build_map_messages, build_reduce_messages

log = logging.getLogger(__name__)


def _clean_seq(seq: list[int], valid: set[int]) -> list[int]:
    return sorted({s for s in seq if s in valid})


def sanitize_draft(draft: MinutesDraft, valid_seq: set[int]) -> tuple[MinutesDraft, int]:
    """入力に存在しない発話番号を取り除く。取り除いた数を返す（LLM が番号を作った疑いの指標）。"""
    removed = 0

    def clean(seq: list[int]) -> list[int]:
        nonlocal removed
        kept = _clean_seq(seq, valid_seq)
        removed += len(set(seq)) - len(kept)
        return kept

    d = draft.model_copy(deep=True)
    for t in d.topics:
        for p in t.points:
            p.seq = clean(p.seq)
    for x in d.decisions:
        x.seq = clean(x.seq)
    for x in d.action_items:
        x.seq = clean(x.seq)
    for x in d.open_issues:
        x.seq = clean(x.seq)
    return d, removed


def concat_drafts(drafts: list[MinutesDraft]) -> MinutesDraft:
    """reduce が使えないときの代替。区間ごとの下書きをそのままつなげる。"""
    return MinutesDraft(
        title=drafts[0].title if drafts else "",
        summary=[s for d in drafts for s in d.summary],
        topics=[t for d in drafts for t in d.topics],
        decisions=[x for d in drafts for x in d.decisions],
        action_items=[x for d in drafts for x in d.action_items],
        open_issues=[x for d in drafts for x in d.open_issues],
    )


class GenerationResult:
    def __init__(self, draft: MinutesDraft, chunks: int, reduce_status: str, removed_seq: int, failed_chunks: list[int]):
        self.draft = draft
        self.chunks = chunks
        # "not_needed" / "ok" / "failed_concatenated"
        self.reduce_status = reduce_status
        self.removed_seq = removed_seq
        self.failed_chunks = failed_chunks


def generate_minutes(
    llm: StructuredLLM,
    info: MeetingInfo,
    utterances: list[Utterance],
    chunk_minutes: float,
    overlap_minutes: float,
) -> GenerationResult:
    if not utterances:
        empty = MinutesDraft(title="", summary=[], topics=[], decisions=[], action_items=[], open_issues=[])
        return GenerationResult(empty, 0, "not_needed", 0, [])

    valid = {u.seq for u in utterances}
    chunks = split_into_chunks(utterances, chunk_minutes, overlap_minutes)
    drafts: list[MinutesDraft] = []
    failed: list[int] = []
    removed_total = 0
    for chunk in chunks:
        system, user = build_map_messages(info, chunk, len(chunks))
        log.info("区間 %d/%d（発話 %d〜%d）を要約しています", chunk.index + 1, len(chunks), chunk.seq_from, chunk.seq_to)
        try:
            draft = llm.generate(system, user, MinutesDraft)
        except LLMError as e:
            log.error("区間 %d の要約に失敗しました: %s", chunk.index + 1, e)
            failed.append(chunk.index + 1)
            continue
        draft, removed = sanitize_draft(draft, {u.seq for u in chunk.utterances})
        removed_total += removed
        drafts.append(draft)

    if not drafts:
        raise LLMError("すべての区間で要約に失敗しました")
    if len(drafts) == 1 and not failed:
        return GenerationResult(drafts[0], len(chunks), "not_needed", removed_total, failed)

    system, user = build_reduce_messages(info, drafts)
    log.info("%d 区間の下書きを1つにまとめています", len(drafts))
    try:
        merged = llm.generate(system, user, MinutesDraft)
        merged, removed = sanitize_draft(merged, valid)
        removed_total += removed
        status = "ok"
    except LLMError as e:
        log.error("下書きのまとめに失敗したため、区間ごとの下書きをつなげます: %s", e)
        merged = concat_drafts(drafts)
        status = "failed_concatenated"
    return GenerationResult(merged, len(chunks), status, removed_total, failed)
