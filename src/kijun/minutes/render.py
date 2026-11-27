"""議事録の下書きと文字起こしから、Markdown の議事録を作る。"""

from __future__ import annotations

from datetime import datetime

from ..transcribe.base import Utterance, format_timestamp
from .generate import GenerationResult
from .prompt import FORMAT_LABELS, KIND_LABELS
from .transcript import TranscriptRecord

MAX_REFS = 3


def _refs(seq: list[int], by_seq: dict[int, Utterance]) -> str:
    """根拠の発話番号を「[00:12:34 SPEAKER_01]」の形で表示する。"""
    if not seq:
        return "（根拠の発言を特定できず。文字起こしで確認してください）"
    shown = []
    for s in seq[:MAX_REFS]:
        u = by_seq.get(s)
        if u is None:
            continue
        shown.append(f"{format_timestamp(u.start_sec)} {u.speaker_label or '話者不明'}")
    text = "［" + "、".join(shown) + "］"
    if len(seq) > MAX_REFS:
        text += f"ほか{len(seq) - MAX_REFS}か所"
    return text


def _cell(text: str | None) -> str:
    return (text or "記録なし").replace("|", "／").replace("\n", " ")


def speaker_stats(utterances: list[Utterance]) -> list[tuple[str, int, float]]:
    stats: dict[str, list[float]] = {}
    for u in utterances:
        key = u.speaker_label or "話者不明"
        s = stats.setdefault(key, [0, 0.0])
        s[0] += 1
        s[1] += u.end_sec - u.start_sec
    return sorted(((k, int(v[0]), v[1]) for k, v in stats.items()), key=lambda x: -x[2])


def render_minutes(
    rec: TranscriptRecord,
    result: GenerationResult,
    llm_name: str,
    created_at: datetime,
    include_transcript: bool = True,
) -> str:
    d = result.draft
    by_seq = {u.seq: u for u in rec.utterances}
    when = rec.recorded_at.strftime("%Y-%m-%d %H:%M")
    setting = " ".join(
        x for x in [FORMAT_LABELS.get(rec.setting_format or "", rec.setting_format or ""), KIND_LABELS.get(rec.setting_kind or "", rec.setting_kind or "")] if x
    )
    heading = f"# 議事録 {when}"
    if setting:
        heading += f" {setting}"
    if d.title:
        heading += f"：{d.title}"

    out: list[str] = [heading, ""]
    out.append("> この議事録は録音から自動で作成したものである。決定事項と ToDo は、［ ］内の時刻の発言を文字起こし全文で確認すること。")
    out.append("")
    out.append("## 会議の情報")
    out.append("")
    source = "ファイル名から取得" if rec.recorded_at_source == "filename" else "ファイルの更新日時から推定"
    out.append(f"- 録音日時：{when}（{source}）")
    out.append(f"- 録音の長さ：{format_timestamp(rec.duration_sec)}")
    out.append(f"- 録音ファイル：{rec.source_file}")
    diar = rec.diarization or {}
    if diar.get("status") == "ok":
        out.append("- 話者（ラベルと人物の対応は未確定）：")
        for label, n, sec in speaker_stats(rec.utterances):
            out.append(f"  - {label}：発言 {n} 回、合計 {format_timestamp(sec)}")
    elif diar.get("status") == "failed":
        out.append(f"- 話者分離：失敗したため話者ラベルなし（{diar.get('error')}）")
    else:
        out.append("- 話者分離：実行していない")
    out.append(
        f"- 作成：{created_at.strftime('%Y-%m-%d %H:%M')}／文字起こし {rec.transcriber.get('model', '?')}"
        f"／話者分離 {diar.get('model') or 'なし'}／要約 {llm_name}"
    )
    notes = list(rec.warnings)
    if result.failed_chunks:
        notes.append(f"区間 {', '.join(map(str, result.failed_chunks))} の要約に失敗したため、その時間帯の内容は下の要約に含まれていない。")
    if result.reduce_status == "failed_concatenated":
        notes.append("区間ごとの要約を1つにまとめる処理に失敗したため、区間ごとの要約をそのまま並べている。重複する項目がある。")
    if result.removed_seq:
        notes.append(f"LLM が文字起こしに存在しない発話番号を {result.removed_seq} 件出力したため取り除いた。該当する項目の内容は特に注意して確認すること。")
    if notes:
        out.append("- 注意：")
        out += [f"  - {n}" for n in notes]
    out.append("")

    out.append("## 要旨")
    out.append("")
    out += [f"- {s}" for s in d.summary] or ["- 記録なし"]
    out.append("")

    out.append("## 決定事項")
    out.append("")
    if d.decisions:
        out += [f"- {x.text} {_refs(x.seq, by_seq)}" for x in d.decisions]
    else:
        out.append("- 明確に決定された事項は記録されていない")
    out.append("")

    out.append("## ToDo")
    out.append("")
    if d.action_items:
        out.append("| 作業 | 担当（発言中で明示された場合のみ） | 期限（発言中で明示された場合のみ） | 根拠の発言 |")
        out.append("|---|---|---|---|")
        for a in d.action_items:
            out.append(f"| {_cell(a.task)} | {_cell(a.owner)} | {_cell(a.due)} | {_cell(_refs(a.seq, by_seq))} |")
    else:
        out.append("- 記録されていない")
    out.append("")

    out.append("## 議題ごとの議論")
    out.append("")
    if d.topics:
        for i, t in enumerate(d.topics, 1):
            out.append(f"### {i}. {t.title}")
            out.append("")
            out += [f"- {p.text} {_refs(p.seq, by_seq)}" for p in t.points] or ["- 記録なし"]
            out.append("")
    else:
        out.append("- 記録なし")
        out.append("")

    out.append("## 未決事項・持ち越し")
    out.append("")
    out += [f"- {x.text} {_refs(x.seq, by_seq)}" for x in d.open_issues] or ["- 記録されていない"]
    out.append("")

    if include_transcript:
        out.append("## 文字起こし全文")
        out.append("")
        for u in rec.utterances:
            out.append(f"**{format_timestamp(u.start_sec)} {u.speaker_label or '話者不明'}**　{u.text}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"
