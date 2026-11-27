"""議事録作成のプロンプト。Ollama と Claude で同じ文面を使う。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from ..transcribe.base import Utterance, format_timestamp
from .chunk import Chunk
from .models import MinutesDraft

FORMAT_LABELS = {"f2f": "対面", "call": "通話"}
# 設定に無い種類は、ファイル名の英数字のまま表示する
KIND_LABELS = {"teirei": "定例", "sagyou": "作業", "zatsudan": "雑談"}

_COMMON_RULES = """\
守ること：
1. 文字起こしに書かれている内容だけを書く。発言されていない理由・背景・結論を推測で補わない。
2. 文字起こしには音声認識の誤りが含まれる。意味が取れない箇所は、無理に解釈せず議事録に含めない。
3. 話者ラベル（SPEAKER_00 など）を人名に置き換えない。ラベルと人物の対応を推測しない。発言の中で呼ばれた名前は、その発言の内容としてのみ使ってよい。
4. decisions には、会議中に明確に合意・決定された事項だけを入れる。提案・意見・検討中の事項は topics の要点に入れる。
5. action_items の owner と due は、発言中で明示された場合だけ書く。明示されていなければ null にする。
6. seq には、入力に書かれた発話番号だけを入れる。各項目に、根拠となる発話番号を1つ以上付ける。
7. 該当する内容が無い項目は空の配列にする。項目を埋めるために内容を作らない。
8. 文体は「である」調で、1項目を1文にする。
9. 出力は指定された JSON スキーマに従う JSON オブジェクトだけにし、前置きの文章を付けない。"""

MAP_SYSTEM = f"""\
あなたは会議の録音の文字起こしから議事録の下書きを作る担当者である。
入力は、非営利プロジェクトの会議の文字起こしの一部である。各行は「[発話番号] 時刻 話者ラベル: 発言」の形式である。

{_COMMON_RULES}

title と summary は、入力された部分の内容だけについて書く。"""

REDUCE_SYSTEM = f"""\
あなたは会議の議事録をまとめる担当者である。
入力は、1つの会議の文字起こしを時間順に区切り、区間ごとに作った議事録の下書き（JSON）の配列である。
隣り合う区間は前後が数分重なっているため、同じ発言に基づく項目が2つの下書きに重複して現れることがある。

作業：
- 下書きをまとめ、会議全体で1つの議事録にする。
- 重複している項目（同じ内容で、seq が重なるか近いもの）は1つにまとめ、seq は両方の和集合にする。
- topics は、同じ議題を1つにまとめ、会議の中で話された順に並べる。
- summary は会議全体の要旨として書き直す。
- 下書きに無い内容を追加しない。seq は下書きに書かれた番号だけを使う。

{_COMMON_RULES}"""


@dataclass
class MeetingInfo:
    conversation_id: str
    recorded_at: datetime
    recorded_at_source: str
    setting_format: str | None
    setting_kind: str | None
    duration_sec: float

    def describe(self) -> str:
        when = self.recorded_at.strftime("%Y-%m-%d %H:%M")
        when += "（ファイル名から取得）" if self.recorded_at_source == "filename" else "（ファイルの更新日時から推定）"
        parts = [f"録音日時 {when}", f"録音の長さ {format_timestamp(self.duration_sec)}"]
        if self.setting_format:
            parts.append(f"形式 {FORMAT_LABELS.get(self.setting_format, self.setting_format)}")
        if self.setting_kind:
            parts.append(f"種類 {KIND_LABELS.get(self.setting_kind, self.setting_kind)}")
        return "、".join(parts)


def format_utterance(u: Utterance) -> str:
    speaker = u.speaker_label or "話者不明"
    return f"[{u.seq}] {format_timestamp(u.start_sec)} {speaker}: {u.text}"


def build_map_messages(info: MeetingInfo, chunk: Chunk, total_chunks: int) -> tuple[str, str]:
    first, last = chunk.utterances[0], chunk.utterances[-1]
    lines = [
        f"会議情報：{info.describe()}",
        (
            f"この部分：全{total_chunks}区間中の{chunk.index + 1}番目"
            f"（{format_timestamp(first.start_sec)}〜{format_timestamp(last.end_sec)}、"
            f"発話番号 {chunk.seq_from}〜{chunk.seq_to}）"
        ),
        "",
        "--- 文字起こし ---",
    ]
    lines += [format_utterance(u) for u in chunk.utterances]
    return MAP_SYSTEM, "\n".join(lines)


def build_reduce_messages(info: MeetingInfo, drafts: list[MinutesDraft]) -> tuple[str, str]:
    payload = [{"part": i + 1, **d.model_dump()} for i, d in enumerate(drafts)]
    user = (
        f"会議情報：{info.describe()}\n\n"
        f"区間ごとの下書き（全{len(drafts)}区間）：\n"
        + json.dumps(payload, ensure_ascii=False, indent=1)
    )
    return REDUCE_SYSTEM, user
