"""LLM に出力させる議事録の下書きの型と、LLM に渡す JSON スキーマ。

seq は文字起こしの発話番号。決定事項・ToDo などの各項目に根拠の発話番号を必ず付けさせ、
議事録上でその発言の時刻を表示する。読み手が文字起こし全文で裏付けを確認できるようにするため。
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, Field


class Point(BaseModel):
    text: str = Field(description="議論の要点。発言内容に基づく1文")
    seq: list[int] = Field(description="根拠となる発話番号")


class Topic(BaseModel):
    title: str = Field(description="議題の名前")
    points: list[Point]


class Decision(BaseModel):
    text: str = Field(description="会議中に合意・決定された内容")
    seq: list[int] = Field(description="決定が述べられた発話番号")


class ActionItem(BaseModel):
    task: str = Field(description="誰かが行うと述べられた作業")
    owner: str | None = Field(description="担当者。発言中で明示された場合のみ。話者ラベルか発言中の呼び名。明示が無ければ null")
    due: str | None = Field(description="期限。発言中で明示された表現のまま（例：来週の金曜）。明示が無ければ null")
    seq: list[int] = Field(description="根拠となる発話番号")


class OpenIssue(BaseModel):
    text: str = Field(description="結論が出ずに持ち越された論点、または次回までに確認すると述べられた事項")
    seq: list[int] = Field(description="根拠となる発話番号")


class MinutesDraft(BaseModel):
    title: str = Field(description="会議の内容を表す短い題名（20字以内）")
    summary: list[str] = Field(description="会議全体の要旨。3〜6文")
    topics: list[Topic]
    decisions: list[Decision]
    action_items: list[ActionItem]
    open_issues: list[OpenIssue]


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """pydantic のスキーマを、Ollama と Claude の構造化出力の両方が受け付ける形にする。

    - $ref / $defs を展開して入れ子のまま書く（参照を解決しない実装があるため）
    - すべてのオブジェクトに additionalProperties: false を付け、全プロパティを required にする
    - title を削除する（スキーマの意味に影響せず、トークンを減らすため）
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(copy.deepcopy(defs[name]))
            out = {k: resolve(v) for k, v in node.items() if k != "title"}
            if out.get("type") == "object" and "properties" in out:
                out["additionalProperties"] = False
                out["required"] = list(out["properties"].keys())
            return out
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)
