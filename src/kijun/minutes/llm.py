"""議事録作成に使う LLM の呼び出し。Ollama（ローカル、既定）と Claude API の2つを同じ形で扱う。"""

from __future__ import annotations

import logging
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..config import ClaudeConfig, Config, OllamaConfig
from .models import strict_json_schema

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """この会議の議事録作成を失敗として記録すべきエラー。"""


class LLMUnavailable(RuntimeError):
    """LLM 自体に接続できない（Ollama が起動していない等）。失敗回数に数えず、次回の実行で再試行する。"""


class StructuredLLM(Protocol):
    name: str

    def check_available(self) -> None:
        """使えない場合は LLMUnavailable を送出する。"""
        ...

    def generate(self, system: str, user: str, schema: type[T]) -> T: ...


class OllamaLLM:
    def __init__(self, cfg: OllamaConfig, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self.name = f"ollama/{cfg.model}"
        self.client = httpx.Client(
            base_url=cfg.base_url, timeout=cfg.timeout_sec, transport=transport
        )

    def check_available(self) -> None:
        try:
            r = self.client.get("/api/tags", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMUnavailable(
                f"Ollama（{self.cfg.base_url}）に接続できません。Ollama が起動しているか確認してください: {e}"
            ) from e
        names = {m.get("name") for m in r.json().get("models", [])} | {
            m.get("model") for m in r.json().get("models", [])
        }
        wanted = self.cfg.model if ":" in self.cfg.model else self.cfg.model + ":latest"
        if self.cfg.model not in names and wanted not in names:
            raise LLMUnavailable(
                f"Ollama にモデル {self.cfg.model} がありません。`ollama pull {self.cfg.model}` を実行するか、"
                f"config.toml の [minutes.ollama].model を `ollama list` に出るタグに合わせてください。"
            )

    def generate(self, system: str, user: str, schema: type[T]) -> T:
        payload: dict = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": strict_json_schema(schema),
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": self.cfg.temperature, "num_ctx": self.cfg.num_ctx},
        }
        if self.cfg.think != "auto":
            payload["think"] = self.cfg.think == "on"

        last_error: Exception | None = None
        # 構造化出力を指定しても JSON が壊れることがあるため、1回だけ投げ直す。
        for attempt in (1, 2):
            try:
                r = self.client.post("/api/chat", json=payload)
            except httpx.ConnectError as e:
                raise LLMUnavailable(f"Ollama に接続できません: {e}") from e
            except httpx.HTTPError as e:
                raise LLMError(f"Ollama への要求が失敗しました: {e}") from e
            if r.status_code >= 400:
                raise LLMError(f"Ollama がエラーを返しました（HTTP {r.status_code}）: {r.text[:500]}")
            body = r.json()
            content = body.get("message", {}).get("content", "")
            prompt_tokens = body.get("prompt_eval_count")
            if prompt_tokens and prompt_tokens >= self.cfg.num_ctx:
                log.warning(
                    "入力が num_ctx（%d）に達しています。文字起こしの一部が切り捨てられた可能性があります。"
                    "[minutes].chunk_minutes を短くするか num_ctx を増やしてください。",
                    self.cfg.num_ctx,
                )
            try:
                return schema.model_validate_json(content)
            except ValidationError as e:
                last_error = e
                log.warning("Ollama の出力がスキーマに合いませんでした（%d回目）: %s", attempt, str(e)[:300])
        raise LLMError(f"Ollama の出力を2回続けて解釈できませんでした: {last_error}")


class ClaudeLLM:
    """Claude API。文字起こしの文面が Anthropic に送信される点に注意（音声は送らない）。"""

    def __init__(self, cfg: ClaudeConfig, client=None):
        self.cfg = cfg
        self.name = f"claude/{cfg.model}"
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise LLMUnavailable(
                    "anthropic パッケージがありません。`uv sync --extra transcribe --extra claude` を実行してください。"
                ) from e
            self._client = anthropic.Anthropic(timeout=self.cfg.timeout_sec)
        return self._client

    def check_available(self) -> None:
        self.client  # パッケージの有無だけ確認する。認証は最初の要求で確認される。

    def generate(self, system: str, user: str, schema: type[T]) -> T:
        import anthropic

        try:
            response = self.client.beta.messages.create(
                model=self.cfg.model,
                max_tokens=self.cfg.max_tokens,
                # 同じ system を全区間で使うので、キャッシュの対象にする。
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": self.cfg.effort,
                    "format": {"type": "json_schema", "schema": strict_json_schema(schema)},
                },
                # 安全性の分類器による拒否が起きた場合に、サーバー側で既定の代替モデルに切り替える。
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise LLMUnavailable(f"Claude API の認証に失敗しました。ANTHROPIC_API_KEY を確認してください: {e}") from e
        except (anthropic.RateLimitError, anthropic.APIConnectionError) as e:
            raise LLMUnavailable(f"Claude API に一時的に接続できません: {e}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API がエラーを返しました（HTTP {e.status_code}）: {e}") from e

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            raise LLMError(f"Claude が応答を拒否しました（分類: {category}）")
        if response.stop_reason == "max_tokens":
            raise LLMError("出力が max_tokens に達して途中で切れました。[minutes.claude].max_tokens を増やしてください。")
        usage = response.usage
        log.info(
            "Claude: 入力 %s / キャッシュ読み込み %s / 出力 %s トークン",
            usage.input_tokens,
            getattr(usage, "cache_read_input_tokens", None),
            usage.output_tokens,
        )
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            return schema.model_validate_json(text)
        except ValidationError as e:
            raise LLMError(f"Claude の出力を解釈できませんでした: {e}") from e


def make_llm(cfg: Config) -> StructuredLLM:
    if cfg.minutes.provider == "claude":
        return ClaudeLLM(cfg.minutes.claude)
    return OllamaLLM(cfg.minutes.ollama)


__all__ = ["ClaudeLLM", "LLMError", "LLMUnavailable", "OllamaLLM", "StructuredLLM", "make_llm"]
