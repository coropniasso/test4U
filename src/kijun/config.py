"""config.toml の読み込みと既定値。

秘密情報（HF_TOKEN、ANTHROPIC_API_KEY）は設定ファイルに書かず、環境変数で渡す。
設定ファイルをうっかりコミットしたときに秘密情報が漏れないようにするため。
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, get_type_hints

DEFAULT_CONFIG_PATH = Path("config.toml")


@dataclass
class PathsConfig:
    # iPhone から届く録音の置き場所。Windows の実機では iCloud Drive 配下を指定する。
    inbox: Path = Path("./data/inbox")
    # 文字起こしが終わった音声の移動先。retention.audio_days 日後に purge-audio で削除する。
    processed: Path = Path("./data/processed")
    # 文字起こし結果（JSON）。DuckDB を作り直すときの元データにもなる。
    transcripts: Path = Path("./data/transcripts")
    # 議事録（Markdown）の出力先。
    minutes: Path = Path("./data/minutes")
    # iCloud Drive から音声を一時的にコピーして処理する作業場所。PC のローカルディスクにする。
    work_dir: Path = Path("./data/work")
    # 失敗回数などを記録する状態ファイル。
    state_file: Path = Path("./data/minutes_state.json")
    log_dir: Path = Path("./data/logs")


@dataclass
class SettingsConfig:
    # ファイル名 yyyyMMdd_HHmm_<形式>_<種類>.m4a の <形式> と <種類>（CLAUDE.md 4-2）。
    formats: list[str] = field(default_factory=lambda: ["f2f", "call"])
    kinds: list[str] = field(default_factory=lambda: ["teirei", "sagyou", "zatsudan"])


@dataclass
class IntakeConfig:
    extensions: list[str] = field(default_factory=lambda: [".m4a", ".wav", ".mp3", ".aac", ".mp4"])
    # 更新からこの分数が経っていないファイルは、iCloud の同期中または書き込み中とみなして次回に回す。
    min_age_minutes: int = 10
    # 文字起こし・議事録作成がこの回数失敗したファイルは、自動では再試行しない。
    max_attempts: int = 3
    # 文字起こし用の子プロセスの上限時間（分）。
    worker_timeout_minutes: int = 180
    # 実行中の印（ロックファイル）がこの時間より古ければ、前回の実行が異常終了したものとみなす。
    lock_stale_hours: int = 6


@dataclass
class TranscribeConfig:
    model: str = "large-v3"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "ja"
    vad_filter: bool = True
    beam_size: int = 5
    # true にすると、長い録音で同じ文が繰り返し出力される現象が起きやすい。
    condition_on_previous_text: bool = False
    # 固有名詞（プロジェクト名など）を正しく書かせるための文字列。空なら使わない。
    initial_prompt: str = ""
    # CUDA での読み込みに失敗したとき、CPU（int8）でやり直す。2時間の録音で数十分かかる。
    cpu_fallback: bool = True
    # 同じ話者の連続する区間を1つの発話にまとめる条件。
    merge_gap_sec: float = 1.0
    max_utterance_sec: float = 60.0


@dataclass
class DiarizeConfig:
    enabled: bool = True
    model: str = "pyannote/speaker-diarization-3.1"
    device: str = "cuda"
    # 話者数が分かっている場合に指定する。0 なら pyannote が推定する。
    num_speakers: int = 0


@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:14b"
    # 1回の要求が終わったらモデルを VRAM からアンロードさせる。
    keep_alive: int = 0
    timeout_sec: int = 900
    # コンテキスト長（トークン）。Ollama の既定値は短く、文字起こしが途中で切り捨てられるため明示する。
    num_ctx: int = 16384
    temperature: float = 0.2
    # Qwen3 の思考モード。"off" で無効、"on" で有効、"auto" で Ollama に送らない。
    think: str = "off"


@dataclass
class ClaudeConfig:
    model: str = "claude-sonnet-5-5"
    max_tokens: int = 16000
    effort: str = "low"
    timeout_sec: int = 600


@dataclass
class MinutesConfig:
    # "ollama"（ローカル、既定）または "claude"（Claude API。文字起こしの文面が Anthropic に送られる）
    provider: str = "ollama"
    # 1回の LLM 呼び出しに渡す録音の長さ（分）と、前後の重なり（分）。
    chunk_minutes: int = 20
    overlap_minutes: int = 2
    # 議事録の末尾に文字起こし全文を付ける。
    include_transcript: bool = True
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    claude: ClaudeConfig = field(default_factory=ClaudeConfig)


@dataclass
class RetentionConfig:
    # 文字起こし完了からこの日数が経った音声を削除する（CLAUDE.md 2章の参加者への説明）。
    audio_days: int = 30
    # true にすると、定時実行のたびに削除まで行う。false なら削除対象をログに出すだけ。
    auto_purge: bool = False


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    settings: SettingsConfig = field(default_factory=SettingsConfig)
    intake: IntakeConfig = field(default_factory=IntakeConfig)
    transcribe: TranscribeConfig = field(default_factory=TranscribeConfig)
    diarize: DiarizeConfig = field(default_factory=DiarizeConfig)
    minutes: MinutesConfig = field(default_factory=MinutesConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    # 設定ファイルの場所。相対パスはこのファイルのあるディレクトリを基準に解決する。
    source_path: Path | None = None


class ConfigError(ValueError):
    pass


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"[{where}] に不明な設定項目があります: {', '.join(sorted(unknown))}")
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        hint = hints[f.name]
        if dataclasses.is_dataclass(hint):
            if not isinstance(value, dict):
                raise ConfigError(f"[{where}.{f.name}] はテーブルで書いてください")
            kwargs[f.name] = _build(hint, value, f"{where}.{f.name}")
        elif hint is Path:
            kwargs[f.name] = Path(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: Path | None = None) -> Config:
    """設定ファイルを読む。path が None で config.toml も無ければ、既定値だけで動かす。"""
    explicit = path is not None
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        if explicit:
            raise ConfigError(f"設定ファイルが見つかりません: {path}")
        return Config()
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    data.pop("source_path", None)
    cfg: Config = _build(Config, data, "root")
    cfg.source_path = path.resolve()
    _resolve_relative_paths(cfg, path.resolve().parent)
    _validate(cfg)
    return cfg


def _resolve_relative_paths(cfg: Config, base: Path) -> None:
    for f in dataclasses.fields(cfg.paths):
        p: Path = getattr(cfg.paths, f.name)
        # Linux 上のテストでも C:/... を絶対パスとして扱う
        if not p.is_absolute() and not PureWindowsPath(str(p)).is_absolute():
            setattr(cfg.paths, f.name, (base / p))


def _validate(cfg: Config) -> None:
    if cfg.minutes.provider not in ("ollama", "claude"):
        raise ConfigError('[minutes].provider は "ollama" か "claude" にしてください')
    if cfg.minutes.ollama.think not in ("on", "off", "auto"):
        raise ConfigError('[minutes.ollama].think は "on" / "off" / "auto" のいずれかにしてください')
    if cfg.minutes.overlap_minutes >= cfg.minutes.chunk_minutes:
        raise ConfigError("[minutes].overlap_minutes は chunk_minutes より小さくしてください")
    cfg.intake.extensions = [e.lower() if e.startswith(".") else "." + e.lower() for e in cfg.intake.extensions]
