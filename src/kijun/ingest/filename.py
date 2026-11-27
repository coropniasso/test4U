"""録音ファイル名の解析（CLAUDE.md 4-2）。

書式 yyyyMMdd_HHmm_<形式>_<種類>.m4a に従うファイルは、ファイル名から録音日時・形式・種類を読む。
従わないファイル（ボイスメモの既定名「新規録音 3.m4a」など）も処理対象にし、
録音日時はファイルの更新日時から推定する。推定であることは議事録に明記する。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_PATTERN = re.compile(
    r"^(?P<date>\d{8})_(?P<time>\d{4})_(?P<fmt>[a-z0-9]+)_(?P<kind>[a-z0-9]+)(?:_(?P<part>\d+))?$"
)


@dataclass(frozen=True)
class RecordingName:
    path: Path
    conversation_id: str
    recorded_at: datetime
    # "filename"（ファイル名から取得）または "mtime"（ファイルの更新日時から推定）
    recorded_at_source: str
    setting_format: str | None
    setting_kind: str | None
    warnings: tuple[str, ...] = ()


def _slug(stem: str) -> str:
    """Windows のファイル名に使えない文字と空白を _ に置き換える。日本語はそのまま残す。"""
    s = unicodedata.normalize("NFC", stem)
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", s)
    return s.strip("._") or "recording"


def parse_recording_name(
    path: Path,
    formats: list[str],
    kinds: list[str],
    mtime: datetime | None = None,
) -> RecordingName:
    stem = path.stem
    m = _PATTERN.match(stem.lower())
    if m:
        try:
            recorded_at = datetime.strptime(m["date"] + m["time"], "%Y%m%d%H%M")
        except ValueError:
            recorded_at = None
        if recorded_at is not None and m["fmt"] in formats:
            warnings: list[str] = []
            if m["kind"] not in kinds:
                warnings.append(
                    f"種類 '{m['kind']}' は設定の [settings].kinds にありません。そのまま記録します。"
                )
            return RecordingName(
                path=path,
                conversation_id=stem.lower(),
                recorded_at=recorded_at,
                recorded_at_source="filename",
                setting_format=m["fmt"],
                setting_kind=m["kind"],
                warnings=tuple(warnings),
            )

    if mtime is None:
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
    slug = _slug(stem)
    prefix = mtime.strftime("%Y%m%d_%H%M")
    conversation_id = slug if re.match(r"^\d{8}", slug) else f"{prefix}_{slug}"
    return RecordingName(
        path=path,
        conversation_id=conversation_id,
        recorded_at=mtime.replace(second=0, microsecond=0),
        recorded_at_source="mtime",
        setting_format=None,
        setting_kind=None,
        warnings=("ファイル名が yyyyMMdd_HHmm_<形式>_<種類> の書式ではないため、録音日時はファイルの更新日時から推定しました。",),
    )
