"""定時実行（毎日 6:00 / 12:00 / 18:00）の本体。

1回の実行で次の順に処理する。
  1. inbox の未処理の録音を検出する（更新から intake.min_age_minutes 分経っていないものは次回に回す）
  2. 録音ごとに、子プロセスで文字起こしと話者分離を行い、transcripts/<ID>.json に保存する
  3. 音声を processed に移す
  4. 議事録が未作成の文字起こしについて、LLM で議事録を作り minutes/<ID>.md に保存する
  5. 保存期間を過ぎた音声を確認する（retention.auto_purge が true なら削除する）

各段階は独立している。たとえば Ollama が起動していなかった回は 1〜3 だけが進み、
議事録は次回の実行で作られる。処理済みかどうかは、ファイルの場所（inbox に残っているか）と
議事録ファイルの有無で判定するため、途中で止まっても次回の実行で続きから再開できる。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from ..config import Config
from ..ingest.filename import RecordingName, parse_recording_name
from ..retention.purge import find_purge_targets, purge
from ..transcribe.base import Utterance
from .generate import generate_minutes
from .llm import LLMUnavailable, StructuredLLM, make_llm
from .prompt import MeetingInfo
from .render import render_minutes
from .state import FailureLedger, run_lock
from .transcript import TranscriptRecord, atomic_write_text

log = logging.getLogger(__name__)

# (音声ファイル, 結果の JSON の出力先) -> 結果の dict
TranscribeFn = Callable[[Path, Path], dict]


class TranscriptionError(RuntimeError):
    pass


@dataclass
class RunSummary:
    transcribed: list[str] = field(default_factory=list)
    minutes_written: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    purge_candidates: int = 0
    purged: int = 0

    @property
    def ok(self) -> bool:
        return not self.failures


def subprocess_transcriber(cfg: Config) -> TranscribeFn:
    """文字起こしを子プロセスで実行する。子プロセスの終了で GPU メモリが解放される。"""

    def run(audio: Path, out: Path) -> dict:
        cmd = [sys.executable, "-m", "kijun.transcribe.worker", "--audio", str(audio), "--out", str(out)]
        if cfg.source_path:
            cmd += ["--config", str(cfg.source_path)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=cfg.intake.worker_timeout_minutes * 60,
            )
        except subprocess.TimeoutExpired as e:
            raise TranscriptionError(f"文字起こしが {cfg.intake.worker_timeout_minutes} 分で終わりませんでした") from e
        for line in proc.stderr.splitlines():
            if line.strip():
                log.info("  | %s", line)
        if proc.returncode != 0:
            raise TranscriptionError(
                f"文字起こしの子プロセスが終了コード {proc.returncode} で失敗しました: {_last_exception_line(proc.stderr)}"
                "（詳細は data/logs/minutes.log）"
            )
        return json.loads(out.read_text(encoding="utf-8"))

    return run


def _last_exception_line(stderr: str) -> str:
    """子プロセスのトレースバックから、最後の例外の行（例：「ValueError: ...」）を取り出す。"""
    lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        if not ln.startswith((" ", "\t", "Traceback", "The above exception", "During handling")):
            return ln.strip()[:500]
    return lines[-1].strip()[:500] if lines else "（エラー出力なし）"


def discover_pending(cfg: Config, now: datetime) -> list[Path]:
    inbox = cfg.paths.inbox
    if not inbox.is_dir():
        raise FileNotFoundError(
            f"inbox が見つかりません: {inbox}。config.toml の [paths].inbox と、iCloud for Windows の同期状態を確認してください。"
        )
    found: list[tuple[float, Path]] = []
    for p in inbox.iterdir():
        if not p.is_file() or p.name.startswith((".", "~$")) or p.suffix.lower() not in cfg.intake.extensions:
            continue
        st = p.stat()
        age_min = (now.timestamp() - st.st_mtime) / 60
        if st.st_size == 0 or age_min < cfg.intake.min_age_minutes:
            log.info("%s は更新から %.0f 分しか経っていない（または空の）ため、次回に回します", p.name, age_min)
            continue
        found.append((st.st_mtime, p))
    return [p for _, p in sorted(found)]


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 1000):
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
    raise RuntimeError(f"{path} の代わりのファイル名を作れませんでした")


def _choose_conversation_id(cfg: Config, name: RecordingName, size: int) -> tuple[str, TranscriptRecord | None]:
    """同じ ID の文字起こしが既にある場合、それが同じ録音（前回、移動の前に止まった）なら再利用する。
    別の録音なら ID に連番を付ける。"""
    base = name.conversation_id
    for i in range(1, 1000):
        cid = base if i == 1 else f"{base}_{i}"
        tpath = cfg.paths.transcripts / f"{cid}.json"
        if not tpath.exists():
            return cid, None
        rec = TranscriptRecord.load(tpath)
        if rec.source_file == name.path.name and rec.source_size == size:
            return cid, rec
    raise RuntimeError(f"{base} の代わりの ID を作れませんでした")


def process_audio(
    cfg: Config, path: Path, ledger: FailureLedger, transcribe_fn: TranscribeFn, now: Callable[[], datetime]
) -> TranscriptRecord | None:
    key = f"transcribe:{path.name}"
    if ledger.attempts(key) >= cfg.intake.max_attempts:
        log.warning("%s は文字起こしに %d 回失敗しているため飛ばします（`uv run kijun minutes reset-failures` で再開）", path.name, ledger.attempts(key))
        return None
    work_copy: Path | None = None
    raw_json: Path | None = None
    try:
        name = parse_recording_name(path, cfg.settings.formats, cfg.settings.kinds)
        for w in name.warnings:
            log.warning("%s: %s", path.name, w)
        size = path.stat().st_size
        cid, existing = _choose_conversation_id(cfg, name, size)
        if existing is not None:
            log.info("%s は文字起こし済み（%s）のため、音声の移動だけ行います", path.name, cid)
            _move_to_processed(path, cfg.paths.processed / Path(existing.processed_path).name)
            ledger.clear(key)
            return existing

        log.info("文字起こしを始めます: %s（ID %s、%.1f MB）", path.name, cid, size / 1e6)
        cfg.paths.work_dir.mkdir(parents=True, exist_ok=True)
        # iCloud Drive 上のファイルを直接読まず、ローカルにコピーしてから処理する。
        # コピーの時点で、PC 上に実体の無いファイルもダウンロードされる。
        work_copy = cfg.paths.work_dir / f"{cid}{path.suffix.lower()}"
        shutil.copy2(path, work_copy)
        raw_json = cfg.paths.work_dir / f"{cid}.raw.json"
        raw = transcribe_fn(work_copy, raw_json)

        dest = _unique_path(cfg.paths.processed / path.name)
        rec = TranscriptRecord(
            conversation_id=cid,
            source_file=path.name,
            source_size=size,
            processed_path=dest.name,
            recorded_at=name.recorded_at,
            recorded_at_source=name.recorded_at_source,
            setting_format=name.setting_format,
            setting_kind=name.setting_kind,
            duration_sec=float(raw["duration_sec"]),
            transcribed_at=now(),
            transcriber=raw.get("transcriber", {}),
            diarization=raw.get("diarization", {}),
            utterances=[Utterance.from_dict(u) for u in raw.get("utterances", [])],
            timing_sec=raw.get("timing_sec", {}),
            warnings=list(name.warnings),
        )
        # 文字起こしを先に保存してから音声を移す。移動の前に止まっても、次回は移動だけをやり直す。
        rec.save(cfg.paths.transcripts / f"{cid}.json")
        _move_to_processed(path, dest)
        ledger.clear(key)
        log.info("文字起こし完了: %s（発話 %d 件）", cid, len(rec.utterances))
        return rec
    except Exception as e:
        n = ledger.record_failure(key, f"{type(e).__name__}: {e}")
        log.error("%s の文字起こしに失敗しました（%d/%d 回目）: %s", path.name, n, cfg.intake.max_attempts, e)
        raise
    finally:
        for p in (work_copy, raw_json):
            if p is not None and p.exists():
                p.unlink()


def _move_to_processed(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest = _unique_path(dest)
    shutil.move(str(src), str(dest))


def pending_minutes(cfg: Config) -> list[Path]:
    if not cfg.paths.transcripts.is_dir():
        return []
    return [
        t
        for t in sorted(cfg.paths.transcripts.glob("*.json"))
        if not (cfg.paths.minutes / f"{t.stem}.md").exists()
    ]


def write_minutes_for(
    cfg: Config, transcript_path: Path, llm: StructuredLLM, now: Callable[[], datetime]
) -> Path:
    rec = TranscriptRecord.load(transcript_path)
    info = MeetingInfo(
        conversation_id=rec.conversation_id,
        recorded_at=rec.recorded_at,
        recorded_at_source=rec.recorded_at_source,
        setting_format=rec.setting_format,
        setting_kind=rec.setting_kind,
        duration_sec=rec.duration_sec,
    )
    result = generate_minutes(llm, info, rec.utterances, cfg.minutes.chunk_minutes, cfg.minutes.overlap_minutes)
    md = render_minutes(rec, result, llm.name, now(), include_transcript=cfg.minutes.include_transcript)
    out = cfg.paths.minutes / f"{rec.conversation_id}.md"
    atomic_write_text(out, md)
    return out


def run_once(
    cfg: Config,
    transcribe_fn: TranscribeFn | None = None,
    llm: StructuredLLM | None = None,
    now: Callable[[], datetime] = datetime.now,
) -> RunSummary:
    summary = RunSummary()
    lock = cfg.paths.state_file.with_name("minutes.lock")
    with run_lock(lock, cfg.intake.lock_stale_hours):
        ledger = FailureLedger(cfg.paths.state_file)
        transcribe_fn = transcribe_fn or subprocess_transcriber(cfg)

        # 段階1〜3：文字起こし
        for path in discover_pending(cfg, now()):
            try:
                rec = process_audio(cfg, path, ledger, transcribe_fn, now)
            except Exception:
                summary.failures.append(f"文字起こし: {path.name}")
                continue
            if rec is None:
                summary.skipped.append(path.name)
            else:
                summary.transcribed.append(rec.conversation_id)

        # 段階4：議事録
        todo = pending_minutes(cfg)
        if todo:
            llm = llm or make_llm(cfg)
            try:
                llm.check_available()
            except LLMUnavailable as e:
                log.error("議事録の作成を次回に回します: %s", e)
                summary.failures.append(f"議事録: LLM に接続できない（{len(todo)} 件が待機中）")
                todo = []
        for tpath in todo:
            cid = tpath.stem
            key = f"minutes:{cid}"
            if ledger.attempts(key) >= cfg.intake.max_attempts:
                log.warning("%s は議事録の作成に %d 回失敗しているため飛ばします", cid, ledger.attempts(key))
                summary.skipped.append(cid)
                continue
            try:
                log.info("議事録を作成します: %s（%s）", cid, llm.name)
                out = write_minutes_for(cfg, tpath, llm, now)
                ledger.clear(key)
                summary.minutes_written.append(cid)
                log.info("議事録を保存しました: %s", out)
            except LLMUnavailable as e:
                log.error("LLM に接続できなくなったため、残りの議事録は次回に回します: %s", e)
                summary.failures.append(f"議事録: {cid}（LLM に接続できない）")
                break
            except Exception as e:
                n = ledger.record_failure(key, f"{type(e).__name__}: {e}")
                log.exception("%s の議事録の作成に失敗しました（%d/%d 回目）", cid, n, cfg.intake.max_attempts)
                summary.failures.append(f"議事録: {cid}")

        # 段階5：音声の保存期間
        targets = find_purge_targets(cfg, now())
        summary.purge_candidates = len(targets)
        if targets and cfg.retention.auto_purge:
            summary.purged = len(purge(cfg, targets, now()))
        elif targets:
            log.warning(
                "保存期間（%d日）を過ぎた音声が %d 件あります。`uv run kijun purge-audio --execute` で削除してください。",
                cfg.retention.audio_days,
                len(targets),
            )
    log.info(
        "実行結果: 文字起こし %d 件、議事録 %d 件、失敗 %d 件、飛ばした %d 件",
        len(summary.transcribed),
        len(summary.minutes_written),
        len(summary.failures),
        len(summary.skipped),
    )
    return summary
