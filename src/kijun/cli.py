"""コマンドラインの入口。`uv run kijun --help` で一覧を表示する。"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .config import Config, ConfigError, load_config

log = logging.getLogger("kijun")


def _setup_logging(cfg: Config, to_file: bool) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # Windows のコンソール（cp932）対策
        except Exception:
            pass
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    root.addHandler(console)
    if to_file:
        cfg.paths.log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.TimedRotatingFileHandler(
            cfg.paths.log_dir / "minutes.log", when="midnight", backupCount=60, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_minutes_run(cfg: Config, args: argparse.Namespace) -> int:
    from .minutes.pipeline import run_once
    from .minutes.state import AlreadyRunning

    log.info("===== 議事録の定時処理を開始（設定 %s）=====", cfg.source_path or "既定値")
    try:
        summary = run_once(cfg)
    except AlreadyRunning as e:
        log.warning("%s", e)
        return 0
    except FileNotFoundError as e:
        log.error("%s", e)
        return 2
    for f in summary.failures:
        log.error("失敗: %s", f)
    return 0 if summary.ok else 1


def cmd_minutes_status(cfg: Config, args: argparse.Namespace) -> int:
    from .minutes.pipeline import pending_minutes
    from .minutes.state import FailureLedger

    print(f"設定ファイル: {cfg.source_path or '（なし。既定値で動作）'}")
    print(f"inbox: {cfg.paths.inbox}")
    if cfg.paths.inbox.is_dir():
        files = [p for p in sorted(cfg.paths.inbox.iterdir()) if p.suffix.lower() in cfg.intake.extensions]
        print(f"  未処理の録音: {len(files)} 件")
        for p in files:
            print(f"    - {p.name}（{datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M} 更新）")
    else:
        print("  （フォルダが見つかりません）")
    todo = pending_minutes(cfg)
    print(f"議事録が未作成の文字起こし: {len(todo)} 件")
    for t in todo:
        print(f"    - {t.stem}")
    ledger = FailureLedger(cfg.paths.state_file)
    if ledger.data:
        print("失敗の記録:")
        for k, v in ledger.data.items():
            stop = "（自動再試行を停止中）" if v.get("attempts", 0) >= cfg.intake.max_attempts else ""
            print(f"    - {k}: {v.get('attempts')} 回{stop}、最後 {v.get('last_attempt_at')}: {str(v.get('last_error'))[:200]}")
    return 0


def cmd_minutes_reset(cfg: Config, args: argparse.Namespace) -> int:
    from .minutes.state import FailureLedger

    n = FailureLedger(cfg.paths.state_file).reset_all()
    print(f"失敗の記録を {n} 件消しました。次回の実行で再試行します。")
    return 0


def cmd_minutes_regenerate(cfg: Config, args: argparse.Namespace) -> int:
    from .minutes.llm import make_llm
    from .minutes.pipeline import write_minutes_for

    if args.provider:
        cfg.minutes.provider = args.provider
    tpath = cfg.paths.transcripts / f"{args.conversation}.json"
    if not tpath.exists():
        print(f"文字起こしが見つかりません: {tpath}", file=sys.stderr)
        return 2
    llm = make_llm(cfg)
    llm.check_available()
    out = write_minutes_for(cfg, tpath, llm, datetime.now)
    if args.provider:
        # 比較用に、プロバイダ名を付けた別ファイルとしても残す
        alt = out.with_name(f"{out.stem}.{args.provider}.md")
        alt.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"比較用の写し: {alt}")
    print(f"議事録を保存しました: {out}")
    return 0


def cmd_transcribe(cfg: Config, args: argparse.Namespace) -> int:
    """作業表 #4：音声1本で文字起こしと話者分離を試す。inbox や processed には触れない。"""
    from .minutes.pipeline import subprocess_transcriber
    from .transcribe.base import Utterance, format_timestamp

    audio: Path = args.audio
    out = args.out or Path("data/trial") / f"{audio.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = subprocess_transcriber(cfg)(audio.resolve(), out.resolve())
    for u in map(Utterance.from_dict, raw["utterances"]):
        print(f"{format_timestamp(u.start_sec)} {u.speaker_label or '話者不明'}: {u.text}")
    print(
        f"\n音声 {raw['duration_sec'] / 60:.1f} 分／文字起こし {raw['timing_sec']['transcribe']} 秒"
        f"／話者分離 {raw['timing_sec']['diarize']} 秒（{raw['diarization']['status']}）／結果 {out}",
        file=sys.stderr,
    )
    return 0


def cmd_check(cfg: Config, args: argparse.Namespace) -> int:
    """実機の準備ができているかを1項目ずつ確認する。"""
    ok = True

    def report(name: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"[{'OK' if good else 'NG'}] {name}{'：' + detail if detail else ''}")

    report("設定ファイル", cfg.source_path is not None, str(cfg.source_path or "config.toml がありません（config.example.toml を複製してください）"))
    report("inbox", cfg.paths.inbox.is_dir(), str(cfg.paths.inbox))
    report("HF_TOKEN（話者分離に必要）", bool(os.environ.get("HF_TOKEN")) or not cfg.diarize.enabled)
    probe = (
        "import json,sys\n"
        "r={}\n"
        "try:\n import torch; r['torch']=torch.__version__; r['cuda']=torch.cuda.is_available(); "
        "r['gpu']=torch.cuda.get_device_name(0) if r['cuda'] else None\n"
        "except Exception as e: r['torch_error']=repr(e)\n"
        "try:\n import faster_whisper; r['faster_whisper']=faster_whisper.__version__\n"
        "except Exception as e: r['fw_error']=repr(e)\n"
        "try:\n import pyannote.audio as pa; r['pyannote']=pa.__version__\n"
        "except Exception as e: r['pyannote_error']=repr(e)\n"
        "print(json.dumps(r))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        info = {"error": proc.stderr[-500:]}
    report("torch（CUDA）", bool(info.get("cuda")), f"torch {info.get('torch')} / GPU {info.get('gpu')} {info.get('torch_error', '')}")
    report("faster-whisper", "faster_whisper" in info, info.get("faster_whisper") or info.get("fw_error", ""))
    report("pyannote.audio", "pyannote" in info, info.get("pyannote") or info.get("pyannote_error", ""))

    from .minutes.llm import LLMUnavailable, make_llm

    try:
        llm = make_llm(cfg)
        llm.check_available()
        report(f"要約用の LLM（{llm.name}）", True)
    except LLMUnavailable as e:
        report("要約用の LLM", False, str(e))
    if cfg.minutes.provider == "claude":
        report("ANTHROPIC_API_KEY", bool(os.environ.get("ANTHROPIC_API_KEY")))
    return 0 if ok else 1


def cmd_purge(cfg: Config, args: argparse.Namespace) -> int:
    from .retention.purge import find_purge_targets, purge

    now = datetime.now()
    targets = find_purge_targets(cfg, now)
    if not targets:
        print(f"保存期間（{cfg.retention.audio_days}日）を過ぎた音声はありません。")
        return 0
    print(f"保存期間（{cfg.retention.audio_days}日）を過ぎた音声: {len(targets)} 件")
    print("| 音声ファイル | 会議ID | 文字起こし完了日 | 経過日数 |")
    print("|---|---|---|---|")
    for t in targets:
        print(f"| {t.audio_path.name} | {t.conversation_id} | {t.transcribed_at:%Y-%m-%d} | {t.age_days} |")
    if not args.execute:
        print("\n削除していません。削除するには --execute を付けて実行してください。")
        return 0
    for p in purge(cfg, targets, now):
        print(f"削除: {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kijun", description="会話録音の文字起こし・議事録作成")
    p.add_argument("--config", type=Path, default=None, help="設定ファイル（既定: ./config.toml）")
    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("minutes", help="議事録の定時処理").add_subparsers(dest="action", required=True)
    m.add_parser("run", help="inbox の録音を文字起こしし、議事録を作る（タスクスケジューラから実行）").set_defaults(func=cmd_minutes_run, log_file=True)
    m.add_parser("status", help="未処理の録音・未作成の議事録・失敗の記録を表示する").set_defaults(func=cmd_minutes_status)
    m.add_parser("reset-failures", help="失敗の記録を消し、次回の実行で再試行させる").set_defaults(func=cmd_minutes_reset)
    r = m.add_parser("regenerate", help="文字起こし済みの会議の議事録を作り直す")
    r.add_argument("conversation", help="会議ID（transcripts のファイル名から .json を除いたもの）")
    r.add_argument("--provider", choices=["ollama", "claude"], default=None)
    r.set_defaults(func=cmd_minutes_regenerate, log_file=True)

    t = sub.add_parser("transcribe", help="音声1本で文字起こしと話者分離を試す（inbox には触れない）")
    t.add_argument("--audio", type=Path, required=True)
    t.add_argument("--out", type=Path, default=None)
    t.set_defaults(func=cmd_transcribe)

    sub.add_parser("check", help="GPU・モデル・Ollama・フォルダの準備状況を確認する").set_defaults(func=cmd_check)

    pa = sub.add_parser("purge-audio", help="保存期間を過ぎた音声を一覧表示する（--execute で削除）")
    pa.add_argument("--execute", action="store_true")
    pa.set_defaults(func=cmd_purge)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"設定エラー: {e}", file=sys.stderr)
        return 2
    _setup_logging(cfg, to_file=getattr(args, "log_file", False))
    return args.func(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
