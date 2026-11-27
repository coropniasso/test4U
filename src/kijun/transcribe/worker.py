"""文字起こし用の子プロセスの入口。

  python -m kijun.transcribe.worker --audio <音声> --out <結果のJSON> [--config config.toml]

議事録作成側（親プロセス）は torch を import せず、文字起こしと話者分離をこの子プロセスに任せる。
子プロセスが終了すれば OS が GPU メモリを確実に解放するので、その後に Ollama が VRAM を使える
（docs/implementation-plan.md 1章「プロセスの境界 = VRAM の境界」）。
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

from ..config import Config, load_config
from .base import SAMPLE_RATE
from .merge import build_utterances

log = logging.getLogger("kijun.transcribe.worker")


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_worker(cfg: Config, audio_path: Path, out_path: Path) -> dict:
    from .faster_whisper_impl import FasterWhisperTranscriber, load_audio, prepare_cuda_dlls

    prepare_cuda_dlls()
    t0 = time.monotonic()
    audio = load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE
    log.info("音声を読み込みました: %s（%.1f 分）", audio_path.name, duration / 60)

    transcriber = FasterWhisperTranscriber(cfg.transcribe)
    segments = transcriber.transcribe(audio)
    transcriber_info = {"model": transcriber.model_name, "device": transcriber.device}
    transcriber.close()
    del transcriber
    _free_gpu()
    t1 = time.monotonic()

    diarization: dict = {"status": "skipped", "model": None, "error": None}
    turns = []
    if cfg.diarize.enabled:
        try:
            from .pyannote_impl import PyannoteDiarizer

            diarizer = PyannoteDiarizer(cfg.diarize)
            turns = diarizer.diarize(audio)
            diarization = {"status": "ok", "model": diarizer.model_name, "error": None}
            del diarizer
        except Exception as e:  # 話者分離に失敗しても、文字起こしだけで議事録を作る
            log.exception("話者分離に失敗しました。話者ラベルなしで続けます。")
            diarization = {"status": "failed", "model": cfg.diarize.model, "error": f"{type(e).__name__}: {e}"}
        _free_gpu()
    t2 = time.monotonic()

    utterances = build_utterances(
        segments,
        turns,
        merge_gap_sec=cfg.transcribe.merge_gap_sec,
        max_utterance_sec=cfg.transcribe.max_utterance_sec,
    )
    result = {
        "duration_sec": duration,
        "transcriber": transcriber_info,
        "diarization": diarization,
        "timing_sec": {"transcribe": round(t1 - t0, 1), "diarize": round(t2 - t1, 1)},
        "utterances": [u.to_dict() for u in utterances],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out_path)
    log.info(
        "完了: 発話 %d 件、文字起こし %.0f 秒、話者分離 %.0f 秒", len(utterances), t1 - t0, t2 - t1
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kijun.transcribe.worker")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [worker] %(levelname)s %(message)s", stream=sys.stderr
    )
    cfg = load_config(args.config)
    run_worker(cfg, args.audio, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
