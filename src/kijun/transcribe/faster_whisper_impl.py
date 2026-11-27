"""faster-whisper による文字起こし。GPU が必要なため、文字起こし用の子プロセス（worker.py）からだけ使う。"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np

from ..config import TranscribeConfig
from .base import SAMPLE_RATE, TranscribedSegment

log = logging.getLogger(__name__)


def prepare_cuda_dlls() -> None:
    """Windows で CTranslate2 が cuDNN / cuBLAS の DLL を見つけられない問題への対処。

    CUDA 版の torch は cuDNN 9 と cuBLAS の DLL を torch/lib に同梱している。
    torch を先に import し、そのディレクトリを DLL の検索先に加えると、faster-whisper（CTranslate2）が同じ DLL を使える。
    未検証事項：ユーザーの Windows 実機で、この処理だけで cudnn_ops64_9.dll の読み込みエラーが解消するか。
    """
    if sys.platform != "win32":
        return
    try:
        import torch  # noqa: F401

        lib_dir = Path(torch.__file__).parent / "lib"
        if lib_dir.is_dir():
            os.add_dll_directory(str(lib_dir))
            os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception as e:  # torch が無い環境では何もしない
        log.debug("torch の DLL ディレクトリを追加できませんでした: %s", e)


def load_audio(path: Path) -> np.ndarray:
    """音声ファイルを 16kHz モノラルの float32 波形として読む（faster-whisper 同梱の PyAV を使う）。"""
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


class FasterWhisperTranscriber:
    def __init__(self, cfg: TranscribeConfig):
        prepare_cuda_dlls()
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.model_name = f"faster-whisper/{cfg.model}"
        try:
            self.model = WhisperModel(cfg.model, device=cfg.device, compute_type=cfg.compute_type)
            self.device = cfg.device
        except Exception as e:
            if not cfg.cpu_fallback or cfg.device == "cpu":
                raise
            log.warning(
                "faster-whisper を %s で読み込めなかったため、CPU（int8）でやり直します。時間がかかります。原因: %s",
                cfg.device,
                e,
            )
            self.model = WhisperModel(cfg.model, device="cpu", compute_type="int8")
            self.device = "cpu"

    def transcribe(self, audio: np.ndarray) -> list[TranscribedSegment]:
        segments, info = self.model.transcribe(
            audio,
            language=self.cfg.language,
            vad_filter=self.cfg.vad_filter,
            beam_size=self.cfg.beam_size,
            condition_on_previous_text=self.cfg.condition_on_previous_text,
            initial_prompt=self.cfg.initial_prompt or None,
            word_timestamps=False,
        )
        # segments は generator。モデルを解放する前に最後まで評価する。
        result = [TranscribedSegment(float(s.start), float(s.end), s.text) for s in segments]
        log.info("文字起こし完了: %d 区間（言語 %s、音声 %.0f 秒）", len(result), info.language, info.duration)
        return result

    def close(self) -> None:
        del self.model
