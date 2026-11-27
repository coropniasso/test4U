"""pyannote.audio による話者分離。GPU が必要なため、文字起こし用の子プロセス（worker.py）からだけ使う。"""

from __future__ import annotations

import logging
import os

import numpy as np

from ..config import DiarizeConfig
from .base import SAMPLE_RATE, SpeakerTurn

log = logging.getLogger(__name__)


class DiarizationUnavailable(RuntimeError):
    pass


class PyannoteDiarizer:
    def __init__(self, cfg: DiarizeConfig):
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise DiarizationUnavailable(
                "環境変数 HF_TOKEN が設定されていません。Hugging Face のアクセストークンを作成し、"
                f"モデルページ（{cfg.model} と pyannote/segmentation-3.0）で利用条件に同意したうえで、"
                "`setx HF_TOKEN <トークン>` を実行してください。"
            )
        import torch
        from pyannote.audio import Pipeline

        self.model_name = cfg.model
        self.cfg = cfg
        try:
            pipeline = Pipeline.from_pretrained(cfg.model, token=token)  # pyannote.audio 4.x
        except TypeError:
            pipeline = Pipeline.from_pretrained(cfg.model, use_auth_token=token)  # pyannote.audio 3.x
        if pipeline is None:
            raise DiarizationUnavailable(
                f"{cfg.model} を読み込めませんでした。モデルページで利用条件に同意しているか、"
                "HF_TOKEN が正しいかを確認してください。"
            )
        device = cfg.device
        if device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA が使えないため、話者分離を CPU で実行します。")
            device = "cpu"
        pipeline.to(torch.device(device))
        self.pipeline = pipeline

    def diarize(self, audio: np.ndarray) -> list[SpeakerTurn]:
        import torch

        # ファイルのパスではなく波形を渡す。pyannote 4.x の音声読み込み（torchcodec）は
        # Windows で FFmpeg の DLL を要求するため、それを避ける。
        waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
        kwargs = {}
        if self.cfg.num_speakers > 0:
            kwargs["num_speakers"] = self.cfg.num_speakers
        output = self.pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)
        # 4.x は DiarizeOutput、3.x は Annotation を返す。
        # exclusive_speaker_diarization は話者の重なりを除いたもので、文字起こしとの突き合わせに向く。
        annotation = getattr(output, "exclusive_speaker_diarization", None) or getattr(
            output, "speaker_diarization", output
        )
        turns = [
            SpeakerTurn(float(seg.start), float(seg.end), str(label))
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]
        log.info("話者分離完了: %d 区間、%d 人", len(turns), len({t.speaker_label for t in turns}))
        return turns
