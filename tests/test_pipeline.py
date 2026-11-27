"""定時実行の本体（run_once）のテスト。文字起こしと LLM は偽の実装を使う。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from conftest import put_audio
from fakes import FakeLLM, FakeTranscriber
from kijun.minutes.pipeline import TranscriptionError, run_once, subprocess_transcriber
from kijun.minutes.state import AlreadyRunning, FailureLedger, run_lock
from kijun.minutes.transcript import TranscriptRecord
from kijun.retention.purge import find_purge_targets, purge


def test_full_run_creates_transcript_and_minutes(cfg):
    put_audio(cfg, "20260920_1930_f2f_teirei.m4a")
    tr, llm = FakeTranscriber(), FakeLLM()
    s = run_once(cfg, tr, llm)
    assert s.ok and s.transcribed == ["20260920_1930_f2f_teirei"] and s.minutes_written == ["20260920_1930_f2f_teirei"]
    # 音声は inbox から processed に移る
    assert not (cfg.paths.inbox / "20260920_1930_f2f_teirei.m4a").exists()
    assert (cfg.paths.processed / "20260920_1930_f2f_teirei.m4a").exists()
    rec = TranscriptRecord.load(cfg.paths.transcripts / "20260920_1930_f2f_teirei.json")
    assert rec.setting_format == "f2f" and len(rec.utterances) == 6
    md = (cfg.paths.minutes / "20260920_1930_f2f_teirei.md").read_text(encoding="utf-8")
    assert "# 議事録 2026-09-20 19:30 対面 定例" in md
    # 作業用コピーは消える、ロックも消える
    assert list(cfg.paths.work_dir.iterdir()) == []
    assert not cfg.paths.state_file.with_name("minutes.lock").exists()
    # 2回目の実行では何もしない
    s2 = run_once(cfg, tr, llm)
    assert s2.transcribed == [] and s2.minutes_written == [] and len(tr.calls) == 1


def test_recent_file_is_postponed(cfg):
    put_audio(cfg, "a.m4a", age_minutes=3)
    put_audio(cfg, "b.txt")
    tr = FakeTranscriber()
    s = run_once(cfg, tr, FakeLLM())
    assert s.transcribed == [] and tr.calls == []
    assert (cfg.paths.inbox / "a.m4a").exists()


def test_transcription_failure_keeps_audio_and_stops_after_max_attempts(cfg):
    put_audio(cfg, "x.m4a")
    tr = FakeTranscriber(fail=True)
    for i in range(cfg.intake.max_attempts):
        s = run_once(cfg, tr, FakeLLM())
        assert not s.ok
    assert (cfg.paths.inbox / "x.m4a").exists()  # 録音は動かさない
    s = run_once(cfg, tr, FakeLLM())
    assert s.skipped == ["x.m4a"] and len(tr.calls) == cfg.intake.max_attempts
    FailureLedger(cfg.paths.state_file).reset_all()
    tr.fail = False
    assert run_once(cfg, tr, FakeLLM()).ok


def test_llm_unavailable_keeps_transcript_for_next_run(cfg):
    put_audio(cfg, "20260920_1930_call_sagyou.m4a")
    s = run_once(cfg, FakeTranscriber(), FakeLLM(available=False))
    assert s.transcribed and not s.minutes_written and not s.ok
    assert not (cfg.paths.minutes / "20260920_1930_call_sagyou.md").exists()
    # LLM に接続できなかったことは失敗回数に数えない
    assert FailureLedger(cfg.paths.state_file).data == {}
    s2 = run_once(cfg, FakeTranscriber(), FakeLLM())
    assert s2.minutes_written == ["20260920_1930_call_sagyou"]


def test_minutes_failure_counts_attempts(cfg):
    put_audio(cfg, "20260920_1930_f2f_teirei.m4a")
    run_once(cfg, FakeTranscriber(), FakeLLM(fail_all=True))
    assert FailureLedger(cfg.paths.state_file).attempts("minutes:20260920_1930_f2f_teirei") == 1


def test_resume_when_move_failed(cfg):
    """前回、文字起こしを保存した後・音声を移す前に止まった場合、再文字起こしせずに移動だけ行う。"""
    p = put_audio(cfg, "20260920_1930_f2f_teirei.m4a")
    run_once(cfg, FakeTranscriber(), FakeLLM())
    # 移動前の状態を再現する
    (cfg.paths.processed / p.name).rename(p)
    tr = FakeTranscriber()
    run_once(cfg, tr, FakeLLM())
    assert tr.calls == [] and not p.exists() and (cfg.paths.processed / p.name).exists()


def test_same_id_different_recording_gets_suffix(cfg):
    put_audio(cfg, "20260920_1930_f2f_teirei.m4a", content=b"first")
    run_once(cfg, FakeTranscriber(), FakeLLM())
    put_audio(cfg, "20260920_1930_f2f_teirei.m4a", content=b"second-recording")
    s = run_once(cfg, FakeTranscriber(), FakeLLM())
    assert s.transcribed == ["20260920_1930_f2f_teirei_2"]
    assert (cfg.paths.processed / "20260920_1930_f2f_teirei_2.m4a").exists()


def test_missing_inbox_is_reported(cfg):
    cfg.paths.inbox.rmdir()
    with pytest.raises(FileNotFoundError, match="inbox"):
        run_once(cfg, FakeTranscriber(), FakeLLM())


def test_lock_prevents_concurrent_run(cfg):
    lock = cfg.paths.state_file.with_name("minutes.lock")
    with run_lock(lock, 6):
        with pytest.raises(AlreadyRunning):
            run_once(cfg, FakeTranscriber(), FakeLLM())


def test_purge_after_retention(cfg):
    put_audio(cfg, "20260920_1930_f2f_teirei.m4a")
    t0 = datetime.now()
    run_once(cfg, FakeTranscriber(), FakeLLM(), now=lambda: t0)
    assert find_purge_targets(cfg, t0 + timedelta(days=29)) == []
    targets = find_purge_targets(cfg, t0 + timedelta(days=30))
    assert len(targets) == 1
    purge(cfg, targets, t0 + timedelta(days=30))
    assert not (cfg.paths.processed / "20260920_1930_f2f_teirei.m4a").exists()
    rec = TranscriptRecord.load(cfg.paths.transcripts / "20260920_1930_f2f_teirei.json")
    assert rec.audio_purged_at is not None
    assert (cfg.paths.minutes / "20260920_1930_f2f_teirei.md").exists()  # 議事録は残る


def test_auto_purge_in_run(cfg):
    cfg.retention.auto_purge = True
    put_audio(cfg, "a.m4a")
    t0 = datetime.now()
    run_once(cfg, FakeTranscriber(), FakeLLM(), now=lambda: t0)
    s = run_once(cfg, FakeTranscriber(), FakeLLM(), now=lambda: t0 + timedelta(days=31))
    assert s.purged == 1


def test_subprocess_worker_failure_is_reported(cfg, tmp_path):
    """子プロセスの起動経路の確認。faster-whisper が無い環境では、原因を含むエラーになる。"""
    pytest.importorskip("pydantic")
    try:
        import faster_whisper  # noqa: F401
        pytest.skip("faster-whisper が入っている環境では実際に文字起こしが走るため飛ばす")
    except ImportError:
        pass
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    with pytest.raises(TranscriptionError, match="faster_whisper"):
        subprocess_transcriber(cfg)(audio, tmp_path / "out.json")


def test_cli_status_runs(cfg, tmp_path, capsys):
    from kijun.cli import main

    conf = tmp_path / "config.toml"
    conf.write_text(
        "[paths]\n" + "\n".join(f'{k} = "{getattr(cfg.paths, k).as_posix()}"' for k in vars(cfg.paths)) + "\n",
        encoding="utf-8",
    )
    put_audio(cfg, "a.m4a")
    assert main(["--config", str(conf), "minutes", "status"]) == 0
    assert "a.m4a" in capsys.readouterr().out
