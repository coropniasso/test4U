"""純粋な計算部分（設定、ファイル名、話者の突き合わせ、チャンク分割、スキーマ、描画）のテスト。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from fakes import FakeLLM, fake_raw
from kijun.config import ConfigError, load_config
from kijun.ingest.filename import parse_recording_name
from kijun.minutes.chunk import split_into_chunks
from kijun.minutes.generate import GenerationResult, generate_minutes
from kijun.minutes.models import MinutesDraft, strict_json_schema
from kijun.minutes.prompt import MeetingInfo
from kijun.minutes.render import render_minutes
from kijun.minutes.transcript import TranscriptRecord
from kijun.transcribe.base import SpeakerTurn, TranscribedSegment, Utterance
from kijun.transcribe.merge import build_utterances

REPO = Path(__file__).resolve().parents[1]
FORMATS, KINDS = ["f2f", "call"], ["teirei", "sagyou", "zatsudan"]


# ---- 設定 ----

def test_example_config_loads():
    cfg = load_config(REPO / "config.example.toml")
    assert cfg.paths.inbox.as_posix() == "C:/Users/PC_User/iCloudDrive/myrec-test/inbox"
    assert cfg.minutes.provider == "ollama"
    assert cfg.minutes.ollama.model == "qwen3:14b"
    assert cfg.retention.audio_days == 30
    # 相対パスは設定ファイルのあるディレクトリを基準にする
    assert cfg.paths.work_dir == REPO / "data" / "work"


def test_unknown_key_is_rejected(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[minutes]\nprovidr = "ollama"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="providr"):
        load_config(p)


def test_missing_explicit_config_is_error(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "none.toml")


# ---- ファイル名 ----

def test_parse_convention_name():
    r = parse_recording_name(Path("20260920_1930_f2f_teirei.m4a"), FORMATS, KINDS)
    assert r.conversation_id == "20260920_1930_f2f_teirei"
    assert r.recorded_at == datetime(2026, 9, 20, 19, 30)
    assert (r.setting_format, r.setting_kind, r.recorded_at_source) == ("f2f", "teirei", "filename")
    assert r.warnings == ()


def test_unknown_kind_is_kept_with_warning():
    r = parse_recording_name(Path("20260920_1930_call_uchiawase.m4a"), FORMATS, KINDS)
    assert r.setting_kind == "uchiawase"
    assert r.warnings


def test_non_convention_name_uses_mtime():
    mtime = datetime(2026, 11, 27, 6, 5, 33)
    r = parse_recording_name(Path("新規録音 3.m4a"), FORMATS, KINDS, mtime=mtime)
    assert r.conversation_id == "20261127_0605_新規録音_3"
    assert r.recorded_at_source == "mtime"
    assert r.setting_format is None


def test_unknown_format_falls_back_to_mtime():
    r = parse_recording_name(Path("20260920_1930_zoom_teirei.m4a"), FORMATS, KINDS, mtime=datetime(2026, 9, 20, 20, 0))
    assert r.recorded_at_source == "mtime"
    assert r.conversation_id == "20260920_1930_zoom_teirei"  # 先頭が日付なので接頭辞を重ねない


# ---- 話者の突き合わせ ----

def test_build_utterances_assigns_and_merges():
    segs = [
        TranscribedSegment(0.0, 2.0, "こんにちは。"),
        TranscribedSegment(2.3, 4.0, "始めます。"),
        TranscribedSegment(5.0, 7.0, "はい。"),
        TranscribedSegment(20.0, 21.0, "  "),
        TranscribedSegment(30.0, 31.0, "誰か"),
    ]
    turns = [SpeakerTurn(0.0, 4.2, "SPEAKER_00"), SpeakerTurn(4.5, 8.0, "SPEAKER_01")]
    utts = build_utterances(segs, turns, merge_gap_sec=1.0)
    assert [(u.seq, u.speaker_label, u.text) for u in utts] == [
        (0, "SPEAKER_00", "こんにちは。始めます。"),
        (1, "SPEAKER_01", "はい。"),
        (2, None, "誰か"),
    ]
    assert utts[0].end_sec == 4.0


def test_merge_respects_max_length():
    segs = [TranscribedSegment(i * 10.0, i * 10.0 + 9.5, "あ") for i in range(10)]
    turns = [SpeakerTurn(0, 100, "SPEAKER_00")]
    utts = build_utterances(segs, turns, merge_gap_sec=1.0, max_utterance_sec=30)
    assert all(u.end_sec - u.start_sec <= 30 for u in utts)
    assert len(utts) == 4


# ---- チャンク分割 ----

def _utts(n, step=60.0):
    return [Utterance(i, "SPEAKER_00", i * step, i * step + step - 1, f"t{i}") for i in range(n)]


def test_chunks_cover_all_with_overlap():
    utts = _utts(60)  # 60分
    chunks = split_into_chunks(utts, chunk_minutes=20, overlap_minutes=2)
    covered = {u.seq for c in chunks for u in c.utterances}
    assert covered == set(range(60))
    for a, b in zip(chunks, chunks[1:]):
        assert b.seq_from <= a.seq_to  # 重なりがある
        assert b.seq_from > a.seq_from  # 前に進む
        overlap_sec = a.utterances[-1].end_sec - b.utterances[0].start_sec
        assert 0 < overlap_sec <= 3 * 60
    assert all(c.utterances[-1].end_sec - c.utterances[0].start_sec <= 20 * 60 for c in chunks)


def test_long_monologue_is_single_chunk():
    utts = [Utterance(0, "S", 0, 3000, "長い"), Utterance(1, "S", 3000, 3010, "短い")]
    chunks = split_into_chunks(utts, 20, 2)
    assert [len(c.utterances) for c in chunks] == [1, 1]


def test_short_meeting_is_one_chunk():
    assert len(split_into_chunks(_utts(5), 20, 2)) == 1


# ---- スキーマ ----

def test_strict_schema_is_self_contained():
    s = strict_json_schema(MinutesDraft)
    text = str(s)
    assert "$ref" not in text and "$defs" not in text

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(s)


# ---- 生成と描画 ----

def _info(duration=3600.0):
    return MeetingInfo("c1", datetime(2026, 9, 20, 19, 30), "filename", "f2f", "teirei", duration)


def test_generate_single_chunk_skips_reduce():
    llm = FakeLLM()
    res = generate_minutes(llm, _info(), _utts(5), 20, 2)
    assert len(llm.calls) == 1 and res.reduce_status == "not_needed"


def test_generate_multi_chunk_reduces_and_removes_unknown_seq():
    llm = FakeLLM(extra_seq=999)
    res = generate_minutes(llm, _info(), _utts(60), 20, 2)
    assert res.chunks >= 3
    assert len(llm.calls) == res.chunks + 1
    assert res.reduce_status == "ok"
    assert res.removed_seq == res.chunks  # 各区間で存在しない番号 999 が1回ずつ取り除かれる


def test_generate_reduce_failure_concatenates():
    res = generate_minutes(FakeLLM(fail_reduce=True), _info(), _utts(60), 20, 2)
    assert res.reduce_status == "failed_concatenated"
    assert len(res.draft.decisions) == res.chunks


def test_render_contains_sections_and_refs():
    raw = fake_raw(4)
    rec = TranscriptRecord(
        conversation_id="20260920_1930_f2f_teirei", source_file="20260920_1930_f2f_teirei.m4a", source_size=5,
        processed_path="20260920_1930_f2f_teirei.m4a", recorded_at=datetime(2026, 9, 20, 19, 30),
        recorded_at_source="filename", setting_format="f2f", setting_kind="teirei",
        duration_sec=raw["duration_sec"], transcribed_at=datetime(2026, 9, 21, 6, 0),
        transcriber=raw["transcriber"], diarization=raw["diarization"],
        utterances=[Utterance.from_dict(u) for u in raw["utterances"]],
    )
    res = generate_minutes(FakeLLM(), _info(), rec.utterances, 20, 2)
    md = render_minutes(rec, res, "fake/llm", datetime(2026, 9, 21, 6, 5))
    assert md.startswith("# 議事録 2026-09-20 19:30 対面 定例：題名")
    for h in ["## 要旨", "## 決定事項", "## ToDo", "## 議題ごとの議論", "## 未決事項・持ち越し", "## 文字起こし全文"]:
        assert h in md
    assert "［00:00:00 SPEAKER_00］" in md
    assert "根拠の発言を特定できず" in md  # seq が空の未決事項
    assert "SPEAKER_01：発言 2 回" in md


def test_render_empty_transcript():
    rec = TranscriptRecord("x", "x.m4a", 1, "x.m4a", datetime(2026, 1, 1), "mtime", None, None, 10.0,
                           datetime(2026, 1, 1), {}, {"status": "failed", "error": "HF_TOKEN なし"}, [])
    res = generate_minutes(FakeLLM(), _info(10), [], 20, 2)
    md = render_minutes(rec, res, "fake", datetime(2026, 1, 1))
    assert "話者分離：失敗" in md and "明確に決定された事項は記録されていない" in md
    assert isinstance(res, GenerationResult)
