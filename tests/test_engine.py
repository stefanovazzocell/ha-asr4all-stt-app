"""Unit tests for the asr4all streaming engine and PCEC slot renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wyoming_asr4all.engine import (
    MAX_AUDIO_SECONDS,
    SAMPLE_RATE,
    Asr4AllModel,
    MaxAudioDurationError,
    StreamingSession,
    _varint,
    render_slots,
)


def test_render_slots_punctuation_and_casing() -> None:
    meta = {
        "vocab": ["", " hello", " world", " how", " are", " you"],
        "blank_id": 99,
        "ctrl": {
            "cap": 10,
            "allcaps": 11,
            "period": 12,
            "comma": 13,
            "question": 14,
        },
    }
    slots = [1, 1, 99, 13, 2, 12, 3, 4, 5, 14]
    assert render_slots(meta, slots) == "Hello, world. How are you?"


class _FakeModel:
    """Minimal mock of Asr4AllModel to test StreamingSession chunking & trimming."""

    def __init__(self) -> None:
        self.vocab = ["", " turn", " on", " lights"]
        self.blank = 0
        self.spf = 640
        self.tier = {
            "name": "stream_c16r4",
            "pcec": None,
            "window": 20 * 640,  # 12800 samples (0.8s)
            "commit": 16,  # 10240 samples (0.64s)
            "lookahead": 4,
            "n_out": 3,
            "dim": 0,
        }
        self.pcec_meta = None
        self.pcec_rung = None
        self.calls = 0

    def zeros(self, name: str) -> np.ndarray:
        return np.zeros((1, 1), dtype=np.float32)

    def run_stream(
        self, win: np.ndarray, filter_cache: np.ndarray, attn_cache: np.ndarray
    ) -> list[np.ndarray]:
        self.calls += 1
        lp = np.full((1, 16, 4), -10.0, dtype=np.float32)
        lp[0, :, 0] = 0.0  # blank by default
        if self.calls == 1:
            lp[0, 0, 1] = 5.0  # " turn"
            lp[0, 2, 2] = 5.0  # " on"
        else:
            lp[0, 0, 3] = 5.0  # " lights"
        return [lp, filter_cache + 1, attn_cache + 1]


def test_streaming_session_incremental_feed_and_finish() -> None:
    model = _FakeModel()
    session = StreamingSession(model)  # type: ignore[arg-type]

    # Feed 0.4s (6400 samples) -> below 0.8s window, no step yet
    chunk_half = np.zeros(6400, dtype=np.int16).tobytes()
    assert session.feed_pcm(chunk_half) == ""
    assert model.calls == 0

    # Feed another 0.4s -> reaches 0.8s window, triggers step 1 and trims 0.64s (10240 samples)
    partial = session.feed_pcm(chunk_half)
    assert model.calls == 1
    assert partial == "turn on"
    assert len(session.pcm) == 12800 - 10240

    # Finish flushes remaining 0.16s (4 frames)
    final_text = session.finish()
    assert model.calls == 2
    assert final_text == "turn on lights"
    assert len(session.pcm) == 0


def test_streaming_session_enforces_max_audio_duration() -> None:
    assert MAX_AUDIO_SECONDS == 300

    model = _FakeModel()
    session = StreamingSession(model, max_audio_seconds=1.0)  # type: ignore[arg-type]

    # 0.5s fits within 1.0s limit
    half_sec = np.zeros(SAMPLE_RATE // 2, dtype=np.int16).tobytes()
    session.feed_pcm(half_sec)
    assert session.total_samples == SAMPLE_RATE // 2

    # Another 0.5s reaches exact limit (1.0s)
    session.feed_pcm(half_sec)
    assert session.total_samples == SAMPLE_RATE

    # Any additional audio exceeds the cap and raises without modifying total_samples
    extra = np.zeros(160, dtype=np.int16).tobytes()
    with pytest.raises(MaxAudioDurationError, match="maximum duration"):
        session.feed_pcm(extra)
    assert session.total_samples == SAMPLE_RATE


def test_varint_rejects_oversized_and_truncated() -> None:
    with pytest.raises(ValueError, match="Malformed protobuf varint"):
        _varint(b"\x80" * 11 + b"\x01", 0)
    with pytest.raises(ValueError, match="Truncated protobuf varint"):
        _varint(b"\x80", 0)


def test_model_validates_corrupt_metadata(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "metadata.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to read/parse"):
        Asr4AllModel(onnx_dir=onnx_dir, tier_name="stream_c16r4")

    (onnx_dir / "metadata.json").write_text('{"vocab": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        Asr4AllModel(onnx_dir=onnx_dir, tier_name="stream_c16r4")


def test_streaming_session_rolling_buffer_compaction_and_growth() -> None:
    model = _FakeModel()
    session = StreamingSession(model)  # type: ignore[arg-type]
    initial_win = session._win

    # Feed many small chunks (320 samples = 20ms each) to force compaction & multiple steps
    small_chunk = (np.ones(320, dtype=np.int16) * 16384).tobytes()
    for _ in range(100):  # 32,000 samples = 2.0s
        if session.append_pcm(small_chunk):
            session.step_pending()

    assert session._win is initial_win
    assert model.calls >= 2

    # Feed a single oversized chunk (> 2 * window = 25,600 samples) to verify buffer growth
    big_chunk = np.zeros(30_000, dtype=np.int16).tobytes()
    assert session.append_pcm(big_chunk) is True
    assert len(session._pcm_buf) >= 30_000
