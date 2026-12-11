"""Tests for Wyoming protocol event handling and runtime hardening."""

from __future__ import annotations

import asyncio

import pytest

from wyoming.asr import (
    Transcribe,
    Transcript,
    TranscriptChunk,
    TranscriptStart,
    TranscriptStop,
)
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info

from wyoming_asr4all.__main__ import resolve_max_concurrent_sessions
from wyoming_asr4all.engine import MaxAudioDurationError
from wyoming_asr4all.handler import (
    MAX_AUDIO_CHUNK_BYTES,
    Asr4AllEventHandler,
)


class _MockSession:
    def __init__(self, *, fail_duration: bool = False) -> None:
        self._chunks = 0
        self._fail_duration = fail_duration

    def feed_pcm(self, pcm_bytes: bytes) -> str:
        if self._fail_duration:
            raise MaxAudioDurationError("Utterance exceeds maximum duration of 300s")
        self._chunks += 1
        if self._chunks == 1:
            return "turn on"
        return "turn on the"

    def finish(self) -> str:
        return "Turn on the lights."


class _MockModel:
    tier = {"name": "stream_c16r4"}

    def __init__(self, *, fail_duration: bool = False) -> None:
        self._fail_duration = fail_duration

    def create_session(self) -> _MockSession:
        return _MockSession(fail_duration=self._fail_duration)


class _RecordingHandler(Asr4AllEventHandler):
    def __init__(
        self,
        model,
        model_name: str,
        *,
        session_semaphore: asyncio.Semaphore | None = None,
        semaphore_timeout: float = 0.05,
        idle_timeout: float = 30.0,
    ) -> None:
        super().__init__(
            model,
            model_name,
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            session_semaphore=session_semaphore,
            semaphore_timeout=semaphore_timeout,
            idle_timeout=idle_timeout,
        )
        self.emitted: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.emitted.append(event)


def test_resolve_max_concurrent_sessions() -> None:
    assert resolve_max_concurrent_sessions(0, machine="aarch64") == 2
    assert resolve_max_concurrent_sessions(0, machine="arm64") == 2
    assert resolve_max_concurrent_sessions(0, machine="x86_64") == 4
    assert resolve_max_concurrent_sessions(6, machine="aarch64") == 6
    with pytest.raises(ValueError, match="must be >= 0"):
        resolve_max_concurrent_sessions(-1)


@pytest.mark.asyncio
async def test_wyoming_describe_and_streaming_transcript() -> None:
    handler = _RecordingHandler(_MockModel(), "asr4all-s")

    assert await handler.handle_event(Describe().event()) is True
    assert Info.is_type(handler.emitted[-1].type)
    info = Info.from_event(handler.emitted[-1])
    assert info.asr[0].name == "asr4all"
    assert info.asr[0].supports_transcript_streaming is True
    assert info.asr[0].models[0].languages == ["en"]

    handler.emitted.clear()
    assert await handler.handle_event(Transcribe(language="en").event()) is True
    assert await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    assert TranscriptStart.is_type(handler.emitted[-1].type)

    pcm = b"\x00\x00" * 640
    assert await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event()) is True
    assert TranscriptChunk.from_event(handler.emitted[-1]).text == "turn on"

    assert await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event()) is True
    assert TranscriptChunk.from_event(handler.emitted[-1]).text == "turn on the"

    keep_open = await handler.handle_event(AudioStop().event())
    assert keep_open is False

    # Expect final TranscriptChunk, TranscriptStop, and Transcript
    types = [e.type for e in handler.emitted[-3:]]
    assert TranscriptChunk.is_type(types[0])
    assert TranscriptChunk.from_event(handler.emitted[-3]).text == "Turn on the lights."
    assert TranscriptStop.is_type(types[1])
    assert Transcript.is_type(types[2])
    assert Transcript.from_event(handler.emitted[-1]).text == "Turn on the lights."


@pytest.mark.asyncio
async def test_concurrency_semaphore_limit_and_release() -> None:
    sem = asyncio.Semaphore(1)
    model = _MockModel()

    h1 = _RecordingHandler(model, "asr4all-s", session_semaphore=sem, semaphore_timeout=0.05)
    h2 = _RecordingHandler(model, "asr4all-s", session_semaphore=sem, semaphore_timeout=0.05)

    # First client acquires the only slot
    assert await h1.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    assert sem.locked()

    # Second client times out and receives a server-busy Error
    assert await h2.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is False
    assert Error.is_type(h2.emitted[-1].type)
    assert Error.from_event(h2.emitted[-1]).code == "server-busy"

    # First client finishes -> releases semaphore
    assert await h1.handle_event(AudioStop().event()) is False
    assert not sem.locked()

    # Third client can now acquire cleanly, and disconnect() releases even without AudioStop
    h3 = _RecordingHandler(model, "asr4all-s", session_semaphore=sem, semaphore_timeout=0.05)
    assert await h3.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    assert sem.locked()
    await h3.disconnect()
    assert not sem.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rate", "width", "channels"),
    [
        (4000, 2, 1),   # rate too low
        (96000, 2, 1),  # rate too high
        (16000, 3, 1),  # invalid width
        (16000, 2, 6),  # invalid channels
    ],
)
async def test_invalid_audio_start_rejected(rate: int, width: int, channels: int) -> None:
    sem = asyncio.Semaphore(1)
    handler = _RecordingHandler(_MockModel(), "asr4all-s", session_semaphore=sem)

    keep_open = await handler.handle_event(
        AudioStart(rate=rate, width=width, channels=channels).event()
    )
    assert keep_open is False
    assert Error.is_type(handler.emitted[-1].type)
    assert Error.from_event(handler.emitted[-1]).code == "invalid-audio-format"
    assert not sem.locked()


@pytest.mark.asyncio
async def test_oversized_audio_chunk_rejected_and_releases_semaphore() -> None:
    sem = asyncio.Semaphore(1)
    handler = _RecordingHandler(_MockModel(), "asr4all-s", session_semaphore=sem)

    assert await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    assert sem.locked()

    huge_pcm = b"\x00" * (MAX_AUDIO_CHUNK_BYTES + 2)
    keep_open = await handler.handle_event(
        AudioChunk(rate=16000, width=2, channels=1, audio=huge_pcm).event()
    )
    assert keep_open is False
    assert Error.is_type(handler.emitted[-1].type)
    assert Error.from_event(handler.emitted[-1]).code == "chunk-too-large"
    assert not sem.locked()


@pytest.mark.asyncio
async def test_max_duration_exceeded_emits_error_and_releases_semaphore() -> None:
    sem = asyncio.Semaphore(1)
    handler = _RecordingHandler(
        _MockModel(fail_duration=True), "asr4all-s", session_semaphore=sem
    )

    assert await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    assert sem.locked()

    pcm = b"\x00\x00" * 640
    keep_open = await handler.handle_event(
        AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event()
    )
    assert keep_open is False
    assert Error.is_type(handler.emitted[-1].type)
    assert Error.from_event(handler.emitted[-1]).code == "max-duration-exceeded"
    assert not sem.locked()


@pytest.mark.asyncio
async def test_idle_timeout_cleans_up_session_and_releases_semaphore() -> None:
    sem = asyncio.Semaphore(1)
    handler = _RecordingHandler(
        _MockModel(),
        "asr4all-s",
        session_semaphore=sem,
        idle_timeout=0.05,
    )

    assert await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    assert sem.locked()

    # Wait longer than idle_timeout without sending AudioChunk or AudioStop
    await asyncio.sleep(0.12)

    assert not sem.locked()
    assert Error.is_type(handler.emitted[-1].type)
    assert Error.from_event(handler.emitted[-1]).code == "idle-timeout"
    # Subsequent event on timed-out handler returns False cleanly
    assert await handler.handle_event(AudioStop().event()) is False


@pytest.mark.asyncio
async def test_append_pcm_skips_thread_pool_until_ready_and_reuses_watchdog() -> None:
    from unittest.mock import patch

    class _TwoPhaseSession:
        def __init__(self) -> None:
            self.appends = 0
            self.steps = 0

        def append_pcm(self, _pcm: bytes) -> bool:
            self.appends += 1
            return self.appends >= 2

        def step_pending(self) -> str:
            self.steps += 1
            return "hello"

        def finish(self) -> str:
            return "Hello."

    class _TwoPhaseModel:
        tier = {"name": "stream_c16r4"}

        def create_session(self) -> _TwoPhaseSession:
            return _TwoPhaseSession()

    handler = _RecordingHandler(_TwoPhaseModel(), "asr4all-s", idle_timeout=5.0)
    assert await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event()) is True
    watchdog_task = handler._idle_task
    assert watchdog_task is not None

    pcm = b"\x00\x00" * 320
    to_thread_calls = 0
    orig_to_thread = asyncio.to_thread

    async def counting_to_thread(func, /, *args, **kwargs):
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await orig_to_thread(func, *args, **kwargs)

    with patch("wyoming_asr4all.handler.asyncio.to_thread", side_effect=counting_to_thread):
        # First chunk: append_pcm returns False -> zero to_thread calls, same watchdog task
        assert await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event()) is True
        assert to_thread_calls == 0
        assert handler._idle_task is watchdog_task

        # Second chunk: append_pcm returns True -> 1 to_thread call for step_pending
        assert await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event()) is True
        assert to_thread_calls == 1
        assert handler._idle_task is watchdog_task
        assert TranscriptChunk.from_event(handler.emitted[-1]).text == "hello"

        assert await handler.handle_event(AudioStop().event()) is False
        assert to_thread_calls == 2  # +1 for finish()
