"""Wyoming protocol event handler for asr4all."""

from __future__ import annotations

import asyncio
import logging

from wyoming.asr import (
    Transcribe,
    Transcript,
    TranscriptChunk,
    TranscriptStart,
    TranscriptStop,
)
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler

from . import __version__
from .engine import SAMPLE_RATE, Asr4AllModel, MaxAudioDurationError, StreamingSession

_LOGGER = logging.getLogger(__name__)

DEFAULT_SEMAPHORE_TIMEOUT_SECONDS = 5.0
DEFAULT_IDLE_TIMEOUT_SECONDS = 30.0
MAX_AUDIO_CHUNK_BYTES = 1024 * 1024  # 1 MiB
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 48_000
VALID_SAMPLE_WIDTHS = (1, 2, 4)
VALID_CHANNELS = (1, 2)


class Asr4AllEventHandler(AsyncEventHandler):
    """Handle Wyoming ASR events for a single client connection."""

    def __init__(
        self,
        model: Asr4AllModel,
        model_name: str,
        *args,
        session_semaphore: asyncio.Semaphore | None = None,
        semaphore_timeout: float = DEFAULT_SEMAPHORE_TIMEOUT_SECONDS,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.model = model
        self.model_name = model_name
        self._session_semaphore = session_semaphore
        self._semaphore_timeout = semaphore_timeout
        self._idle_timeout = idle_timeout
        self._semaphore_acquired = False
        self._session: StreamingSession | None = None
        self._converter: AudioChunkConverter | None = None
        self._last_partial = ""
        self._language = "en"
        self._idle_task: asyncio.Task[None] | None = None
        self._last_activity = 0.0
        self._in_inference = False
        self._timed_out = False

    def _cancel_idle_timer(self) -> None:
        task = self._idle_task
        self._idle_task = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _arm_idle_timer(self) -> None:
        self._last_activity = asyncio.get_running_loop().time()
        if (
            self._idle_timeout > 0
            and self._session is not None
            and (self._idle_task is None or self._idle_task.done())
        ):
            self._idle_task = asyncio.create_task(self._idle_watchdog())

    def _cleanup_session(self) -> None:
        """Release any active session, idle watchdog, and concurrency slot."""
        self._cancel_idle_timer()
        self._session = None
        self._converter = None
        self._in_inference = False
        if self._semaphore_acquired and self._session_semaphore is not None:
            self._semaphore_acquired = False
            self._session_semaphore.release()

    async def _idle_watchdog(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._session is not None:
                if self._in_inference:
                    await asyncio.sleep(self._idle_timeout)
                    continue
                remaining = (self._last_activity + self._idle_timeout) - loop.time()
                if remaining <= 0:
                    break
                await asyncio.sleep(remaining)
        except asyncio.CancelledError:
            return

        if self._session is None:
            return

        _LOGGER.warning(
            "Streaming session timed out after %.1fs of inactivity",
            self._idle_timeout,
        )
        self._timed_out = True
        self._cleanup_session()

        try:
            await self.write_event(
                Error(
                    text=f"Session timed out after {self._idle_timeout:g}s of inactivity",
                    code="idle-timeout",
                ).event()
            )
        except Exception:
            _LOGGER.debug("Failed to send idle-timeout error event", exc_info=True)

        writer = getattr(self, "writer", None)
        if writer is not None:
            try:
                writer.close()
            except Exception:
                _LOGGER.debug("Failed to close idle client writer", exc_info=True)

    async def disconnect(self) -> None:
        """Ensure session resources and semaphore slot are released on disconnect."""
        self._cleanup_session()
        await super().disconnect()

    @staticmethod
    def _validate_audio_start(audio_start: AudioStart) -> str | None:
        if not (MIN_SAMPLE_RATE <= audio_start.rate <= MAX_SAMPLE_RATE):
            return (
                f"Unsupported sample rate {audio_start.rate}; "
                f"expected {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE} Hz"
            )
        if audio_start.width not in VALID_SAMPLE_WIDTHS:
            return (
                f"Unsupported sample width {audio_start.width}; "
                f"expected one of {VALID_SAMPLE_WIDTHS}"
            )
        if audio_start.channels not in VALID_CHANNELS:
            return (
                f"Unsupported channel count {audio_start.channels}; "
                f"expected one of {VALID_CHANNELS}"
            )
        return None

    async def handle_event(self, event: Event) -> bool:
        """Process an incoming Wyoming event. Return False to close connection."""
        if self._timed_out:
            return False

        if Describe.is_type(event.type):
            info = self._build_info()
            await self.write_event(info.event())
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self._language = transcribe.language or "en"
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            validation_error = self._validate_audio_start(audio_start)
            if validation_error is not None:
                _LOGGER.warning("Rejecting AudioStart: %s", validation_error)
                await self.write_event(
                    Error(text=validation_error, code="invalid-audio-format").event()
                )
                return False

            if self._session is not None or self._semaphore_acquired:
                self._cleanup_session()

            if self._session_semaphore is not None:
                try:
                    await asyncio.wait_for(
                        self._session_semaphore.acquire(),
                        timeout=self._semaphore_timeout,
                    )
                    self._semaphore_acquired = True
                except asyncio.TimeoutError:
                    _LOGGER.warning(
                        "Rejecting AudioStart: maximum concurrent sessions reached"
                    )
                    await self.write_event(
                        Error(
                            text="Server busy: maximum concurrent sessions reached",
                            code="server-busy",
                        ).event()
                    )
                    return False

            try:
                self._session = self.model.create_session()
                self._last_partial = ""
                self._timed_out = False
                if (
                    audio_start.rate != SAMPLE_RATE
                    or audio_start.width != 2
                    or audio_start.channels != 1
                ):
                    self._converter = AudioChunkConverter(
                        rate=SAMPLE_RATE, width=2, channels=1
                    )
                else:
                    self._converter = None

                await self.write_event(
                    TranscriptStart(language=self._language).event()
                )
                self._arm_idle_timer()
            except BaseException:
                self._cleanup_session()
                raise

            return True

        if AudioChunk.is_type(event.type):
            if self._session is None:
                return True

            if (
                event.payload is not None
                and len(event.payload) > MAX_AUDIO_CHUNK_BYTES
            ):
                _LOGGER.warning(
                    "Rejecting oversized AudioChunk (%d bytes > %d)",
                    len(event.payload),
                    MAX_AUDIO_CHUNK_BYTES,
                )
                self._cleanup_session()
                await self.write_event(
                    Error(
                        text=(
                            f"Audio chunk size {len(event.payload)} exceeds "
                            f"maximum of {MAX_AUDIO_CHUNK_BYTES} bytes"
                        ),
                        code="chunk-too-large",
                    ).event()
                )
                return False

            chunk = AudioChunk.from_event(event)

            self._last_activity = asyncio.get_running_loop().time()
            if self._converter is not None:
                chunk = self._converter.convert(chunk)

            partial = ""
            try:
                if hasattr(self._session, "append_pcm"):
                    ready = self._session.append_pcm(chunk.audio)
                    if ready:
                        self._in_inference = True
                        try:
                            partial = await asyncio.to_thread(self._session.step_pending)
                        finally:
                            self._last_activity = asyncio.get_running_loop().time()
                            self._in_inference = False
                else:
                    self._in_inference = True
                    try:
                        partial = await asyncio.to_thread(
                            self._session.feed_pcm, chunk.audio
                        )
                    finally:
                        self._last_activity = asyncio.get_running_loop().time()
                        self._in_inference = False
            except MaxAudioDurationError as err:
                _LOGGER.warning("Closing session: %s", err)
                self._cleanup_session()
                await self.write_event(
                    Error(text=str(err), code="max-duration-exceeded").event()
                )
                return False

            if partial and partial != self._last_partial:
                self._last_partial = partial
                await self.write_event(TranscriptChunk(text=partial).event())

            self._last_activity = asyncio.get_running_loop().time()
            return True

        if AudioStop.is_type(event.type):
            if self._session is None:
                self._cleanup_session()
                await self.write_event(
                    Transcript(text="", language=self._language).event()
                )
                return False

            session = self._session
            self._session = None
            self._cancel_idle_timer()

            try:
                final_text = await asyncio.to_thread(session.finish)

                if final_text and final_text != self._last_partial:
                    await self.write_event(TranscriptChunk(text=final_text).event())

                await self.write_event(TranscriptStop().event())
                await self.write_event(
                    Transcript(text=final_text, language=self._language).event()
                )
            finally:
                self._cleanup_session()

            return False

        return True

    def _build_info(self) -> Info:
        return Info(
            asr=[
                AsrProgram(
                    name="asr4all",
                    description="Fast, streaming on-device speech-to-text with FUTO asr4all",
                    attribution=Attribution(
                        name="FUTO",
                        url="https://huggingface.co/futo-org/asr4all-s",
                    ),
                    installed=True,
                    version=__version__,
                    supports_transcript_streaming=True,
                    requires_external_vad=True,
                    models=[
                        AsrModel(
                            name=self.model_name,
                            description=f"FUTO {self.model_name} ({self.model.tier['name']})",
                            attribution=Attribution(
                                name="FUTO",
                                url=f"https://huggingface.co/futo-org/{self.model_name}",
                            ),
                            installed=True,
                            version=__version__,
                            languages=["en"],
                        )
                    ],
                )
            ]
        )
