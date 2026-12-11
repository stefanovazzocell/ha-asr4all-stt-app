"""Wyoming protocol server for FUTO asr4all speech-to-text models."""

from __future__ import annotations

__version__ = "0.1.1"

MODELS: dict[str, str] = {
    "asr4all-s": "futo-org/asr4all-s",
    "asr4all-m": "futo-org/asr4all-m",
    "asr4all-l": "futo-org/asr4all-l",
}

MODEL_REVISIONS: dict[str, str] = {
    "asr4all-s": "87a6b5d093723fe37e9f69ad26307a3b95a31af0",
    "asr4all-m": "7d6e9145109a5bece4f05831d046e93d27e38a99",
    "asr4all-l": "79d1c23bc8f1174cee576b40bbaa0118bd95abed",
}

MODEL_METADATA_SHA256: dict[str, str] = {
    "asr4all-s": "b73014a78a53883202752c6c451eb8aa4bd691e8eb96d7de083bb0c3b2894926",
    "asr4all-m": "e32f62550eaf2de70fadf7bd043ee96e1e34a9c3cb74ca968e5d5f258538edc5",
    "asr4all-l": "63c6b2b00249d904e40092483626eb1e4578cea0753845a2c2a2fe9bb4ff7708",
}

TIER_ALIASES: dict[str, str] = {
    "low_latency": "stream_c16r4",
    "balanced": "stream_c64r16",
    "high_accuracy": "stream_c256r32",
}

VALID_TIERS: tuple[str, ...] = (
    "stream_c16r4",
    "stream_c32r8",
    "stream_c64r16",
    "stream_c128r24",
    "stream_c256r32",
    "stream_c512r8",
)
