"""Tests for model resolution, offline cache checks, and stdlib streaming downloads."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import pytest

from wyoming_asr4all import MODEL_REVISIONS
from wyoming_asr4all.download import (
    DOWNLOAD_TIMEOUT_SECONDS,
    USER_AGENT,
    ensure_model_downloaded,
    resolve_model_name,
    resolve_tier_name,
)


class _FakeHTTPResponse:
    """Minimal context-manager mock for HTTP responses."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        status: int = 200,
        content_length: int | None = None,
        linked_etag: str | None = None,
        fail_after: int | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.status = status
        self._fail_after = fail_after
        self._reads = 0
        self.headers: dict[str, str] = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        if linked_etag is not None:
            self.headers["X-Linked-Etag"] = linked_etag

    def read(self, _size: int = -1) -> bytes:
        if self._fail_after is not None and self._reads >= self._fail_after:
            raise OSError("simulated connection reset")
        self._reads += 1
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_resolve_model_name_auto() -> None:
    assert resolve_model_name("auto", machine="aarch64") == "asr4all-s"
    assert resolve_model_name("auto", machine="arm64") == "asr4all-s"
    assert resolve_model_name("auto", machine="x86_64") == "asr4all-m"


def test_resolve_model_name_explicit_and_invalid() -> None:
    assert resolve_model_name("asr4all-l") == "asr4all-l"
    with pytest.raises(ValueError, match="Unsupported model"):
        resolve_model_name("asr4all-xl")


def test_resolve_tier_name() -> None:
    assert resolve_tier_name("low_latency") == "stream_c16r4"
    assert resolve_tier_name("balanced") == "stream_c64r16"
    assert resolve_tier_name("high_accuracy") == "stream_c256r32"
    assert resolve_tier_name("stream_c512r8") == "stream_c512r8"
    with pytest.raises(ValueError, match="Unsupported streaming tier"):
        resolve_tier_name("unknown_tier")


def test_ensure_model_downloaded_offline_hit(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    onnx_dir.mkdir(parents=True)
    meta = {
        "weights": "asr4all.onnx.data",
        "graphs": {
            "stream_c16r4": "stream_c16r4.onnx",
            "pcec_c16": "pcec_c16.onnx",
        },
    }
    (onnx_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (onnx_dir / "asr4all.onnx.data").write_bytes(b"weights")
    (onnx_dir / "stream_c16r4.onnx").write_bytes(b"graph1")
    (onnx_dir / "pcec_c16.onnx").write_bytes(b"graph2")

    with patch("wyoming_asr4all.download._open_url") as mock_open:
        result = ensure_model_downloaded("asr4all-s", tmp_path)

    assert result == onnx_dir
    mock_open.assert_not_called()


def test_ensure_model_downloaded_streams_and_atomically_replaces(tmp_path: Path) -> None:
    rev = MODEL_REVISIONS["asr4all-s"]
    meta = {
        "weights": "asr4all.onnx.data",
        "graphs": {"stream_c16r4": "stream_c16r4.onnx"},
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    payloads = {
        f"https://huggingface.co/futo-org/asr4all-s/resolve/{rev}/onnx/metadata.json": [
            meta_bytes[:20],
            meta_bytes[20:],
        ],
        f"https://huggingface.co/futo-org/asr4all-s/resolve/{rev}/onnx/asr4all.onnx.data": [
            b"weight-",
            b"chunks",
        ],
        f"https://huggingface.co/futo-org/asr4all-s/resolve/{rev}/onnx/stream_c16r4.onnx": [
            b"onnx-graph",
        ],
    }

    seen_requests: list[tuple[str, str | None, float]] = []

    def fake_open(req, timeout=None, redirect_handler=None):
        url = req.full_url
        seen_requests.append((url, req.get_header("User-agent"), timeout))
        chunks = payloads[url]
        body = b"".join(chunks)
        return _FakeHTTPResponse(
            chunks,
            content_length=len(body),
            linked_etag=f'"{hashlib.sha256(body).hexdigest()}"',
        )

    with (
        patch("wyoming_asr4all.download._open_url", side_effect=fake_open),
        patch.dict(
            "wyoming_asr4all.download.MODEL_METADATA_SHA256",
            {"asr4all-s": hashlib.sha256(meta_bytes).hexdigest()},
        ),
    ):
        onnx_dir = ensure_model_downloaded("asr4all-s", tmp_path)

    assert onnx_dir == tmp_path / "asr4all-s" / "onnx"
    assert (onnx_dir / "metadata.json").read_bytes() == meta_bytes
    assert (onnx_dir / "asr4all.onnx.data").read_bytes() == b"weight-chunks"
    assert (onnx_dir / "stream_c16r4.onnx").read_bytes() == b"onnx-graph"
    # No leftover .tmp files
    assert list(onnx_dir.glob(".*.tmp")) == []
    assert len(seen_requests) == 3
    for _url, ua, timeout in seen_requests:
        assert ua == USER_AGENT
        assert timeout == DOWNLOAD_TIMEOUT_SECONDS


def test_download_verifies_linked_etag_captured_only_on_302_redirect(tmp_path: Path) -> None:
    rev = MODEL_REVISIONS["asr4all-s"]
    meta = {"weights": "asr4all.onnx.data", "graphs": {}}
    meta_bytes = json.dumps(meta).encode("utf-8")
    weights_bytes = b"lfs-weights-payload"

    def fake_open_ok(req, timeout=None, redirect_handler=None):
        if req.full_url.endswith("metadata.json"):
            return _FakeHTTPResponse([meta_bytes], content_length=len(meta_bytes))
        assert req.full_url == (
            f"https://huggingface.co/futo-org/asr4all-s/resolve/{rev}/onnx/asr4all.onnx.data"
        )
        # Simulate HF 302 redirect carrying X-Linked-Etag while final CDN 200 omits it
        redir_headers = Message()
        redir_headers["X-Linked-Etag"] = f'"{hashlib.sha256(weights_bytes).hexdigest()}"'
        redirect_handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            redir_headers,
            "https://cdn.example.invalid/blob",
        )
        return _FakeHTTPResponse([weights_bytes], content_length=len(weights_bytes))

    with (
        patch("wyoming_asr4all.download._open_url", side_effect=fake_open_ok),
        patch.dict(
            "wyoming_asr4all.download.MODEL_METADATA_SHA256",
            {"asr4all-s": hashlib.sha256(meta_bytes).hexdigest()},
        ),
    ):
        onnx_dir = ensure_model_downloaded("asr4all-s", tmp_path)
    assert (onnx_dir / "asr4all.onnx.data").read_bytes() == weights_bytes

    # Now simulate a corrupted CDN body against the 302's X-Linked-Etag on an LFS blob
    bad_dir = tmp_path / "corrupt"
    bad_onnx = bad_dir / "asr4all-s" / "onnx"
    bad_onnx.mkdir(parents=True)
    (bad_onnx / "metadata.json").write_bytes(meta_bytes)

    def fake_open_bad(req, timeout=None, redirect_handler=None):
        redir_headers = Message()
        redir_headers["X-Linked-Etag"] = f'"{"f" * 64}"'
        redirect_handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            redir_headers,
            "https://cdn.example.invalid/blob",
        )
        return _FakeHTTPResponse([b"tampered"], content_length=8)

    with patch("wyoming_asr4all.download._open_url", side_effect=fake_open_bad):
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            ensure_model_downloaded("asr4all-s", bad_dir)

    assert not (bad_onnx / "asr4all.onnx.data").exists()
    assert list(bad_onnx.glob(".*.tmp")) == []


def test_download_cleans_up_tmp_on_content_length_mismatch(tmp_path: Path) -> None:
    def fake_open(req, timeout=None, redirect_handler=None):
        return _FakeHTTPResponse([b"short"], content_length=999)

    with patch("wyoming_asr4all.download._open_url", side_effect=fake_open):
        with pytest.raises(RuntimeError, match="Incomplete download"):
            ensure_model_downloaded("asr4all-s", tmp_path)

    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    assert not (onnx_dir / "metadata.json").exists()
    assert list(onnx_dir.glob(".*.tmp")) == []


def test_download_cleans_up_tmp_on_stream_error(tmp_path: Path) -> None:
    def fake_open(req, timeout=None, redirect_handler=None):
        return _FakeHTTPResponse([b"partial", b"rest"], fail_after=1)

    with patch("wyoming_asr4all.download._open_url", side_effect=fake_open):
        with pytest.raises(OSError, match="simulated connection reset"):
            ensure_model_downloaded("asr4all-s", tmp_path)

    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    assert not (onnx_dir / "metadata.json").exists()
    assert list(onnx_dir.glob(".*.tmp")) == []


def test_download_cleans_up_tmp_on_http_error(tmp_path: Path) -> None:
    def fake_open(req, timeout=None, redirect_handler=None):
        raise urllib.error.HTTPError(
            req.full_url, 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(b"")
        )

    with patch("wyoming_asr4all.download._open_url", side_effect=fake_open):
        with pytest.raises(urllib.error.HTTPError):
            ensure_model_downloaded("asr4all-s", tmp_path)

    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    assert not (onnx_dir / "metadata.json").exists()
    assert list(onnx_dir.glob(".*.tmp")) == []


@pytest.mark.parametrize("bad_name", ["../escape.onnx", "/etc/passwd", "sub/dir.onnx", ".."])
def test_download_rejects_path_traversal_in_metadata(tmp_path: Path, bad_name: str) -> None:
    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    onnx_dir.mkdir(parents=True)
    meta = {"weights": bad_name, "graphs": {}}
    (onnx_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    with patch("wyoming_asr4all.download._open_url") as mock_open:
        with pytest.raises(ValueError, match="Invalid ONNX artifact filename"):
            ensure_model_downloaded("asr4all-s", tmp_path)

    mock_open.assert_not_called()


def test_download_cleans_up_tmp_on_sha256_mismatch(tmp_path: Path) -> None:
    def fake_open(req, timeout=None, redirect_handler=None):
        return _FakeHTTPResponse(
            [b"corrupted"],
            content_length=9,
            linked_etag=f'"{"0" * 64}"',
        )

    with patch("wyoming_asr4all.download._open_url", side_effect=fake_open):
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            ensure_model_downloaded("asr4all-s", tmp_path)

    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    assert not (onnx_dir / "metadata.json").exists()
    assert list(onnx_dir.glob(".*.tmp")) == []


def test_download_fails_closed_when_sha256_missing(tmp_path: Path) -> None:
    meta = {"weights": "asr4all.onnx.data", "graphs": {}}
    meta_bytes = json.dumps(meta).encode("utf-8")

    def fake_open(req, timeout=None, redirect_handler=None):
        if req.full_url.endswith("metadata.json"):
            return _FakeHTTPResponse([meta_bytes], content_length=len(meta_bytes))
        # No X-Linked-Etag on redirect or response
        return _FakeHTTPResponse([b"unverified"], content_length=10)

    with (
        patch("wyoming_asr4all.download._open_url", side_effect=fake_open),
        patch.dict(
            "wyoming_asr4all.download.MODEL_METADATA_SHA256",
            {"asr4all-s": hashlib.sha256(meta_bytes).hexdigest()},
        ),
    ):
        with pytest.raises(RuntimeError, match="Missing SHA-256 verification digest"):
            ensure_model_downloaded("asr4all-s", tmp_path)

    onnx_dir = tmp_path / "asr4all-s" / "onnx"
    assert not (onnx_dir / "asr4all.onnx.data").exists()
    assert list(onnx_dir.glob(".*.tmp")) == []
