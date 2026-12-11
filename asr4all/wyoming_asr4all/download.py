"""Model resolution and offline ONNX artifact downloader for asr4all."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import urllib.request
from pathlib import Path

from . import (
    MODEL_METADATA_SHA256,
    MODEL_REVISIONS,
    MODELS,
    TIER_ALIASES,
    VALID_TIERS,
    __version__,
)

_LOGGER = logging.getLogger(__name__)

HF_BASE_URL = "https://huggingface.co"
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
DOWNLOAD_TIMEOUT_SECONDS = 60.0
USER_AGENT = f"wyoming-asr4all/{__version__}"


def resolve_model_name(model: str, machine: str | None = None) -> str:
    """Resolve 'auto' or an explicit model name to a supported asr4all model key."""
    if model == "auto":
        arch = (machine or platform.machine()).lower()
        if arch in ("aarch64", "arm64", "armv8l"):
            return "asr4all-s"
        return "asr4all-m"

    if model not in MODELS:
        raise ValueError(
            f"Unsupported model {model!r}; expected 'auto' or one of {sorted(MODELS)}"
        )
    return model


def resolve_tier_name(tier: str) -> str:
    """Resolve a friendly tier alias or explicit graph name to a valid ONNX tier name."""
    resolved = TIER_ALIASES.get(tier, tier)
    if resolved not in VALID_TIERS:
        raise ValueError(
            f"Unsupported streaming tier {tier!r}; expected one of "
            f"{list(TIER_ALIASES)} or {list(VALID_TIERS)}"
        )
    return resolved


def _validate_onnx_filename(name: str) -> str:
    """Ensure artifact filenames from metadata.json cannot escape the onnx/ directory."""
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or "\\" in name
        or name in (".", "..")
        or Path(name).name != name
    ):
        raise ValueError(f"Invalid ONNX artifact filename {name!r}")
    return name


def _required_onnx_files(meta: dict) -> list[str]:
    """Return the list of files inside onnx/ required for offline inference."""
    files = ["metadata.json"]
    if meta.get("weights"):
        files.append(_validate_onnx_filename(meta["weights"]))
    for filename in meta.get("graphs", {}).values():
        validated = _validate_onnx_filename(filename)
        if validated not in files:
            files.append(validated)
    return files


def _extract_sha256_etag(headers: object | None) -> str | None:
    """Return a 64-hex SHA-256 digest from HF's X-Linked-Etag header, if present."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("X-Linked-Etag")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip('"').lower()
    if len(cleaned) == 64 and all(ch in "0123456789abcdef" for ch in cleaned):
        return cleaned
    return None


class _LinkedEtagRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture HF's X-Linked-Etag SHA-256 header from 302 redirect responses."""

    def __init__(self) -> None:
        super().__init__()
        self.linked_sha256: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if self.linked_sha256 is None:
            self.linked_sha256 = _extract_sha256_etag(headers)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(
    req: urllib.request.Request,
    timeout: float,
    redirect_handler: _LinkedEtagRedirectHandler,
):
    opener = urllib.request.build_opener(redirect_handler)
    return opener.open(req, timeout=timeout)


def _download_single_file(
    repo_id: str,
    revision: str,
    remote_path: str,
    dest: Path,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    expected_sha256: str | None = None,
) -> None:
    """Stream a file from Hugging Face Hub directly to a temp file and atomically rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE_URL}/{repo_id}/resolve/{revision}/{remote_path}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp_dest = dest.with_name(f".{dest.name}.tmp")
    redirect_handler = _LinkedEtagRedirectHandler()

    try:
        with _open_url(req, timeout=timeout, redirect_handler=redirect_handler) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status is not None and status != 200:
                raise RuntimeError(f"Unexpected HTTP status {status} downloading {url}")

            expected_length: int | None = None
            headers = getattr(resp, "headers", None)
            if headers is not None:
                raw_length = headers.get("Content-Length")
                if raw_length is not None:
                    try:
                        parsed = int(raw_length)
                        if parsed >= 0:
                            expected_length = parsed
                    except ValueError:
                        expected_length = None

            normalized_expected = (
                expected_sha256.strip().lower()
                if expected_sha256 is not None
                else None
            )
            resolved_sha256 = (
                normalized_expected
                or redirect_handler.linked_sha256
                or _extract_sha256_etag(headers)
            )
            if resolved_sha256 is None:
                raise RuntimeError(
                    f"Missing SHA-256 verification digest for {url}; refusing unverified download"
                )
            hasher = hashlib.sha256()

            bytes_written = 0
            with tmp_dest.open("wb") as fh:
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
                    bytes_written += len(chunk)

            if expected_length is not None and bytes_written != expected_length:
                raise RuntimeError(
                    f"Incomplete download for {url}: "
                    f"expected {expected_length} bytes, got {bytes_written}"
                )

            actual_sha256 = hasher.hexdigest()
            if actual_sha256 != resolved_sha256:
                raise RuntimeError(
                    f"SHA-256 mismatch for {url}: "
                    f"expected {resolved_sha256}, got {actual_sha256}"
                )

        tmp_dest.replace(dest)
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise


def ensure_model_downloaded(model_name: str, data_dir: Path) -> Path:
    """Ensure all ONNX artifacts for `model_name` exist locally under `data_dir`.

    Never hits the network when all required files are already present on disk.
    Returns the path to the local `onnx/` directory.
    """
    if model_name not in MODELS:
        raise ValueError(f"Unsupported model {model_name!r}")

    repo_id = MODELS[model_name]
    revision = MODEL_REVISIONS[model_name]
    onnx_dir = data_dir / model_name / "onnx"
    meta_path = onnx_dir / "metadata.json"

    if not meta_path.is_file():
        _LOGGER.info(
            "Downloading metadata.json for %s from %s@%s",
            model_name,
            repo_id,
            revision[:12],
        )
        _download_single_file(
            repo_id,
            revision,
            "onnx/metadata.json",
            meta_path,
            expected_sha256=MODEL_METADATA_SHA256[model_name],
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = _required_onnx_files(meta)

    missing = [name for name in required if not (onnx_dir / name).is_file()]
    if not missing:
        _LOGGER.info("All ONNX files for %s already present in %s", model_name, onnx_dir)
        return onnx_dir

    _LOGGER.info(
        "Downloading %d missing ONNX artifact(s) for %s from %s@%s",
        len(missing),
        model_name,
        repo_id,
        revision[:12],
    )
    for name in missing:
        _LOGGER.debug("Downloading onnx/%s -> %s", name, onnx_dir / name)
        _download_single_file(repo_id, revision, f"onnx/{name}", onnx_dir / name)

    return onnx_dir
