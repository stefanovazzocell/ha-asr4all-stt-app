"""CLI entrypoint for the wyoming-asr4all server."""

from __future__ import annotations

import argparse
import asyncio
import logging
import platform
import signal
from functools import partial
from pathlib import Path

from wyoming.server import AsyncServer

from . import MODELS, TIER_ALIASES, VALID_TIERS, __version__
from .download import ensure_model_downloaded, resolve_model_name, resolve_tier_name
from .engine import Asr4AllModel
from .handler import Asr4AllEventHandler

_LOGGER = logging.getLogger(__name__)


def resolve_max_concurrent_sessions(value: int, machine: str | None = None) -> int:
    """Resolve --max-concurrent-sessions (0 = auto: 2 on ARM64, 4 otherwise)."""
    if value < 0:
        raise ValueError(
            f"--max-concurrent-sessions must be >= 0, got {value}"
        )
    if value == 0:
        arch = (machine or platform.machine()).lower()
        if arch in ("aarch64", "arm64", "armv8l"):
            return 2
        return 4
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="wyoming-asr4all",
        description="Wyoming protocol STT server for FUTO asr4all models",
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10300",
        help="unix:// or tcp:// server URI (default: tcp://0.0.0.0:10300)",
    )
    parser.add_argument(
        "--model",
        default="auto",
        choices=["auto", *MODELS.keys()],
        help="Model to load (default: auto)",
    )
    parser.add_argument(
        "--tier",
        default="low_latency",
        choices=[*TIER_ALIASES.keys(), *VALID_TIERS],
        help="Streaming latency tier (default: low_latency)",
    )
    parser.add_argument(
        "--no-pcec",
        action="store_true",
        help="Disable punctuation, capitalization, and error correction",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="ONNX Runtime intra-op CPU threads (0 = auto)",
    )
    parser.add_argument(
        "--max-concurrent-sessions",
        type=int,
        default=0,
        help="Maximum concurrent ASR sessions (0 = auto: 2 on ARM64, 4 otherwise)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/data"),
        help="Directory for cached offline ONNX models (default: /data)",
    )
    parser.add_argument(
        "--zeroconf",
        nargs="?",
        const="asr4all",
        default=None,
        help="Enable mDNS/Zeroconf advertisement with optional service name",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
    )
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    model_name = resolve_model_name(args.model)
    tier_name = resolve_tier_name(args.tier)
    max_sessions = resolve_max_concurrent_sessions(args.max_concurrent_sessions)

    _LOGGER.info(
        "Starting wyoming-asr4all v%s "
        "(model=%s, tier=%s, pcec=%s, max_concurrent_sessions=%d, data_dir=%s)",
        __version__,
        model_name,
        tier_name,
        not args.no_pcec,
        max_sessions,
        args.data_dir,
    )

    onnx_dir = ensure_model_downloaded(model_name, args.data_dir)
    model = Asr4AllModel(
        onnx_dir=onnx_dir,
        tier_name=tier_name,
        enable_pcec=not args.no_pcec,
        cpu_threads=args.cpu_threads,
    )

    server = AsyncServer.from_uri(args.uri)
    session_semaphore = asyncio.Semaphore(max_sessions)

    if args.zeroconf:
        try:
            from wyoming.zeroconf import HomeAssistantZeroconf
        except ImportError as err:
            raise SystemExit(
                "Zeroconf support requires the optional 'zeroconf' extra "
                "(install with: pip install 'wyoming-asr4all[zeroconf]')."
            ) from err

        tcp_server = server
        host = getattr(tcp_server, "host", None)
        port = getattr(tcp_server, "port", None)
        if port is not None:
            zeroconf = HomeAssistantZeroconf(
                name=args.zeroconf,
                port=port,
                host=host,
            )
            await zeroconf.register_server()
            _LOGGER.info("Registered Zeroconf service %r on port %s", args.zeroconf, port)

    _LOGGER.info("Ready and listening on %s", args.uri)
    server_task = asyncio.create_task(
        server.run(
            partial(
                Asr4AllEventHandler,
                model,
                model_name,
                session_semaphore=session_semaphore,
            )
        )
    )

    loop = asyncio.get_running_loop()

    def _handle_signal(sig: signal.Signals) -> None:
        _LOGGER.info("Received %s, shutting down...", sig.name)
        if not server_task.done():
            server_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _handle_signal, sig)
        except NotImplementedError:
            pass

    try:
        await server_task
    except asyncio.CancelledError:
        pass
    finally:
        stop_fn = getattr(server, "stop", None)
        if callable(stop_fn):
            try:
                await stop_fn()
            except Exception:
                _LOGGER.debug("Error stopping Wyoming server", exc_info=True)
        _LOGGER.info("Shutdown complete")


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
