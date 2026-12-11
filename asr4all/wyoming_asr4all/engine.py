"""Stateful streaming ONNX inference engine for FUTO asr4all models."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 300
MAX_AUDIO_SAMPLES = MAX_AUDIO_SECONDS * SAMPLE_RATE
PAUSE_THRESHOLDS = (1, 2, 4, 8, 16, 32, 64, 128)


class MaxAudioDurationError(ValueError):
    """Raised when a streaming utterance exceeds the maximum allowed audio duration."""

NP_DTYPE: dict[str, Any] = {
    "tensor(int64)": np.int64,
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
}

# ONNX TensorProto data types -> numpy
_NP_OF_ONNX: dict[int, Any] = {
    1: np.float32,
    6: np.int32,
    7: np.int64,
    9: np.bool_,
    10: np.float16,
    11: np.float64,
}


def _pause_bucket(blanks: int) -> int:
    return sum(1 for threshold in PAUSE_THRESHOLDS if blanks >= threshold)


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = val = 0
    while True:
        if shift > 63:
            raise ValueError("Malformed protobuf varint")
        if i >= len(buf):
            raise ValueError("Truncated protobuf varint")
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7


def _fields(buf: bytes):
    """Yield (field_number, wire_type, value) over a protobuf message."""
    i, mv = 0, memoryview(buf)
    while i < len(buf):
        key, i = _varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            val, i = _varint(buf, i)
        elif wt == 2:
            n, i = _varint(buf, i)
            val, i = mv[i : i + n], i + n
        elif wt == 1:
            val, i = None, i + 8
        elif wt == 5:
            val, i = None, i + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        yield num, wt, val


def _external_tensors(model_bytes: bytes):
    """Extract external-data initializer descriptors from an ONNX ModelProto."""
    for num, _, graph in _fields(model_bytes):
        if num != 7:
            continue
        for gnum, _, tensor in _fields(bytes(graph)):
            if gnum != 5:
                continue
            dims: list[int] = []
            dtype = 0
            name = ""
            external: dict[str | None, str | None] = {}
            location = 0
            for tnum, wt, val in _fields(bytes(tensor)):
                if tnum == 1:
                    if wt == 0:
                        dims.append(val)
                    else:
                        j, raw = 0, bytes(val)
                        while j < len(raw):
                            d, j = _varint(raw, j)
                            dims.append(d)
                elif tnum == 2:
                    dtype = val
                elif tnum == 8:
                    name = bytes(val).decode()
                elif tnum == 13:
                    kv = {
                        k: bytes(v).decode()
                        for k, _, v in _fields(bytes(val))
                        if v is not None
                    }
                    external[kv.get(1)] = kv.get(2)
                elif tnum == 14:
                    location = val
            if location == 1:
                yield {
                    "name": name,
                    "dtype": dtype,
                    "dims": dims,
                    "offset": int(external.get("offset") or 0),
                    "length": int(external["length"]),
                }


def render_slots(meta: dict[str, Any], slots: list[int]) -> str:
    """Decode PCEC lattice slots into punctuated, cased text."""
    vocab, blank, ctrl = meta["vocab"], meta["blank_id"], meta["ctrl"]
    case = {ctrl["cap"]: "cap", ctrl["allcaps"]: "upper"}
    punct = {ctrl["period"]: ".", ctrl["comma"]: ",", ctrl["question"]: "?"}
    words: list[list[Any]] = []
    pending, prev = "", -1

    for idx in slots:
        if idx in (prev, blank):
            prev = idx
            continue
        prev = idx
        if idx in case:
            pending = case[idx]
        elif idx in punct:
            if words:
                words[-1][2] = punct[idx]
        elif idx < len(vocab) and vocab[idx]:
            if vocab[idx].startswith(" ") or not words:
                words.append([[vocab[idx]], pending, ""])
                pending = ""
            else:
                words[-1][0].append(vocab[idx])

    out: list[str] = []
    sentence_start = True
    for pieces, cas, pnc in words:
        word = "".join(pieces).strip()
        if not word:
            continue
        if cas == "upper":
            word = word.upper()
        elif cas == "cap" or sentence_start:
            word = word[:1].upper() + word[1:]
        sentence_start = pnc in (".", "?")
        out.append(word + pnc)
    return " ".join(out)


def _load_and_validate_metadata(meta_path: Path) -> dict[str, Any]:
    """Load and validate metadata.json with an actionable error message."""
    try:
        raw_text = meta_path.read_text(encoding="utf-8")
        meta = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(
            f"Failed to read/parse {meta_path}: {err}. "
            f"Delete {meta_path.parent.parent} and restart to re-download the model."
        ) from err

    if not isinstance(meta, dict):
        raise ValueError(
            f"Invalid {meta_path}: expected JSON object. "
            f"Delete {meta_path.parent.parent} and restart to re-download the model."
        )

    vocab = meta.get("vocab")
    blank_id = meta.get("blank_id")
    streaming = meta.get("streaming")
    graphs = meta.get("graphs")
    spf = streaming.get("samples_per_frame") if isinstance(streaming, dict) else None

    if (
        not isinstance(vocab, list)
        or not isinstance(blank_id, int)
        or isinstance(blank_id, bool)
        or not isinstance(spf, int)
        or isinstance(spf, bool)
        or spf <= 0
        or not isinstance(graphs, dict)
    ):
        raise ValueError(
            f"Incomplete or invalid {meta_path}. "
            f"Delete {meta_path.parent.parent} and restart to re-download the model."
        )
    return meta


class Asr4AllModel:
    """Shared read-only ONNX sessions and memory-mapped weights for an asr4all tier."""

    def __init__(
        self,
        onnx_dir: Path,
        tier_name: str,
        enable_pcec: bool = True,
        cpu_threads: int = 0,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        meta_path = self.onnx_dir / "metadata.json"
        self.meta: dict[str, Any] = _load_and_validate_metadata(meta_path)
        self.vocab: list[str] = self.meta["vocab"]
        self.blank: int = int(self.meta["blank_id"])
        self.spf: int = int(self.meta["streaming"]["samples_per_frame"])

        if tier_name not in self.meta["graphs"]:
            raise ValueError(
                f"Tier {tier_name!r} not found in {self.onnx_dir / 'metadata.json'}"
            )

        # Determine which graphs to load: only the active tier + matching PCEC rung/flush.
        pcec_meta = self.meta.get("pcec") or {}
        rungs = pcec_meta.get("rungs", {})
        tier_rung = pcec_meta.get("tier_rung", {})
        rung_key = tier_rung.get(tier_name)
        rung = rungs.get(str(rung_key)) or rungs.get(rung_key) if rung_key is not None else None

        graphs_to_load: dict[str, str] = {tier_name: self.meta["graphs"][tier_name]}
        if enable_pcec and rung is not None:
            pcec_name = rung["name"]
            pcec_flush = rung["flush"]
            graphs_to_load[pcec_name] = self.meta["graphs"][pcec_name]
            graphs_to_load[pcec_flush] = self.meta["graphs"][pcec_flush]
        else:
            rung = None

        self._keepalive: list[Any] = []
        weights = (
            self._map_weights(self.onnx_dir / self.meta["weights"], graphs_to_load)
            if self.meta.get("weights")
            else {}
        )

        self._sessions: dict[str, ort.InferenceSession] = {}
        self.inputs: dict[str, tuple[Any, str]] = {}
        self.outputs: dict[str, tuple[Any, str]] = {}

        for name, filename in graphs_to_load.items():
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.enable_cpu_mem_arena = False
            so.add_session_config_entry("session.disable_prepacking", "1")
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.inter_op_num_threads = 1
            if cpu_threads > 0:
                so.intra_op_num_threads = cpu_threads
            for tensor_name, ort_val in weights.get(filename, {}).items():
                so.add_initializer(tensor_name, ort_val)
            sess = ort.InferenceSession(
                str(self.onnx_dir / filename),
                so,
                providers=["CPUExecutionProvider"],
            )
            self._sessions[name] = sess
            self.inputs.update({i.name: (i.shape, i.type) for i in sess.get_inputs()})
            self.outputs.update({o.name: (o.shape, o.type) for o in sess.get_outputs()})

        window = int(self.shape(f"{tier_name}_pcm")[-1])
        commit = int(self.out_shape(f"{tier_name}_log_probs")[1])
        has_hidden = f"{tier_name}_hidden" in self.outputs
        self.tier: dict[str, Any] = {
            "name": tier_name,
            "pcec": rung,
            "window": window,
            "commit": commit,
            "lookahead": window // self.spf - commit,
            "n_out": 4 if has_hidden else 3,
            "dim": int(self.out_shape(f"{tier_name}_hidden")[-1]) if has_hidden else 0,
        }
        self.pcec_meta: dict[str, Any] | None = pcec_meta if rung is not None else None
        self.pcec_rung: dict[str, Any] | None = rung

    def _map_weights(
        self, data_file: Path, graph_files: dict[str, str]
    ) -> dict[str, dict[str, ort.OrtValue]]:
        """Memory-map shared weights once and bind views to each ONNX graph."""
        data = np.memmap(data_file, dtype=np.uint8, mode="r")
        self._keepalive.append(data)
        shared: dict[tuple[int, int], ort.OrtValue] = {}
        out: dict[str, dict[str, ort.OrtValue]] = {}

        for filename in graph_files.values():
            refs: dict[str, ort.OrtValue] = {}
            for tensor in _external_tensors((data_file.parent / filename).read_bytes()):
                key = (tensor["offset"], tensor["length"])
                if key not in shared:
                    arr = data[tensor["offset"] : tensor["offset"] + tensor["length"]].view(
                        _NP_OF_ONNX[tensor["dtype"]]
                    )
                    arr = arr.reshape(tensor["dims"])
                    self._keepalive.append(arr)
                    shared[key] = ort.OrtValue.ortvalue_from_numpy(arr)
                refs[tensor["name"]] = shared[key]
            out[filename] = refs
        return out

    def shape(self, name: str) -> Any:
        return self.inputs[name][0]

    def out_shape(self, name: str) -> Any:
        return self.outputs[name][0]

    def zeros(self, name: str) -> np.ndarray:
        shape, typ = self.inputs[name]
        return np.zeros(tuple(int(d) for d in shape), dtype=NP_DTYPE[typ])

    def run_stream(
        self, win: np.ndarray, filter_cache: np.ndarray, attn_cache: np.ndarray
    ) -> list[np.ndarray]:
        name = self.tier["name"]
        outs = [f"{name}_log_probs", f"{name}_filter_cache_out", f"{name}_attn_cache_out"]
        if self.tier["n_out"] > 3:
            outs.append(f"{name}_hidden")
        return self._sessions[name].run(
            outs,
            {
                f"{name}_pcm": win[None, :],
                "filter_cache": filter_cache,
                "attn_cache": attn_cache,
            },
        )

    def run_pcec(
        self,
        pcec_name: str,
        feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        return self._sessions[pcec_name].run(
            [f"{pcec_name}_slots", f"{pcec_name}_state_out", f"{pcec_name}_seen_out"],
            feed,
        )

    def run_pcec_flush(
        self,
        pcec_name: str,
        flush_name: str,
        feed: dict[str, np.ndarray],
        n_real: int,
    ) -> np.ndarray:
        full_feed = dict(feed)
        full_feed[f"{pcec_name}_n_real"] = np.array(n_real, dtype=np.int64)
        (slots,) = self._sessions[flush_name].run([f"{pcec_name}_tail_slots"], full_feed)
        return slots

    def create_session(
        self, max_audio_seconds: float = MAX_AUDIO_SECONDS
    ) -> StreamingSession:
        """Create an isolated per-utterance streaming session."""
        return StreamingSession(self, max_audio_seconds=max_audio_seconds)


class _PcecState:
    """Per-utterance PCEC (Punctuation, Capitalization, Error Correction) state."""

    def __init__(self, model: Asr4AllModel) -> None:
        assert model.pcec_meta is not None and model.pcec_rung is not None
        self.model = model
        self.meta = model.pcec_meta
        rung = model.pcec_rung
        self.name: str = rung["name"]
        self.flush_name: str = rung["flush"]
        self.n_cache = int(rung.get("cache_tensors", 2))
        self.commit = int(model.shape(f"{self.name}_hyp_ids")[1])
        flush_slots = int(model.out_shape(f"{self.name}_tail_slots")[1])
        self.lookahead = (flush_slots - 1) // 2 - self.commit
        self.wants_acoustic = f"{self.name}_acoustic" in model.inputs
        self.wants_keep = f"{self.name}_keep" in model.inputs
        self.dim = int(model.tier["dim"])

        self.cache: list[np.ndarray] = [
            model.zeros(f"{self.name}_state"),
            model.zeros(f"{self.name}_seen"),
        ]
        self._keep_zeros = (
            np.zeros((1, self.commit), dtype=np.float32) if self.wants_keep else None
        )
        self.ids: list[int] = []
        self.pause: list[int] = []
        self.acoustic: list[np.ndarray] = []
        self.slots: list[int] = []
        self.consumed = 0
        self._open: list[Any] | None = None
        self._blanks = 0
        self._prev = -1

    def pool(self, frame_ids: list[int], hidden: np.ndarray, blank: int) -> None:
        for t, fid in enumerate(frame_ids):
            if fid != self._prev and fid != blank:
                if self._open is not None:
                    self._emit()
                self._open = [fid, hidden[t].astype(np.float64).copy(), 1, self._blanks]
                self._blanks = 0
            elif self._open is not None:
                self._open[1] += hidden[t]
                self._open[2] += 1
            self._prev = fid
            if fid == blank:
                self._blanks += 1

    def flush(self) -> None:
        if self._open is not None:
            self._emit()

    def _emit(self) -> None:
        assert self._open is not None
        tok, acc, count, run = self._open
        self._open = None
        self.ids.append(tok)
        self.acoustic.append((acc / count).astype(np.float32))
        self.pause.append(_pause_bucket(run))

    def drain(self) -> None:
        k = self.commit
        while len(self.ids) >= k:
            outs = self.model.run_pcec(self.name, self._feed(k, k))
            skip = min(2 * k, max(0, 2 * self.lookahead - 2 * self.consumed))
            self.slots += outs[0][0].tolist()[skip : 2 * k]
            self.cache = list(outs[-self.n_cache :])
            del self.ids[:k], self.pause[:k], self.acoustic[:k]
            self.consumed += k

    def tail(self) -> list[int]:
        n = len(self.ids)
        slots = self.model.run_pcec_flush(
            self.name, self.flush_name, self._feed(self.commit, n), n
        )
        valid = 2 * self.lookahead + 2 * n + 1
        skip = max(0, 2 * self.lookahead - 2 * self.consumed)
        return slots[0].tolist()[skip:valid]

    def _feed(self, k: int, n: int) -> dict[str, np.ndarray]:
        ids = np.full((1, k), int(self.meta["pad_in"]), dtype=np.int64)
        pause = np.full((1, k), int(self.meta["pause_blackout"]), dtype=np.int64)
        for i in range(n):
            ids[0, i] = self.ids[i]
            if self.meta.get("real_pause"):
                pause[0, i] = self.pause[i]

        feed: dict[str, np.ndarray] = {
            f"{self.name}_hyp_ids": ids,
            f"{self.name}_pause": pause,
            f"{self.name}_state": self.cache[0],
            f"{self.name}_seen": self.cache[1],
        }
        if self.wants_acoustic:
            ac = np.zeros((1, k, self.dim), dtype=np.float32)
            for i in range(n):
                ac[0, i] = self.acoustic[i]
            feed[f"{self.name}_acoustic"] = ac
        if self._keep_zeros is not None:
            feed[f"{self.name}_keep"] = self._keep_zeros
        return feed

    def render(self, decode_tail: bool = False) -> str:
        slots = self.slots + (self.tail() if decode_tail else [])
        return render_slots(self.meta, slots)


class StreamingSession:
    """Per-utterance streaming ASR session."""

    _INT16_SCALE = np.float32(1.0 / 32768.0)

    def __init__(
        self,
        model: Asr4AllModel,
        max_audio_seconds: float = MAX_AUDIO_SECONDS,
    ) -> None:
        self.model = model
        self.tier = model.tier
        self.spf = model.spf
        self.max_audio_seconds = max_audio_seconds
        self.max_audio_samples = int(max_audio_seconds * SAMPLE_RATE)
        self.filter_cache = model.zeros("filter_cache")
        self.attn_cache = model.zeros("attn_cache")
        self._window_samples = int(self.tier["window"])
        self._pcm_buf = np.empty(max(self._window_samples * 2, 1), dtype=np.float32)
        self._pcm_head = 0
        self._pcm_tail = 0
        self._win = np.zeros(self._window_samples, dtype=np.float32)
        self.ids: list[int] = []
        self.pcec = _PcecState(model) if model.pcec_rung is not None else None
        self.total_samples = 0
        self.inference_seconds = 0.0
        self._cached_partial = ""

    @property
    def pcm(self) -> np.ndarray:
        """Zero-copy view of pending float32 PCM samples."""
        return self._pcm_buf[self._pcm_head : self._pcm_tail]

    def append_pcm(self, pcm_bytes: bytes) -> bool:
        """Append 16 kHz 16-bit mono PCM bytes; return True if a window is ready."""
        if not pcm_bytes:
            return (self._pcm_tail - self._pcm_head) >= self._window_samples

        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        samples *= self._INT16_SCALE
        n_samples = len(samples)

        if (
            self.max_audio_samples > 0
            and self.total_samples + n_samples > self.max_audio_samples
        ):
            raise MaxAudioDurationError(
                f"Utterance exceeds maximum duration of {self.max_audio_seconds:g}s"
            )

        if self._pcm_tail + n_samples > len(self._pcm_buf):
            pending = self._pcm_tail - self._pcm_head
            if pending > 0 and self._pcm_head > 0:
                self._pcm_buf[:pending] = self._pcm_buf[self._pcm_head : self._pcm_tail]
            self._pcm_head = 0
            self._pcm_tail = pending
            if self._pcm_tail + n_samples > len(self._pcm_buf):
                new_cap = max(len(self._pcm_buf) * 2, self._pcm_tail + n_samples)
                new_buf = np.empty(new_cap, dtype=np.float32)
                if pending > 0:
                    new_buf[:pending] = self._pcm_buf[:pending]
                self._pcm_buf = new_buf

        self._pcm_buf[self._pcm_tail : self._pcm_tail + n_samples] = samples
        self._pcm_tail += n_samples
        self.total_samples += n_samples
        return (self._pcm_tail - self._pcm_head) >= self._window_samples

    def step_pending(self) -> str:
        """Run all complete ONNX windows currently buffered and return partial text."""
        stepped = False
        while (self._pcm_tail - self._pcm_head) >= self._window_samples:
            self._step()
            stepped = True

        if stepped:
            self._cached_partial = self.partial_text()
        return self._cached_partial

    def feed_pcm(self, pcm_bytes: bytes) -> str:
        """Feed 16 kHz 16-bit mono PCM bytes and return the current partial transcript."""
        if self.append_pcm(pcm_bytes):
            return self.step_pending()
        return self._cached_partial

    def finish(self) -> str:
        """Flush remaining audio frames and PCEC tail, returning final transcript."""
        t0 = time.perf_counter()
        while (self._pcm_tail - self._pcm_head) > 0:
            if (self._pcm_tail - self._pcm_head) // self.spf == 0:
                self._pcm_head = 0
                self._pcm_tail = 0
                break
            self._step()

        if self.pcec is not None:
            self.pcec.flush()
            self.pcec.drain()
            text = self.pcec.render(decode_tail=True)
        else:
            text = self._acoustic_text()

        flush_ms = (time.perf_counter() - t0) * 1000.0
        total_inf = self.inference_seconds + (flush_ms / 1000.0)
        audio_s = self.total_samples / SAMPLE_RATE
        rtfx = (audio_s / total_inf) if total_inf > 0 else 0.0
        _LOGGER.debug(
            "Finished utterance: audio=%.2fs, inference=%.3fs, RTFx=%.1fx, post_stop_flush=%.1fms",
            audio_s,
            total_inf,
            rtfx,
            flush_ms,
        )
        return text

    def partial_text(self) -> str:
        """Return best available transcript so far (PCEC settled text or acoustic text)."""
        if self.pcec is not None:
            pcec_text = self.pcec.render(decode_tail=False)
            if pcec_text:
                return pcec_text
        return self._acoustic_text()

    def _step(self) -> None:
        t0 = time.perf_counter()
        window_samples = self._window_samples
        commit_frames = int(self.tier["commit"])
        pending = self._pcm_tail - self._pcm_head

        n_copy = min(pending, window_samples)
        if n_copy > 0:
            self._win[:n_copy] = self._pcm_buf[self._pcm_head : self._pcm_head + n_copy]
        if n_copy < window_samples:
            self._win[n_copy:] = 0.0

        outs = self.model.run_stream(self._win, self.filter_cache, self.attn_cache)
        self.filter_cache, self.attn_cache = outs[1], outs[2]

        valid = min(commit_frames, pending // self.spf)
        if valid > 0:
            lp = outs[0][0, :valid]
            frame_ids = lp.argmax(-1).tolist()
            self.ids.extend(frame_ids)
            if self.pcec is not None and self.tier["n_out"] > 3:
                hidden = outs[3][0, :valid]
                self.pcec.pool(frame_ids, hidden, self.model.blank)
                self.pcec.drain()

        commit_samples = commit_frames * self.spf
        if pending > commit_samples:
            self._pcm_head += commit_samples
        else:
            self._pcm_head = 0
            self._pcm_tail = 0

        self.inference_seconds += time.perf_counter() - t0

    def _acoustic_text(self) -> str:
        out: list[str] = []
        prev = -1
        vocab = self.model.vocab
        blank = self.model.blank
        for idx in self.ids:
            if idx != prev and idx != blank and idx < len(vocab):
                out.append(vocab[idx])
            prev = idx
        return " ".join("".join(out).split())
