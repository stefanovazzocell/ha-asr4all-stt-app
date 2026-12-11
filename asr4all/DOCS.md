# Home Assistant App: asr4all Speech-to-Text

Fast, streaming on-device English speech-to-text powered by [FUTO's `asr4all`][asr4all] ONNX models and the [Wyoming Protocol][wyoming].

## Features

- **True streaming inference**: Audio chunks are processed incrementally as you speak rather than buffered until silence.
- **Partial + final transcripts**: Emits Wyoming `transcript-chunk` updates as speech is recognized, followed by the final `transcript` event.
- **Lightweight**: Runs purely on `onnxruntime` and `numpy` (no PyTorch), making it well suited for Raspberry Pi (`aarch64`) and low-power `amd64` hosts.
- **Always offline after initial download**: Missing model files are downloaded once at startup into `/data` and served locally with zero per-request network checks and telemetry disabled.
- **Hardened runtime**: Runs the speech-to-text service as an unprivileged `asr4all` user inside a multi-stage container confined by a custom AppArmor profile. Port `10300/tcp` speaks unauthenticated Wyoming Protocol and should only be exposed on trusted local/LAN networks.

## Configuration

### `model`

- `auto` (default): Selects `asr4all-s` (~28M params) on ARM (`aarch64`) and `asr4all-m` (~56M params) on `amd64`.
- `asr4all-s`: Smallest & fastest (~108 MB weights).
- `asr4all-m`: Balanced (~214 MB weights).
- `asr4all-l`: Highest accuracy (~374 MB weights).

### `streaming_tier`

- `low_latency` (`stream_c16r4`, default)
- `balanced` (`stream_c64r16`)
- `high_accuracy` (`stream_c256r32`)
- Or any explicit exported tier (`stream_c16r4`, `stream_c32r8`, `stream_c64r16`, `stream_c128r24`, `stream_c256r32`, `stream_c512r8`).

### `enable_pcec`

Enables FUTO's lightweight Punctuation, Capitalization, and Error Correction pass (default: `true`).

### `cpu_threads`

Sets ONNX Runtime `intra_op_num_threads` (`0` = automatic).

### `debug_logging`

Logs per-utterance audio duration, inference time, RTFx, and post-stop flush latency.

[asr4all]: https://huggingface.co/futo-org/asr4all-s
[wyoming]: https://github.com/OHF-Voice/wyoming
