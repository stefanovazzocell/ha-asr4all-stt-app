# Changelog

## 0.1.1

- Enforced fail-closed SHA-256 verification on all downloaded model artifacts and pinned `metadata.json` digests per model revision.
- Pinned Docker Python dependencies (`constraints.txt`) and GitHub Actions workflow steps to commit SHAs.
- Added `metadata.json` schema validation, protobuf varint length guard, and cleaned up YAML schema definitions.
- Optimized streaming audio buffering with a preallocated rolling PCM buffer, reused window/PCEC arrays, event-loop-only chunk buffering until a full window is ready, and a single per-session idle-watchdog task.

## 0.1.0

- Initial release with `asr4all-s`, `asr4all-m`, and `asr4all-l` ONNX streaming support over the Wyoming protocol.
- Supports partial (`transcript-chunk`) and final (`transcript`) outputs, PCEC punctuation/capitalization, and automatic Supervisor discovery.
