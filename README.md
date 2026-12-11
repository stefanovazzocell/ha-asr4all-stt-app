# Home Assistant Add-on: asr4all Speech-to-Text

A custom Home Assistant add-on providing fast, streaming, on-device English speech-to-text powered by [FUTO's `asr4all`][asr4all] ONNX models over the Wyoming Protocol.

## Installation

1. In Home Assistant, go to **Settings → Add-ons → Add-on Store**.
2. Open the **⋮** menu (top right) → **Repositories**.
3. Add `https://github.com/stefanovazzocell/ha-asr4all-stt-app`.
4. Install **asr4all Speech-to-Text** and start it. Home Assistant will automatically discover the Wyoming integration.

## Local Build & Testing

```sh
podman build -t local/ha-asr4all-stt-app asr4all
```

See [asr4all/DOCS.md](asr4all/DOCS.md) for configuration options.

[asr4all]: https://huggingface.co/futo-org/asr4all-s
