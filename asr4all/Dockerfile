ARG BUILD_FROM=ghcr.io/home-assistant/base-debian:trixie-2026.11.1@sha256:a7e1db1748f4b3c2d5c01d680f5f85ab32bfd3a0d320d1a9647e6a74e049ed9e
FROM ${BUILD_FROM} AS builder

WORKDIR /usr/src

RUN \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml constraints.txt ./
COPY wyoming_asr4all ./wyoming_asr4all

RUN \
    python3 -m venv /usr/src/.venv \
    && /usr/src/.venv/bin/pip3 install --no-cache-dir -c constraints.txt . \
    && /usr/src/.venv/bin/pip3 uninstall -y pip setuptools wheel \
    && find /usr/src/.venv -type d -name '__pycache__' -exec rm -rf {} + \
    && find /usr/src/.venv -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete \
    && rm -rf /usr/src/.venv/lib/python*/site-packages/numpy/tests

FROM ${BUILD_FROM}

RUN \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        netcat-traditional \
        python3 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system asr4all \
    && useradd --system --gid asr4all --home-dir /data --no-create-home --shell /usr/sbin/nologin asr4all

COPY --from=builder /usr/src/.venv /usr/src/.venv

ENV PATH="/usr/src/.venv/bin:$PATH"
ENV ORT_DISABLE_TELEMETRY=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /
COPY rootfs /

HEALTHCHECK --start-period=10m --start-interval=5s --interval=30s \
    CMD echo '{ "type": "describe" }' \
        | nc -w 1 localhost 10300 \
        | grep -q "asr4all" \
        || exit 1

LABEL \
    org.opencontainers.image.title="Home Assistant App: asr4all Speech-to-Text" \
    org.opencontainers.image.description="Fast, streaming on-device speech-to-text with FUTO asr4all" \
    org.opencontainers.image.source="https://github.com/stefanovazzocell/ha-asr4all-stt-app" \
    org.opencontainers.image.licenses="MIT"
