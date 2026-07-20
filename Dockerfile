# syntax=docker/dockerfile:1.7

FROM rust:1.97.1-bookworm AS rust-toolchain


FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS research-base

ARG VALGRIND_VERSION=3.27.1

COPY --from=rust-toolchain /usr/local/cargo /usr/local/cargo
COPY --from=rust-toolchain /usr/local/rustup /usr/local/rustup

ENV PATH=/workspace/.venv/bin:/usr/local/cargo/bin:/usr/local/bin:$PATH \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PJSK_VIEWER_HOST=0.0.0.0 \
    PJSK_VIEWER_PORT=8810 \
    PJSK_VIEWER_DATA_ROOT=/workspace/data \
    PJSK_VIEWER_NATIVE_RENDERER=/workspace/native-renderer/target/perf/pjsk-mysekai-raster \
    LIBGL_ALWAYS_SOFTWARE=1 \
    MESA_LOADER_DRIVER_OVERRIDE=llvmpipe \
    GALLIUM_DRIVER=llvmpipe

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        bzip2 \
        ca-certificates \
        clang \
        curl \
        git \
        jq \
        libc6-dbg \
        libegl1-mesa-dev \
        libgl1-mesa-dri \
        libglx-mesa0 \
        libosmesa6-dev \
        linux-perf \
        lld \
        llvm \
        mesa-utils \
        mesa-vulkan-drivers \
        numactl \
        pkg-config \
        procps \
        time \
        vulkan-tools \
    && curl -fsSL "https://sourceware.org/pub/valgrind/valgrind-${VALGRIND_VERSION}.tar.bz2" \
        | tar -xj -C /tmp \
    && cd "/tmp/valgrind-${VALGRIND_VERSION}" \
    && ./configure --prefix=/usr/local \
    && make -j"$(nproc)" \
    && make install \
    && rm -rf "/tmp/valgrind-${VALGRIND_VERSION}" /var/lib/apt/lists/*
RUN rustup component add clippy rustfmt


FROM research-base AS native-build

WORKDIR /workspace/native-renderer
COPY native-renderer/Cargo.toml native-renderer/Cargo.lock native-renderer/rust-toolchain.toml ./
COPY native-renderer/src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/workspace/native-renderer/target \
    cargo test --locked --profile perf \
    && cargo build --locked --profile perf \
    && cp target/perf/pjsk-mysekai-raster /tmp/pjsk-mysekai-raster


FROM research-base AS research

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
COPY viewer ./viewer
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

COPY app.py config.example.yaml LICENSE ./
COPY tools ./tools
COPY native-renderer/Cargo.toml native-renderer/Cargo.lock native-renderer/rust-toolchain.toml ./native-renderer/
COPY native-renderer/src ./native-renderer/src
COPY --from=native-build \
    /tmp/pjsk-mysekai-raster \
    /workspace/native-renderer/target/perf/pjsk-mysekai-raster

EXPOSE 8810
VOLUME ["/workspace/data"]

CMD ["python", "app.py"]
