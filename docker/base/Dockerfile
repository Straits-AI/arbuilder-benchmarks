FROM rust:1.91.0-slim-bookworm

# Install system deps
RUN apt-get update && apt-get install -y \
    pkg-config libssl-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

# Add wasm target
RUN rustup target add wasm32-unknown-unknown

# Pre-cache common Stylus dependencies by creating a dummy project
RUN cargo init /tmp/warmup && cd /tmp/warmup && \
    printf '[package]\nname = "warmup"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\nstylus-sdk = "0.10.0"\nalloy-primitives = "1.0.1"\nalloy-sol-types = "1.0.1"\n\n[lib]\ncrate-type = ["lib", "cdylib"]\n' > Cargo.toml && \
    printf '[toolchain]\nchannel = "1.91.0"\ntargets = ["wasm32-unknown-unknown"]\n' > rust-toolchain.toml && \
    printf '[workspace]\n[workspace.networks]\n[contract]\n' > Stylus.toml && \
    cargo check --target wasm32-unknown-unknown 2>/dev/null || true && \
    rm -rf /tmp/warmup

WORKDIR /workspace
