FROM rust:1.91.0-slim-bookworm

# Install system deps
RUN apt-get update && apt-get install -y \
    pkg-config libssl-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

# Add wasm target
RUN rustup target add wasm32-unknown-unknown

# Pre-cache Stylus crate registry + source downloads
COPY warmup/ /tmp/warmup/
RUN cd /tmp/warmup && cargo fetch && rm -rf /tmp/warmup

WORKDIR /workspace
