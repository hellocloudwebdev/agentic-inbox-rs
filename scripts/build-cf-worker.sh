#!/usr/bin/env bash
set -euo pipefail

# 1. Build React SPA static assets
(
  cd frontend
  if [ -f package-lock.json ]; then
    npm ci --no-audit --no-fund
  else
    npm install --no-audit --no-fund
  fi
  npm run build
)

# 2. Ensure Rust toolchain + wasm32 target + worker-build 0.9.0
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi

export PATH="$HOME/.cargo/bin:$PATH"
rustup target add wasm32-unknown-unknown

if ! command -v worker-build >/dev/null 2>&1; then
  cargo install worker-build --version 0.9.0 --locked
fi

# 3. Build native Rust WASM Worker
cd cf-worker
worker-build --release
