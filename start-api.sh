#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if ! command -v cargo >/dev/null 2>&1; then
    printf 'Error: cargo is required to start the Vesper API.\n' >&2
    exit 1
fi

export VESPER_BIND="${VESPER_BIND:-127.0.0.1:8000}"
printf 'Starting Vesper API at http://%s\n' "$VESPER_BIND"

exec cargo run --locked --bin vesper-api
