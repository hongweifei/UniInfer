#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
exec cargo run --manifest-path apps/app/Cargo.toml "$@"
