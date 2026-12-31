#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yaml' -o -name '*.yml' \) -print | grep .; then
    exit 1
fi
export CARGO_TARGET_DIR="$PWD/target"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
cargo fmt --all --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo build --release --locked
cargo test --release --locked
clang -O3 -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
uv run --no-project --with scipy python benchmarks/check.py > target/results.json
mv target/results.json benchmarks/results.json
