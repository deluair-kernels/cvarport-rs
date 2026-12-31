#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yaml' -o -name '*.yml' \) -print | grep .; then
    exit 1
fi
if git ls-files -ci --exclude-standard | grep .; then
    echo "Remove tracked ignored files from the index." >&2
    exit 1
fi
for path in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md x.DONE target/x __pycache__/x x.log x.dta; do
    git check-ignore --no-index -q "$path"
done
export CARGO_TARGET_DIR="$PWD/target"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
    arm64|aarch64) cpu=-mcpu=native ;;
    *) cpu=-march=native ;;
esac
export BENCH_CFLAGS="-O3 $cpu"
cargo fmt --all --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo build --release --locked
cargo test --release --locked
clang -O3 "$cpu" -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
python="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python" && -z "${PYTHON:-}" ]]; then python=python3; fi
"$python" benchmarks/check.py "$@"
