#!/usr/bin/env bash
# Build the browser receiver from a pinned nrwave source tree in temporary storage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
revision=68d3b533c653906fca58b8353e505f27dad5e092
stage=$(mktemp -d)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$stage"' EXIT
if [[ $# -eq 1 ]]; then
    repo=$1
else
    git clone --quiet --filter=blob:none --no-checkout https://github.com/HeroesLament/newmodem.git "$stage/repo"
    repo=$stage/repo
fi
mkdir "$stage/newmodem"
git -C "$repo" archive "$revision" Cargo.toml Cargo.lock src | tar -xf - -C "$stage/newmodem"
cp -R "$here" "$stage/decoder"
cd "$stage/decoder"
export RUSTFLAGS="--remap-path-prefix=$stage=/build --remap-path-prefix=$HOME=/builder"
cargo build --offline --locked --release --lib --target wasm32-unknown-unknown
install -m 644 target/wasm32-unknown-unknown/release/c5nr.wasm "$here/../nr-c5.wasm"
