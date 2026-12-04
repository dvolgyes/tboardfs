#!/usr/bin/env bash
# Usage: scripts/build_wheels.sh [OUTDIR]
# Builds the sdist, the pure Python wheel, and an x86-64 Linux wheel that bundles the static Rust mount.
set -euo pipefail

root=$(realpath "$(dirname "$0")/..")
out=$(realpath -m "${1:-$root/dist}")
target=x86_64-unknown-linux-gnu
platform=manylinux_2_17_x86_64.musllinux_1_2_x86_64
binary=${CARGO_TARGET_DIR:-$root/rust/target}/$target/release/tboardfs-rust

if [[ -e $root/tboardfs/bin ]]; then
	printf '%s: remove %s, or the sdist and the pure wheel contain it\n' "$0" "$root/tboardfs/bin" >&2
	exit 1
fi

version=$(uv version --short --project "$root")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

uv build --out-dir "$out" "$root"

RUSTFLAGS="-Ctarget-feature=+crt-static" \
	cargo build --locked --release --target "$target" --manifest-path "$root/rust/Cargo.toml"
if readelf -lW "$binary" | grep -q 'program interpreter'; then
	printf '%s: %s is dynamically linked\n' "$0" "$binary" >&2
	exit 1
fi

tar -xzf "$out/tboardfs-$version.tar.gz" -C "$work"
install -D -m 755 "$binary" "$work/tboardfs-$version/tboardfs/bin/tboardfs-rust"
uv build --wheel --out-dir "$work/wheel" "$work/tboardfs-$version"
uvx --from wheel==0.48.0 wheel tags --remove --platform-tag "$platform" "$work"/wheel/*.whl >/dev/null
mv "$work"/wheel/*.whl "$out/"
ls -l "$out"/tboardfs-"$version"[.-]*
