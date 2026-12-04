#!/usr/bin/env bash
# Usage: scripts/check_wheels.sh DIST
# Checks the artifacts of scripts/build_wheels.sh: contents, backend choice, and one Rust mount.
set -euo pipefail

if [[ $# -ne 1 ]]; then
	printf 'Usage: %s DIST\n' "$0" >&2
	exit 2
fi
root=$(realpath "$(dirname "$0")/..")
dist=$(realpath "$1")
version=$(uv version --short --project "$root")
sdist=$dist/tboardfs-$version.tar.gz
pure=$dist/tboardfs-$version-py3-none-any.whl
arch=$(uname -m)
platform=$dist/tboardfs-$version-py3-none-manylinux_2_17_$arch.musllinux_1_2_$arch.whl
help='Mount TensorBoard logs as a read-only virtual filesystem.'
work=$(mktemp -d)
mounted=
cleanup() {
	if [[ -n $mounted ]]; then fusermount3 -u "$mounted" || true; fi
	rm -rf "$work"
}
trap cleanup EXIT

fail() {
	printf '%s: %s\n' "$0" "$1" >&2
	exit 1
}

if tar -tzf "$sdist" | grep -q '/tboardfs/bin/'; then fail "the sdist contains tboardfs/bin"; fi
if unzip -Z1 "$pure" | grep -q '^tboardfs/bin/'; then fail "the pure wheel contains tboardfs/bin"; fi
zipinfo "$platform" tboardfs/bin/tboardfs-rust | grep -q '^-rwxr-xr-x' ||
	fail "the platform wheel lacks an executable tboardfs/bin/tboardfs-rust"

for kind in pure platform; do
	uv venv --quiet --python 3.12 "$work/$kind"
done
uv pip install --quiet --python "$work/pure/bin/python" "$pure"
uv pip install --quiet --python "$work/platform/bin/python" "$platform"

expect() {
	local got
	got=$("${@:2}") || fail "${*:2} fails"
	[[ $got == "$1" ]] || fail "${*:2} prints '$got', not '$1'"
}
expect "tboardfs $version (python backend)" "$work/pure/bin/tboardfs" --version
expect "tboardfs $version (rust backend)" "$work/platform/bin/tboardfs" --version
expect "tboardfs $version (python backend)" "$work/platform/bin/tboardfs" --backend python --version
"$work/pure/bin/tboardfs" --help | grep -qF "$help" || fail "the pure wheel does not run the Python mount"
"$work/platform/bin/tboardfs" --backend python --help | grep -qF "$help" ||
	fail "--backend python does not run the Python mount"
if "$work/pure/bin/tboardfs" --backend rust --help >/dev/null 2>&1; then
	fail "--backend rust succeeds without the Rust mount"
fi

mkdir "$work/mnt"
"$work/platform/bin/tboardfs" -q "$root/tests/data/producer-cases" "$work/mnt"
mounted=$work/mnt
catalog=$(find "$work/mnt" -name catalog.json -print -quit)
[[ -n $catalog ]] || fail "the Rust mount shows no catalog.json"
grep -q '"version"' "$catalog" || fail "$catalog has no version field"
fusermount3 -u "$work/mnt"
mounted=
printf 'checked %s\n' "$sdist" "$pure" "$platform"
