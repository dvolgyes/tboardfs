#!/usr/bin/env bash
# Usage: scripts/bump_version.sh [VERSION]
# Sets the Python package and the Rust crate to VERSION, commits the change, and tags it.
# Without VERSION, it increments the last number of the current version.
set -euo pipefail

if [[ $# -gt 1 ]]; then
	printf 'Usage: %s [VERSION]\n' "$0" >&2
	exit 2
fi
root=$(realpath "$(dirname "$0")/..")
cd "$root"

fail() {
	printf '%s: %s\n' "$0" "$1" >&2
	exit 1
}

if ! git diff --quiet || ! git diff --cached --quiet; then
	fail "commit or stash the changes to tracked files first"
fi

number='(0|[1-9][0-9]*)'
current=$(uv version --short)
[[ $current =~ ^$number\.$number\.$number$ ]] || fail "the current version $current is not X.Y.Z"
new=${1:-${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.$((BASH_REMATCH[3] + 1))}
[[ $new =~ ^$number\.$number\.$number$ ]] || fail "$new is not a version of the form X.Y.Z"
if [[ $new == "$current" || $(printf '%s\n' "$current" "$new" | sort -V | tail -n 1) != "$new" ]]; then
	fail "$new is not newer than $current"
fi
if git rev-parse -q --verify "refs/tags/$new" >/dev/null; then
	fail "the tag $new exists"
fi

uv version --no-sync --quiet "$new"
sed -i "0,/^version = \".*\"$/s//version = \"$new\"/" rust/Cargo.toml
cargo update --workspace --offline --quiet --manifest-path rust/Cargo.toml
cargo update --offline --quiet --manifest-path rust/fuzz/Cargo.toml tboardfs-rust
[[ $(uv version --short) == "$new" ]] || fail "pyproject.toml does not have version $new"
[[ $(cargo pkgid --offline --manifest-path rust/Cargo.toml) == *"@$new" ]] ||
	fail "rust/Cargo.toml does not have version $new"

git add pyproject.toml uv.lock rust/Cargo.toml rust/Cargo.lock rust/fuzz/Cargo.lock
git commit --quiet -m "Release $new"
git tag -a "$new" -m "tboardfs $new"
printf 'Push the commit and the tag to release %s:\n  git push origin HEAD %s\n' "$new" "$new" >&2
printf '%s\n' "$new"
