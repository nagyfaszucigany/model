#!/usr/bin/env bash
# Install the pinned local toolchain (Zig + Futhark) used by this repository.
#
# Versions are pinned on purpose -- do not resolve "latest" at install time:
#   * Zig 0.14.1      -- build.zig / both Modal images require it; the tarball
#                        SHA-256 below matches scripts/modal_status_bench.py.
#   * Futhark 0.26.4  -- the version modal_status_bench.py builds into its
#                        image (SHA-256 below also matches that file).
#   * Futhark 0.30.1  -- required only for the dense-dialogue bridge
#                        (scripts/dense_build.py); pass
#                        FUTHARK_VERSION=0.30.1 for that path.
#
# Usage:
#   bash scripts/install_toolchain.sh
#   FUTHARK_VERSION=0.30.1 bash scripts/install_toolchain.sh
#
# Environment:
#   TOOLCHAIN_ROOT  where the extracted toolchains live
#                   (default: $HOME/.local/toolchains)
#   PREFIX          directory whose bin/ receives `zig`/`futhark` symlinks
#                   (default: $HOME/.local)
#   FUTHARK_SHA256  checksum for a non-default Futhark version (optional;
#                   a warning is printed when it is not supplied)
set -euo pipefail

ZIG_VERSION="0.14.1"
ZIG_SHA256="24aeeec8af16c381934a6cd7d95c807a8cb2cf7df9fa40d359aa884195c4716c"
ZIG_TARBALL="zig-x86_64-linux-0.14.1.tar.xz"

FUTHARK_VERSION="${FUTHARK_VERSION:-0.26.4}"
FUTHARK_VERSION="${FUTHARK_VERSION#v}"
FUTHARK_SHA256="${FUTHARK_SHA256:-}"
if [ "$FUTHARK_VERSION" = "0.26.4" ] && [ -z "$FUTHARK_SHA256" ]; then
  FUTHARK_SHA256="bd07eba4c8f2b39ed7b494bf880a3fc5fe46254cd0cabd8ca1a63e5cf240f300"
fi

TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-$HOME/.local/toolchains}"
PREFIX="${PREFIX:-$HOME/.local}"
ZIG_DIR="$TOOLCHAIN_ROOT/$ZIG_TARBALL"
ZIG_DIR="${ZIG_DIR%.tar.xz}"
FUTHARK_DIR="$TOOLCHAIN_ROOT/futhark-$FUTHARK_VERSION"

mkdir -p "$TOOLCHAIN_ROOT" "$PREFIX/bin"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

if [ -x "$ZIG_DIR/zig" ] && [ "$("$ZIG_DIR/zig" version)" = "$ZIG_VERSION" ]; then
  printf 'Zig %s already present: %s\n' "$ZIG_VERSION" "$ZIG_DIR/zig"
else
  printf 'Downloading Zig %s...\n' "$ZIG_VERSION"
  curl -fsSL "https://ziglang.org/download/$ZIG_VERSION/$ZIG_TARBALL" -o "$WORK_DIR/$ZIG_TARBALL"
  printf '%s  %s\n' "$ZIG_SHA256" "$WORK_DIR/$ZIG_TARBALL" | sha256sum -c -
  tar -xJf "$WORK_DIR/$ZIG_TARBALL" -C "$TOOLCHAIN_ROOT"
fi

if [ -x "$FUTHARK_DIR/bin/futhark" ] && "$FUTHARK_DIR/bin/futhark" --version 2>/dev/null | grep -qF "$FUTHARK_VERSION"; then
  printf 'Futhark %s already present: %s\n' "$FUTHARK_VERSION" "$FUTHARK_DIR/bin/futhark"
else
  FUTHARK_TARBALL="futhark-$FUTHARK_VERSION-linux-x86_64.tar.xz"
  printf 'Downloading Futhark %s...\n' "$FUTHARK_VERSION"
  curl -fsSL "https://github.com/diku-dk/futhark/releases/download/v$FUTHARK_VERSION/$FUTHARK_TARBALL" \
    -o "$WORK_DIR/$FUTHARK_TARBALL"
  if [ -n "$FUTHARK_SHA256" ]; then
    printf '%s  %s\n' "$FUTHARK_SHA256" "$WORK_DIR/$FUTHARK_TARBALL" | sha256sum -c -
  else
    printf 'WARNING: no FUTHARK_SHA256 supplied for %s; skipping checksum.\n' "$FUTHARK_TARBALL" >&2
  fi
  mkdir -p "$FUTHARK_DIR"
  tar -xJf "$WORK_DIR/$FUTHARK_TARBALL" -C "$FUTHARK_DIR" --strip-components=1
fi

ln -sfn "$ZIG_DIR/zig" "$PREFIX/bin/zig"
ln -sfn "$FUTHARK_DIR/bin/futhark" "$PREFIX/bin/futhark"

printf 'zig:     %s\n' "$("$PREFIX/bin/zig" version)"
printf 'futhark: %s\n' "$("$PREFIX/bin/futhark" --version)"
printf 'Installed into %s. Make sure it is on PATH, e.g.:\n  export PATH="%s/bin:$PATH"\n' "$PREFIX" "$PREFIX"
