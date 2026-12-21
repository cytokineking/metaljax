#!/usr/bin/env bash
# Build THE release wheel and verify it.
#
#   scripts/build_native_wheel.sh [--dylib <path>] [--mlx-dir <path>] [--out <dir>]
#
# Since the Stage-1 retirement (0.11.6) the repository IS native-only, so
# this is a thin wrapper around `uv build`: the three things it used to work
# around are gone.  For the record, they were --
#
#   1. a STAGED source tree, because `packages = ["src/metaljax", ...]`
#      swept in the whole Stage 1 engine and hatchling's file selection is
#      static config a build hook cannot subtract from;
#   2. a GENERATED minimal `src/metaljax/__init__.py`, because the real one
#      imported the interpreter and the entire ops tree at package import;
#   3. stripping `mlx` from the staged dependency list.
#
# All three are now simply true of the tree: `src/metaljax/` is
# `__init__.py` (version only) plus `lib/`, and pyproject declares no mlx.
#
# What ships:
#   jax_plugins/metal/__init__.py   the loader
#   metaljax/__init__.py            __version__ only
#   metaljax/lib/libmetal_pjrt_native.dylib
#   metaljax/lib/mlx/lib/{libmlx_metaljax,libjaccl_metaljax}.dylib,
#                       mlx.metallib, ../VENDOR_STAMP
#
# The dylib is COPIED FROM THE GATED BINARY by default (release rule 1:
# every number in a release table comes from the release binary), not
# rebuilt by bazel.  Non-@loader_path/mlx/lib LC_RPATH entries are stripped
# and the staged copy is ad-hoc signed before packing so the wheel is
# relocatable and reproducible.  hatch_build.py asserts __version__ == the
# pyproject version before building anything; the checks after the build are
# here: no Stage 1 module may reappear, the wheel must carry the sanitized &
# signed staged binary bit for bit, its LC_RPATH must be only
# @loader_path/mlx/lib, and codesign --verify must pass.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DYLIB="${METALJAX_NATIVE_DYLIB:-}"
MLXDIR="${METALJAX_VENDORED_MLX:-$ROOT/src/metaljax/lib/mlx}"
OUT="$ROOT/dist"

while [ $# -gt 0 ]; do
  case "$1" in
    --dylib) DYLIB=$2; shift ;;
    --mlx-dir) MLXDIR=$2; shift ;;
    --out) OUT=$2; shift ;;
    *) echo "usage: $0 [--dylib <path>] [--mlx-dir <path>] [--out <dir>]" >&2; exit 2 ;;
  esac
  shift
done
# Default to the built plugin dylib when --dylib / METALJAX_NATIVE_DYLIB are unset.
[ -n "$DYLIB" ] || DYLIB="$ROOT/plugin-native/bazel-bin/metal/libmetal_pjrt_native.dylib"

[ -e "$DYLIB" ] || { echo "no plugin dylib at $DYLIB" >&2; exit 2; }
[ -e "$MLXDIR/VENDOR_STAMP" ] || { echo "no vendored MLX at $MLXDIR (set --mlx-dir or METALJAX_VENDORED_MLX, or run scripts/vendor_mlx.sh)" >&2; exit 2; }
MLXDIR="$(cd "$MLXDIR" && pwd)"

list_rpaths() {
  otool -l "$1" | awk '
    $1 == "cmd" && $2 == "LC_RPATH" { in_rpath = 1; next }
    in_rpath && $1 == "path" {
      sub(/^[[:space:]]*path /, "")
      sub(/ \(offset [0-9]+\)$/, "")
      print
      in_rpath = 0
    }
  '
}

VERSION=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/src/metaljax/__init__.py" | head -1)
echo "building wheel: version $VERSION, plugin $(basename "$DYLIB")"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

STAGED_DYLIB="$WORK/libmetal_pjrt_native.dylib"
cp "$DYLIB" "$STAGED_DYLIB"
chmod 755 "$STAGED_DYLIB"

echo "--- sanitizing rpaths and signing staged dylib"
while IFS= read -r rp; do
  [ -n "$rp" ] || continue
  if [ "$rp" != "@loader_path/mlx/lib" ]; then
    echo "removing rpath: $rp"
    install_name_tool -delete_rpath "$rp" "$STAGED_DYLIB"
  fi
done < <(list_rpaths "$STAGED_DYLIB")
STAGED_RPATHS=$(list_rpaths "$STAGED_DYLIB")
if [ "$STAGED_RPATHS" != "@loader_path/mlx/lib" ]; then
  echo "FAIL: expected only @loader_path/mlx/lib LC_RPATH in staged dylib, got:" >&2
  printf '  %s\n' "${STAGED_RPATHS:-<none>}" >&2
  exit 1
fi
codesign --force --sign - "$STAGED_DYLIB"
codesign --verify --strict --verbose=2 "$STAGED_DYLIB"

OUT_TMP="$WORK/out"
mkdir -p "$OUT_TMP"
( cd "$ROOT" && METALJAX_NATIVE_DYLIB="$STAGED_DYLIB" \
    METALJAX_VENDORED_MLX="$MLXDIR" \
    uv build --wheel --out-dir "$OUT_TMP" )

shopt -s nullglob
WHEELS=("$OUT_TMP"/*.whl)
shopt -u nullglob
[ "${#WHEELS[@]}" -eq 1 ] && [ -f "${WHEELS[0]}" ] || {
  echo "FAIL: expected exactly 1 wheel in $OUT_TMP, found ${#WHEELS[@]}" >&2
  exit 1
}
BUILT_W="${WHEELS[0]}"
WHEEL_NAME="$(basename "$BUILT_W")"

echo "--- wheel contents"
unzip -l "$BUILT_W" | sed -n '1,40p'
echo "--- Stage 1 modules in the wheel (want: none)"
if unzip -l "$BUILT_W" | grep -E "metaljax/(engine|interpreter|tape|msl_scan|qmm|moe|sdpa|dtypes|_ir|compile_options|diagnostics)\.py|metaljax/ops/"; then
  echo "FAIL: Stage 1 modules present"
  exit 1
fi
echo "none -- clean"
echo "--- the dylib in the wheel vs the sanitized & signed staged binary"
VERIFY="$WORK/verify"
mkdir -p "$VERIFY"
unzip -q "$BUILT_W" metaljax/lib/libmetal_pjrt_native.dylib -d "$VERIFY"
PKG_DYLIB="$VERIFY/metaljax/lib/libmetal_pjrt_native.dylib"
A=$(shasum -a 256 "$PKG_DYLIB" | cut -d' ' -f1)
B=$(shasum -a 256 "$STAGED_DYLIB" | cut -d' ' -f1)
echo "wheel  $A"
echo "staged $B"
[ "$A" = "$B" ] || { echo "FAIL: the wheel does not carry the sanitized staged binary" >&2; exit 1; }
echo "identical -- the wheel carries the sanitized & signed staged binary"
echo "--- verifying rpaths and code signature on packaged dylib"
PKG_RPATHS=$(list_rpaths "$PKG_DYLIB")
if [ "$PKG_RPATHS" != "@loader_path/mlx/lib" ]; then
  echo "FAIL: expected only @loader_path/mlx/lib LC_RPATH in packaged dylib, got:" >&2
  printf '  %s\n' "${PKG_RPATHS:-<none>}" >&2
  exit 1
fi
echo "rpath OK: $PKG_RPATHS"
codesign --verify --strict --verbose=2 "$PKG_DYLIB"

mkdir -p "$OUT"
W="$OUT/$WHEEL_NAME"
mv -f "$BUILT_W" "$W"
echo "--- built $W"
echo "size: $(stat -f %z "$W") B  ($(du -h "$W" | cut -f1))"
shasum -a 256 "$W"
