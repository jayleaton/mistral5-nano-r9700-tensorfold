#!/usr/bin/env bash
# Clones upstream TensorFold at the pinned commit, applies the 18-patch gfx1201 TP2 series,
# verifies the exact patched tree hash, and builds mistral5-hip-server + all 71 gfx1201 .hsaco kernels.
#
# Usage:
#   ./setup.sh [ENGINE_DIR]
#
# Environment overrides:
#   ENGINE_DIR   Destination checkout (default: $HOME/src/tensorfold-mistral5)
#   ZIG          Explicit path to Zig 0.17.0 binary
#   HIPCC        Explicit path to hipcc (default: /opt/rocm/bin/hipcc)
#   JOBS         Parallel build jobs (default: 12)
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo="https://github.com/ashhart/TensorFold.git"
rev="afc940ec789cfa6236a10f82cd3294696c1c44dd"
base_tree="224e0d80a4247040e5ccb02e0f339bce33474fca"
patched_tree="5161aaf7c28d24f029a4e4402e0b92224e91e520"
want_zig="0.17.0"
arch="gfx1201"
jobs="${JOBS:-12}"

usage() {
  echo "usage: ./setup.sh [ENGINE_DIR]" >&2
}

die() {
  echo "setup.sh: $*" >&2
  exit 1
}

if [ $# -gt 1 ]; then
  usage
  exit 2
fi
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "this is $(uname -s) $(uname -m), not Linux x86_64"
for tool in git bash; do
  command -v "$tool" >/dev/null 2>&1 || die "needs $tool"
done

find_zig() {
  local cand
  for cand in \
    "${ZIG:-}" \
    "$(command -v zig 2>/dev/null || true)" \
    "$HOME/opt/zig-$want_zig/zig" \
    "$HOME/.local/bin/zig" \
    "/usr/local/bin/zig"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if [ "$("$cand" version 2>/dev/null || true)" = "$want_zig" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

zig_bin=$(find_zig || true)
if [ -z "$zig_bin" ]; then
  have_zig=$(command -v zig >/dev/null 2>&1 && zig version || echo "not found")
  cat >&2 <<EOF
setup.sh: needs zig $want_zig (found: $have_zig).
Install Zig $want_zig on Ubuntu x86_64:
  mkdir -p "\$HOME/opt" && curl -fL https://ziglang.org/download/$want_zig/zig-x86_64-linux-$want_zig.tar.xz | tar -xJ -C "\$HOME/opt"
  mv "\$HOME/opt/zig-x86_64-linux-$want_zig" "\$HOME/opt/zig-$want_zig"
  export PATH="\$HOME/opt/zig-$want_zig:\$PATH"
EOF
  exit 1
fi

find_hipcc() {
  local cand
  for cand in \
    "${HIPCC:-}" \
    "/opt/rocm/bin/hipcc" \
    "/opt/rocm/core/bin/hipcc" \
    "$(command -v hipcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    printf '%s\n' "$cand"
    return 0
  done
  return 1
}

hipcc=$(find_hipcc || true)
[ -n "$hipcc" ] || die "no HIP compiler found (checked HIPCC, /opt/rocm/bin/hipcc, /opt/rocm/core/bin/hipcc, PATH): install ROCm HIP SDK or set HIPCC"

engine=${1:-"${ENGINE_DIR:-$HOME/src/tensorfold-mistral5}"}
mkdir -p "$(dirname "$engine")"

fresh=0
if [ ! -e "$engine/.git" ]; then
  echo "setup.sh: cloning $repo -> $engine"
  git clone --filter=blob:none --no-checkout "$repo" "$engine"
  fresh=1
fi
engine=$(cd "$engine" && pwd -P)
g=(git -C "$engine")

if [ "$fresh" != "1" ]; then
  if [ -n "$("${g[@]}" status --porcelain --untracked-files=no)" ]; then
    die "$engine has local changes: commit or discard them first"
  fi
fi

# Skip re-patching if already at the exact pinned patched tree.
cur_tree=$("${g[@]}" rev-parse 'HEAD^{tree}' 2>/dev/null || true)
if [ "$cur_tree" != "$patched_tree" ]; then
  "${g[@]}" cat-file -e "$rev^{commit}" 2>/dev/null || "${g[@]}" fetch --filter=blob:none "$repo" "$rev"
  [ "$("${g[@]}" rev-parse "$rev^{tree}")" = "$base_tree" ] || die "$rev tree does not match pinned $base_tree"
  "${g[@]}" -c advice.detachedHead=false checkout -q --detach "$rev"
  "${g[@]}" am --abort >/dev/null 2>&1 || true
  for p in "$here/engine/patches"/*.patch; do
    "${g[@]}" -c user.name=recipe -c user.email=recipe@localhost am -q --committer-date-is-author-date "$p" ||
      die "$(basename "$p") failed to apply (run: git -C $engine am --abort)"
    echo "setup.sh: applied $(basename "$p")"
  done
  [ "$("${g[@]}" rev-parse 'HEAD^{tree}')" = "$patched_tree" ] ||
    die "patched tree does not match pinned $patched_tree"
else
  echo "setup.sh: $engine already at verified patched tree ${patched_tree:0:12}"
fi

hip_extra=()
if [ ! -d "$(dirname "$hipcc")/../include/hip" ] && [ -d /opt/rocm/include/hip ]; then
  hip_extra+=(-Dhip-include=/opt/rocm/include)
fi

echo "setup.sh: building mistral5-hip-server & mistral5-verify (Zig $want_zig, $arch, -j$jobs)"
(
  cd "$engine"
  "$zig_bin" build compile-mistral5-hip \
    -Dhip=true \
    -Dhipcc="$hipcc" \
    -Dhip-arch="$arch" \
    -Doptimize=ReleaseFast \
    "${hip_extra[@]}" \
    -j"$jobs"
  echo "setup.sh: compiling 71 gfx1201 .hsaco kernel objects..."
  HIPCC="$hipcc" bash zig/kernels/hip/mistral5/build_kernels.sh zig-out/kernels
)

bin="$engine/zig-out/bin/mistral5-hip-server"
kernels_dir="$engine/zig-out/kernels"
[ -x "$bin" ] || die "build left no $bin"
hsaco_count=$(find "$kernels_dir" -maxdepth 1 -name '*.hsaco' | wc -l | tr -d ' ')
[ "$hsaco_count" -ge 71 ] || die "expected 71 .hsaco files in $kernels_dir, found $hsaco_count"

echo "setup.sh: ready -> $bin ($hsaco_count .hsaco objects in $kernels_dir)"
echo "setup.sh: next: ./run.sh start"
