#!/usr/bin/env bash
# Fetches the pinned Kusuriya EXL3-INT8 (3.25bpw, 39.88 GiB) checkpoint for Mistral 5 Nano 95B-A7B
# and verifies every file's SHA-256 against config/kusuriya-3.25bpw.sha256.
#
# Usage:
#   ./fetch.sh [MODELS_DIR]
#
# Defaults:
#   MODELS_DIR  $HOME/models  (creates $MODELS_DIR/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8)
#   HF_TOKEN    Optional Hugging Face token (sent only to huggingface.co via curl stdin, never argv)
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
manifest="$here/config/kusuriya-3.25bpw.sha256"
repo="kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8"
rev="791d8242d4a87ee782be21033d3b712e08f8886c"
subdir="NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8"

usage() {
  echo "usage: ./fetch.sh [MODELS_DIR]" >&2
}

die() {
  echo "fetch.sh: $*" >&2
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

for tool in curl sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || die "needs $tool (Ubuntu: sudo apt update && sudo apt install -y curl coreutils)"
done
[ -f "$manifest" ] || die "missing checksum manifest: $manifest"

models_root=${1:-"$HOME/models"}
mkdir -p "$models_root"
models_root=$(cd "$models_root" && pwd -P)
dest_dir="$models_root/$subdir"
mkdir -p "$dest_dir"

manifest_hash=$(sha256sum "$manifest" | cut -d' ' -f1)
stamp="$dest_dir.verified"
want_stamp="$repo@$rev $manifest_hash"

all_files_present() {
  local sum file
  while read -r sum file; do
    [ -z "$sum" ] && continue
    [[ "$sum" == \#* ]] && continue
    [ -s "$dest_dir/$file" ] || return 1
  done < "$manifest"
  return 0
}

if [ "$(cat "$stamp" 2>/dev/null || true)" = "$want_stamp" ] && all_files_present; then
  echo "fetch.sh: $repo @ ${rev:0:12}: already verified in $dest_dir"
  exit 0
fi

rm -f "$stamp"

download() {
  local url=$1 out=$2
  local args=(-fL --show-error --connect-timeout 30 --retry 3 --retry-delay 5 -C - -o "$out" "$url")
  if [ -t 2 ]; then
    args=(--progress-bar "${args[@]}")
  else
    args=(-s "${args[@]}")
  fi
  if [ -n "${HF_TOKEN:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -K - "${args[@]}"
  else
    curl "${args[@]}"
  fi
}

file_count=0
while read -r sum file; do
  [ -z "$sum" ] && continue
  [[ "$sum" == \#* ]] && continue
  file_count=$((file_count + 1))
  dest="$dest_dir/$file"
  if [ -f "$dest" ]; then
    got=$(sha256sum "$dest" | cut -d' ' -f1)
    if [ "$got" = "$sum" ]; then
      echo "fetch.sh: ok (cached) $file"
      continue
    fi
    die "$dest has sha256 $got, expected $sum: move or remove it and rerun"
  fi

  mkdir -p "$(dirname "$dest")"
  url="https://huggingface.co/$repo/resolve/$rev/$file"
  echo "fetch.sh: downloading $repo/$file"
  ok=0
  for try in 1 2 3 4 5 6; do
    if download "$url" "$dest.part"; then
      ok=1
      break
    fi
    echo "fetch.sh: attempt $try for $file interrupted; resuming..." >&2
    sleep 5
  done
  [ "$ok" = "1" ] && [ -f "$dest.part" ] || die "download of $file failed (rerun to resume; set HF_TOKEN if needed)"
  got=$(sha256sum "$dest.part" | cut -d' ' -f1)
  if [ "$got" != "$sum" ]; then
    rm -f "$dest.part"
    die "sha256 mismatch for $file: got $got, expected $sum"
  fi
  mv "$dest.part" "$dest"
  echo "fetch.sh: verified $file"
done < "$manifest"

printf '%s\n' "$want_stamp" > "$stamp"
echo "fetch.sh: $repo @ ${rev:0:12}: $file_count files verified in $dest_dir"
echo "fetch.sh: next: ./setup.sh (or ./run.sh start)"
