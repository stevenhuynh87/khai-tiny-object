#!/usr/bin/env bash
set -euo pipefail

destination="${1:-data/VisDrone2019-DET}"
mode="${2:-}"
if [[ $# -gt 2 || ( -n "$mode" && "$mode" != "--verify-only" ) ]]; then
  echo "Usage: bash scripts/download_visdrone.sh [dataset-root] [--verify-only]" >&2
  exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
manifest="$script_dir/../docs/visdrone_archives.sha256"
if [[ ! -f "$manifest" ]]; then
  echo "Missing pinned SHA-256 manifest: $manifest" >&2
  exit 1
fi
if [[ "$mode" != "--verify-only" ]]; then
  mkdir -p "$destination/downloads"
fi
destination="$(cd "$destination" && pwd)"
downloads="$destination/downloads"

expected_hash() {
  local value
  value="$(awk -v name="$1" '{sub(/\r$/, "", $2)} $2 == name {print $1}' "$manifest")"
  if [[ ! "$value" =~ ^[0-9a-f]{64}$ ]]; then
    echo "Missing, duplicate or invalid pinned SHA-256 for $1" >&2
    return 1
  fi
  printf '%s\n' "$value"
}

verify_archive() {
  python - "$1" "$2" <<'PYCODE'
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = sys.argv[2]
if not path.is_file():
    sys.exit(f"Missing archive: {path}")
with path.open("rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if actual != expected:
    sys.exit(f"SHA-256 MISMATCH: {path.name}\nExpected: {expected}\nActual:   {actual}")
print(f"SHA-256 OK: {path.name} {actual}")
PYCODE
}

ensure_archive() {
  local split="$1" drive_id="$2" expected="$3"
  local archive="$downloads/VisDrone2019-DET-$split.zip"
  local partial="$archive.part"
  if [[ -e "$archive" || "$mode" == "--verify-only" ]]; then
    verify_archive "$archive" "$expected"
    return
  fi
  if [[ -e "$partial" || -L "$partial" ]]; then
    echo "Existing partial file preserved: $partial" >&2
    return 1
  fi
  if ! python -m gdown "$drive_id" -O "$partial"; then
    if [[ "$split" != "train" ]]; then
      echo "Validation download failed. Inspect any .part file before retry." >&2
      return 1
    fi
    # Use a different temporary filename; preserve any partial Drive download.
    partial="$archive.mirror.part"
    if [[ -e "$partial" || -L "$partial" ]]; then
      echo "Existing mirror partial file preserved: $partial" >&2
      return 1
    fi
    echo "WARNING: Google Drive failed; using Ultralytics train mirror." >&2
    echo "Pinned hash is locally observed, not an official VisDrone checksum." >&2
    curl --fail --location --retry 2 --retry-delay 3 \
      "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip" \
      --output "$partial"
  fi
  verify_archive "$partial" "$expected"
  mv "$partial" "$archive"
}

train_hash="$(expected_hash VisDrone2019-DET-train.zip)"
val_hash="$(expected_hash VisDrone2019-DET-val.zip)"
ensure_archive train 1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn "$train_hash"
ensure_archive val 1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59 "$val_hash"
if [[ "$mode" == "--verify-only" ]]; then
  echo "Both local archives match the pinned project checksums. No extraction."
  exit 0
fi

for split in train val; do
  split_dir="$destination/VisDrone2019-DET-$split"
  if [[ ! -d "$split_dir/images" || ! -d "$split_dir/annotations" ]]; then
    if [[ -e "$split_dir" || -L "$split_dir" ]]; then
      echo "Incomplete extraction exists; inspect manually: $split_dir" >&2
      exit 1
    fi
    python -m zipfile -e "$downloads/VisDrone2019-DET-$split.zip" "$destination"
  fi
  if [[ ! -d "$split_dir/images" || ! -d "$split_dir/annotations" ]]; then
    echo "Expected images/ and annotations/ under $split_dir" >&2
    exit 1
  fi
done

echo "VisDrone2019-DET train and val are ready under $destination"
