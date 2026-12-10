#!/usr/bin/env bash
set -euo pipefail

destination="${1:-data/VisDrone2019-DET}"
destination="$(mkdir -p "$destination" && cd "$destination" && pwd)"

train_dir="$destination/VisDrone2019-DET-train"
val_dir="$destination/VisDrone2019-DET-val"
downloads="$destination/downloads"
mkdir -p "$downloads"

if [[ ! -d "$train_dir/images" || ! -d "$train_dir/annotations" ]]; then
  train_zip="$downloads/VisDrone2019-DET-train.zip"
  if [[ ! -s "$train_zip" ]]; then
    train_partial="$train_zip.part"
    if [[ -e "$train_partial" ]]; then
      echo "Partial train download already exists: $train_partial" >&2
      exit 1
    fi
    if python -m gdown 1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn -O "$train_partial"; then
      mv "$train_partial" "$train_zip"
    else
      rm -f "$train_partial"
      if ! command -v curl >/dev/null 2>&1; then
        echo "Google Drive failed and curl is unavailable for the mirror fallback." >&2
        exit 1
      fi
      curl --fail --location --retry 2 --retry-delay 3 \
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip" \
        --output "$train_partial"
      mv "$train_partial" "$train_zip"
    fi
  fi
  python -m zipfile -e "$train_zip" "$destination"
fi

if [[ ! -d "$val_dir/images" || ! -d "$val_dir/annotations" ]]; then
  val_zip="$downloads/VisDrone2019-DET-val.zip"
  if [[ ! -s "$val_zip" ]]; then
    python -m gdown 1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59 -O "$val_zip"
  fi
  python -m zipfile -e "$val_zip" "$destination"
fi

for split_dir in "$train_dir" "$val_dir"; do
  if [[ ! -d "$split_dir/images" || ! -d "$split_dir/annotations" ]]; then
    echo "Expected images/ and annotations/ under $split_dir after extraction." >&2
    exit 1
  fi
done

echo "VisDrone2019-DET train and val are ready under $destination"
