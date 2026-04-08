#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-output_files}"
PATTERN="${PATTERN:-poi_tracks_2026*}"
FRAME_NAME="${FRAME_NAME:-frame_0060.png}"
FPS="${FPS:-4}"
OUT_MP4="${OUT_MP4:-}"
STACKED_GLOB="${STACKED_GLOB:-moon_stack_uv*.png}"
MODE="${1:-tracks}"
if [[ "$MODE" != "tracks" && "$MODE" != "stacked" ]]; then
  echo "Usage: $0 [tracks|stacked]" >&2
  exit 2
fi
shopt -s nullglob

tmp_seq="$(mktemp -d "${TMPDIR:-/tmp}/poi_movie_seq.XXXXXX")"
cleanup() {
  rm -rf "$tmp_seq"
}
trap cleanup EXIT

idx=1
if [[ "$MODE" == "stacked" ]]; then
  OUT_MP4="${OUT_MP4:-${ROOT_DIR}/moon_stack_uv_timelapse.mp4}"
  for src in "$ROOT_DIR"/$STACKED_GLOB; do
    [[ -f "$src" ]] || continue
    cp "$src" "$tmp_seq/$(printf '%05d' "$idx").png"
    idx=$((idx + 1))
  done
else
  OUT_MP4="${OUT_MP4:-${ROOT_DIR}/poi_frame0060_timelapse.mp4}"
  for d in "$ROOT_DIR"/$PATTERN; do
    [[ -d "$d" ]] || continue
    src="${d}/${FRAME_NAME}"
    if [[ -f "$src" ]]; then
      cp "$src" "$tmp_seq/$(printf '%05d' "$idx").png"
      idx=$((idx + 1))
    fi
  done
fi
shopt -u nullglob

if [[ $idx -eq 1 ]]; then
  if [[ "$MODE" == "stacked" ]]; then
    echo "No stacked frames found in ${ROOT_DIR}/${STACKED_GLOB}" >&2
  else
    echo "No '${FRAME_NAME}' frames found in ${ROOT_DIR}/${PATTERN}" >&2
  fi
  exit 1
fi

mkdir -p "$(dirname "$OUT_MP4")"

ffmpeg -y \
  -framerate "$FPS" \
  -i "$tmp_seq/%05d.png" \
  -c:v libx264 \
  -pix_fmt yuv420p \
  "$OUT_MP4"

echo "Wrote: $OUT_MP4"
