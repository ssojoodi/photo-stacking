#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-output_files}"
PATTERN="${PATTERN:-poi_tracks_2026*}"
FRAME_NAME="${FRAME_NAME:-frame_0060.png}"
FRAME_GLOB="${FRAME_GLOB:-frame_*.png}"
FPS="${FPS:-4}"
OUT_MP4="${OUT_MP4:-}"
STACKED_GLOB="${STACKED_GLOB:-moon_stack_uv*.png}"
MODE="${1:-tracks}"

SOURCE_DIR=""
case "$MODE" in
  tracks|stacked)
    OUT_MP4="${OUT_MP4:-${2:-}}"
    ;;
  dir)
    SOURCE_DIR="${2:-}"
    OUT_MP4="${OUT_MP4:-${3:-}}"
    if [[ -z "$SOURCE_DIR" ]]; then
      echo "Usage: $0 [tracks|stacked] [output.mp4]" >&2
      echo "       $0 dir <input_dir> [output.mp4]" >&2
      echo "Examples:" >&2
      echo "  $0 tracks" >&2
      echo "  $0 stacked output_files/my_stacked.mp4" >&2
      echo "  $0 dir output_files/poi_tracks_20260408_1459" >&2
      echo "Optional environment variables:" >&2
      echo "  FPS=8 $0 stacked" >&2
      echo "  ROOT_DIR=output_files STACKED_GLOB='moon_stack_uv*.png' $0 stacked" >&2
      echo "  ROOT_DIR=output_files PATTERN='poi_tracks_2026*' FRAME_NAME=frame_0060.png $0 tracks" >&2
      echo "  FRAME_GLOB='frame_*.png' $0 dir output_files/poi_tracks_20260408_1459" >&2
      echo "  OUT_MP4=output_files/custom.mp4 $0 stacked" >&2
      exit 2
    fi
    ;;
  *)
    echo "Usage: $0 [tracks|stacked] [output.mp4]" >&2
    echo "       $0 dir <input_dir> [output.mp4]" >&2
    echo "Examples:" >&2
    echo "  $0 tracks" >&2
    echo "  $0 stacked output_files/my_stacked.mp4" >&2
    echo "  $0 dir output_files/poi_tracks_20260408_1459" >&2
    echo "Optional environment variables:" >&2
    echo "  FPS=8 $0 stacked" >&2
    echo "  ROOT_DIR=output_files STACKED_GLOB='moon_stack_uv*.png' $0 stacked" >&2
    echo "  ROOT_DIR=output_files PATTERN='poi_tracks_2026*' FRAME_NAME=frame_0060.png $0 tracks" >&2
    echo "  FRAME_GLOB='frame_*.png' $0 dir output_files/poi_tracks_20260408_1459" >&2
    echo "  OUT_MP4=output_files/custom.mp4 $0 stacked" >&2
    exit 2
    ;;
esac

TIMESTAMP="$(date +%Y%m%d_%H%M)"
OUT_MP4="${OUT_MP4:-${ROOT_DIR}/output_${TIMESTAMP}.mp4}"
shopt -s nullglob

tmp_seq="$(mktemp -d "${TMPDIR:-/tmp}/poi_movie_seq.XXXXXX")"
cleanup() {
  rm -rf "$tmp_seq"
}
trap cleanup EXIT

idx=1
if [[ "$MODE" == "stacked" ]]; then
  for src in "$ROOT_DIR"/$STACKED_GLOB; do
    [[ -f "$src" ]] || continue
    cp "$src" "$tmp_seq/$(printf '%05d' "$idx").png"
    idx=$((idx + 1))
  done
elif [[ "$MODE" == "dir" ]]; then
  for src in "$SOURCE_DIR"/$FRAME_GLOB; do
    [[ -f "$src" ]] || continue
    cp "$src" "$tmp_seq/$(printf '%05d' "$idx").png"
    idx=$((idx + 1))
  done
else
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
  elif [[ "$MODE" == "dir" ]]; then
    echo "No frames found in ${SOURCE_DIR}/${FRAME_GLOB}" >&2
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
