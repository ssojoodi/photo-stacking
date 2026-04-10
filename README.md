# moon-photo-stacking

Stack PNG video frames of the moon into a cleaner composite image.

`stack.py` ranks frames by sharpness, aligns top candidates, rejects weak matches, and combines kept frames with weighted sigma clipping.

## When This Works Well

This pipeline assumes mostly stable moon footage with modest translation and rotation.

It usually works well when:

- the moon stays in frame
- clouds and exposure jumps are limited
- points of interest (POIs) are on sharp, trackable lunar features

It degrades when scene changes are large, POIs are weak, or tracking drifts heavily.

## Requirements

- Python 3.12
- `uv`
- PNG frames from your source video
- `ffmpeg` if you want preview movies

This repo does not include sample input frames. Use `frames_data/` or provide another input directory.

## Input Expectations

- Default frame glob is `frame_*.png` (`--pattern` to override).
- Frames should be from one continuous clip.
- Use one frame size across the full set.

If needed, extract PNG frames with `ffmpeg`:

```bash
mkdir -p frames_data
ffmpeg -i moon_video.mp4 frames_data/frame_%04d.png
```

## Quickstart

Install dependencies:

```bash
uv sync
```

Run a stack:

First define the Points of Interest.

```bash
uv run stack.py \
  --input-dir frames_data \
  --pattern 'frame_*.png' \
  --output-dir output_files \
  --output moon_stack_uv.png \
  --max-candidates 80 \
  --min-keep 16 \
  --debug-csv stack_debug.csv \
  --verbose
```

Optional: produce an upscaled stacked image by first resampling each frame to a larger grid, then stacking:

```bash
uv run stack.py \
  --input-dir frames_data \
  --output-dir output_files \
  --output moon_stack_uv.png \
  --upscale 1.5
```

`--upscale 1.0` keeps native resolution (default). Values above `1.0` increase output size and can recover subpixel detail from multi-frame alignment, but runtime and memory rise roughly with `upscale^2`.

Each run writes timestamped outputs under `output_files/`:

- stacked image: `moon_stack_uv_YYYYMMDD_HHMM.png` (name depends on `--output`)
- debug metrics: `stack_debug_YYYYMMDD_HHMM.csv` (name depends on `--debug-csv`)
- aligned intensity frames: `frame_intensity_YYYYMMDD_HHMM/`
- POI track overlays: `poi_tracks_YYYYMMDD_HHMM/` (only when POIs are provided)

## POIs

You can pass POIs directly:

```bash
uv run stack.py --poi 888,517 --poi 1088,628 --poi 1043,486
```

Or select them interactively:

```bash
uv run stack.py --select-poi --poi-count 3 --input-dir frames_data
```

`--select-poi` opens a GUI on the first frame, prints coordinates, and exits without running a stack.

GUI keys:

- left-click: add point
- backspace: remove last point
- enter/space: finish
- `q`/escape: cancel

## Score a Run

`score.py` evaluates one aligned intensity-frame directory:

```bash
uv run score.py \
  --input-dir output_files/frame_intensity_YYYYMMDD_HHMM \
  --poi 888,517 \
  --poi 1088,628 \
  --poi 1043,486
```

Output is a single score in `[0,100]` (higher is better).

Tip: use the same POIs for scoring that you used for stacking.

## Make Preview Movies

From stacked outputs:

```bash
./make_movie.sh stacked
```

From default POI track snapshots:

```bash
./make_movie.sh tracks
```

From all frames in one directory:

```bash
./make_movie.sh dir output_files/poi_tracks_YYYYMMDD_HHMM
```

`tracks` mode selects one frame from each matching POI directory. Defaults are:

- `PATTERN='poi_tracks_2026*'`
- `FRAME_NAME='frame_0060.png'`

## Local Optimization Loop

`loop.sh` automates iteration:

1. run Codex edits (optional)
2. run stacking
3. score latest `frame_intensity_*`
4. append iteration results

Examples:

```bash
POI_COORDS="1684,599 1656,670 412,584" ITERATIONS=3 ./loop.sh
POI_FILE=moon_points.txt SKIP_CODEX=1 SKIP_GIT_COMMIT=1 ./loop.sh
```

## CLI Reference

For full options:

```bash
uv run stack.py --help
uv run score.py --help
```

## Project Layout

- `stack.py`: main stacking pipeline
- `score.py`: POI-based run evaluator
- `make_movie.sh`: `ffmpeg` wrapper for preview movies
- `loop.sh`: local experimentation helper
- `tests/test_cli_smoke.py`: smoke checks for CLIs

## License

MIT. See [LICENSE](LICENSE).
