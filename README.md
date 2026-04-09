# moon-photo-stacking

Stack PNG video frames of the moon into a cleaner composite image.

The main script ranks frames by sharpness, aligns the best candidates, rejects bad matches, and combines the kept frames with weighted sigma clipping.

## Requirements

- Python 3.12
- `uv`
- PNG frames extracted from your source video
- `ffmpeg` if you want to build preview movies

This repo does not include sample input frames. Put your own frames in `frames_data/` or point the scripts at another directory.

## Quickstart

Install dependencies:

```bash
uv sync
```

Run the stacker:

```bash
uv run stack.py \
  --input-dir frames_data \
  --output-dir output_files \
  --output moon_stack.png \
  --max-candidates 80 \
  --min-keep 16 \
  --debug-csv stack_debug.csv \
  --verbose
```

The stacker writes timestamped outputs under `output_files/`, including:

- a stacked PNG
- a debug CSV with per-frame metrics
- an aligned grayscale frame sequence for evaluation

## Selecting POIs

You can provide points of interest directly:

```bash
uv run stack.py --poi 888,517 --poi 1088,628 --poi 1043,486
```

Or pick them interactively:

```bash
uv run stack.py --select-poi --poi-count 3
```

In GUI mode: left-click adds a point, backspace removes the last point, enter or space finishes, and `q` or escape cancels.

## Scoring a Run

`eval.py` scores an aligned intensity-frame directory using POI tracking and frame-to-frame difference:

```bash
uv run eval.py \
  --input-dir output_files/frame_intensity_YYYYmmDD_HHMM \
  --poi 888,517 \
  --poi 1088,628 \
  --poi 1043,486
```

The output is a single score in `[0,100]`. Higher is better.

## Making a Movie

Build a movie from stacked outputs:

```bash
./make_movie.sh stacked
```

Build a movie from one directory of frames:

```bash
./make_movie.sh dir output_files/poi_tracks_YYYYmmDD_HHMM
```

## Project Layout

- `stack.py`: main stacking pipeline
- `eval.py`: simple POI-based scoring tool
- `make_movie.sh`: `ffmpeg` wrapper for preview movies
- `loop.sh`: local experimentation helper

## Notes

- The pipeline is tuned for mostly stable moon footage with modest translation and rotation.
- Large scene changes, clouds, or weak POI placement will degrade results.
- The code is still being cleaned up for readability; the current focus is a reliable workflow.

## License

MIT. See [LICENSE](LICENSE).
