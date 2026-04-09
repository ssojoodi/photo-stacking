Overall Scope:

I have PNG frames from a video file which contains a fairly stable video of the moon
and other celestial objects. I need a C program which translates the two images into
grayscale grids, then calculates the incremental transformation matrix which compares
two PNG files and calculates an aggragate score which

Scoring - `Eval.c`:
Definition of points in the resulting photo.  There's a crescent moon in the resulting photo. The edges of the moon need to be defined. Also the points at the tip of the crescnet need to be as minimal as possible.


## Step by Step Notes
1 - define an eval mechanism to score the quality of the resulting file (stacked.png). The approach is to test the result (stacked.png) against a sample frame (e.g. frame002.png).
2 - implement stack.py
3 - ensure dry run of a few stack.py works with generation of output PNG and eval works.
4 - set up loop.



## Notes from Codex

### Evaluation Score (`eval.c`)

`eval.c` scores alignment quality by measuring how "single and sharp" the edges are in the final PNG.

Core idea:
- Good alignment produces narrow, high-contrast edges and crisp point features (like crescent tips).
- Poor alignment produces blurred edges or multiple nearby peaks (ghost/double edges).

`eval.c` reads a PNG, computes edge-quality features (edge sharpness, edge concentration, ghost/double-edge tendency, edge spread), and outputs one score in `[0,100]` where higher is better.  
If you pass a reference frame, it also compares edge maps (with automatic x/y shift estimation) and folds that into the final score.

Build (on your current machine):
`cc -O2 -Wall -Wextra -std=c11 eval.c -I/opt/homebrew/include/libpng16 -L/opt/homebrew/lib -lpng16 -lm -o eval`

Run:
```
./eval moon_stack.png
./eval moon_stack.png frame_0007.png
./eval moon_stack.png frame_0007.png --verbose
```

`--verbose` prints internal metrics so you can tune thresholds/weights for your dataset.

### Photo Stacking (`stack.py`)

Dependencies are managed with `uv` in `pyproject.toml` / `uv.lock`:
```
uv add numpy opencv-python --python 3.12
```

Run the stacker:
```
uv run stack.py --input-dir frames_data --output-dir output_files --output moon_stack_uv.png --max-candidates 80 --min-keep 16 --verbose --debug-csv stack_debug.csv
```
This writes timestamped files into `output_files/`, for example
`output_files/moon_stack_uv_20260407_2151.png` and
`output_files/stack_debug_20260407_2151.csv`.
It also writes one grayscale intensity PNG per source frame under
`output_files/frame_intensity_YYYYmmDD_HHMM/`.

Parameters used above:
- `--input-dir frames_data`: Directory containing source frames.
- `--output-dir output_files`: Base directory for all generated files.
- `--output moon_stack_uv.png`: Base filename for stacked output PNG (timestamp is appended automatically).
- `--max-candidates 80`: Number of sharpest frames considered for alignment/stacking.
- `--min-keep 16`: Minimum number of frames kept after rejection (falls back to best-by-error if needed).
- `--verbose`: Prints progress and internal diagnostics.
- `--debug-csv stack_debug.csv`: Base filename for per-frame metrics CSV (timestamp is appended automatically).
  When POIs are provided, CSV also includes `poi_N_x`, `poi_N_y`, `poi_N_ok` columns for each tracked point.

Other useful options:
- `--pattern frame_*.png`: Glob used to pick input frames from `--input-dir`.
- `--reject-mad 3.0`: Outlier rejection aggressiveness (larger keeps more frames).
- `--max-shift 40.0`: Maximum translation shift allowed during alignment.
- `--max-rotation-deg 3.0`: Maximum per-frame rotation allowed during alignment.
- `--clip-sigma 2.5`: Sigma threshold used in pass-2 clipping.
- `--no-crop`: Disable automatic border crop after stacking.
- `--poi X,Y`: Add a point of interest on the first frame (repeat for multiple points).
- `--select-poi`: Open a GUI to click POIs on the first frame, print coordinates, and exit.
- `--poi-count N`: Optional target number of POIs in GUI mode (auto-finishes when reached).

POI selection examples:
```
uv run stack.py --select-poi --poi-count 4 --verbose
uv run stack.py --poi 950,540 --poi 980,560 --verbose
uv run stack.py --poi 888,517 --poi 1088,628 --poi 1043,486
```
In GUI mode: left-click adds points, backspace removes last point, enter/space finishes, `q`/escape cancels.

### Simple Eval (`eval.py`)

`eval.py` uses your POIs to do incremental frame-to-frame alignment and accumulates intensity diffs into one score.

Run:
```
uv run eval.py --input-dir output_files/frame_intensity_YYYYmmDD_HHMM --poi 888,517 --poi 1088,628 --poi 1043,486
```

Notes:
- `--input-dir` should point to the intensity frame directory written by `stack.py`.
- `--poi` coordinates are on the first frame of that directory (repeat flag for multiple points).
- Output is one number in `[0,100]` (higher is better).

Pipeline steps:
- Rank frames by sharpness (Laplacian variance).
- Use the sharpest frame as reference.
- Align each candidate frame (phase correlation + ECC translation refinement).
- Reject poor alignments by robust residual threshold.
- Stack kept frames with weighted two-pass sigma clipping.
- Optionally crop borders based on max estimated shift.

### Movie generation (`make_movie.sh`)

Default mode (`tracks`) builds a movie from per-run track frames:
```
./make_movie.sh
```

Stacked mode builds a movie directly from stacked outputs like
`output_files/moon_stack_uv*.png`:
```
./make_movie.sh stacked
```

Directory mode builds a movie from all `frame_*.png` files in one folder:
```
./make_movie.sh dir output_files/poi_tracks_20260408_1459
```

By default, output is timestamped as
`output_files/output_YYYYmmDD_HHMM.mp4`.
You can override output filename as a second argument:
```
./make_movie.sh stacked my_movie.mp4
./make_movie.sh dir output_files/poi_tracks_20260408_1459 my_movie.mp4
```

Environment overrides still work (for example `FPS`, `OUT_MP4`, `ROOT_DIR`,
and in stacked mode `STACKED_GLOB`).
