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
uv run stack.py --input-dir frames_data --output moon_stack_uv.png --max-candidates 80 --min-keep 16 --verbose --debug-csv stack_debug.csv
```

Pipeline steps:
- Rank frames by sharpness (Laplacian variance).
- Use the sharpest frame as reference.
- Align each candidate frame (phase correlation + ECC translation refinement).
- Reject poor alignments by robust residual threshold.
- Stack kept frames with weighted two-pass sigma clipping.
- Optionally crop borders based on max estimated shift.
