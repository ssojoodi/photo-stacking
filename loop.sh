
#loop to 10

# use most recent results analysis file to modify how stack.py works.
OLD_ANALYSIS_FILE= most recent output_files/results_YYYYmmDD_HHMM.md
NEW_ANALYSIS_FILE=output_files/results_{now.format(YYYYmmDD_HHMM).md}

codex exec "read {OLD_ANALYSIS_FILE} and improve stack.py to increase the score. write description of plan for approach to {NEW_ANALYSIS_FILE} and implement the approach in stack.py"

# Run stack.py making sure it runs ok if not fix it.
uv run stack.py --poi 888,517 --poi 1088,628 --poi 1043,486 --input-dir frames_data --output-dir output_files --output moon_stack_uv.png --max-candidates 80 --min-keep 16 --verbose --debug-csv stack_debug.csv

# If stack.py run was successful, run eval, store results and analysis in output_files/results_YYYYmmDD_HHMM.md
uv run eval.py --input-dir output_files/frame_intensity_20260407_2242 --poi 888,517 --poi 1088,628 --poi 1043,486

#end of loop
