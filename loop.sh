#!/usr/bin/env bash
set -euo pipefail

# Autonomous experimentation loop:
# 1) Ask Codex (non-interactive) to improve stack.py using prior analysis.
# 2) Run stack.py.
# 3) Run eval.py on the latest intensity frame directory.
# 4) Write a new timestamped results markdown file.

ITERATIONS="${ITERATIONS:-10}"
OUTPUT_DIR="${OUTPUT_DIR:-output_files}"
INPUT_DIR="${INPUT_DIR:-frames_data}"
RESULTS_TSV="${OUTPUT_DIR}/results.tsv"
# POI_ARGS=(--poi 888,517 --poi 1088,628 --poi 1043,486)
POI_ARGS=(--poi 1684,599 --poi 1656,670 --poi 412,584)
STACK_ARGS=(
  --input-dir "$INPUT_DIR"
  --output-dir "$OUTPUT_DIR"
  --output moon_stack_uv.png
  --max-candidates 80
  --min-keep 16
  --verbose
  --debug-csv stack_debug.csv
  "${POI_ARGS[@]}"
)

mkdir -p "$OUTPUT_DIR"

if [[ ! -f "$RESULTS_TSV" ]]; then
  printf "timestamp\titeration\tgit_commit\teval_score\tapproach\n" > "$RESULTS_TSV"
fi

latest_results_file() {
  ls -1t "$OUTPUT_DIR"/results_*.md 2>/dev/null | head -n 1 || true
}

latest_intensity_dir() {
  ls -1dt "$OUTPUT_DIR"/frame_intensity_* 2>/dev/null | head -n 1 || true
}

for ((i=1; i<=ITERATIONS; i++)); do
  ts="$(date '+%Y%m%d_%H%M%S')"
  old_analysis_file="$(latest_results_file)"
  new_analysis_file="$OUTPUT_DIR/results_${ts}.md"
  approach_file="$OUTPUT_DIR/approach_${ts}.txt"

  if [[ -z "${old_analysis_file}" ]]; then
    old_analysis_file="README.md"
  fi

  echo "=== Iteration ${i}/${ITERATIONS} @ ${ts} ==="
  echo "old_analysis_file: ${old_analysis_file}"
  echo "new_analysis_file: ${new_analysis_file}"

  codex exec \
    --skip-git-repo-check \
    --full-auto \
    "Read ${old_analysis_file}. Improve stack.py to increase eval score while keeping the strategy simple and robust. Write a concise plan and what you changed to ${new_analysis_file}. Also write exactly one short plain-text sentence describing this iteration's approach to ${approach_file}. Then implement the change in stack.py."

  uv run stack.py "${STACK_ARGS[@]}"

  intensity_dir="$(latest_intensity_dir)"
  if [[ -z "${intensity_dir}" ]]; then
    echo "ERROR: no frame_intensity_* directory found in ${OUTPUT_DIR}" >&2
    exit 1
  fi

  eval_score="$(uv run eval.py --input-dir "${intensity_dir}" "${POI_ARGS[@]}")"
  eval_score="$(printf "%s" "$eval_score" | tail -n 1 | tr -d '\r')"

  approach_short="(no approach written)"
  if [[ -f "$approach_file" ]]; then
    approach_short="$(head -n 1 "$approach_file" | tr '\t' ' ' | sed 's/[[:space:]]\+/ /g' | sed 's/^ //; s/ $//')"
    if [[ -z "$approach_short" ]]; then
      approach_short="(no approach written)"
    fi
  fi

  git add stack.py
  if git diff --cached --quiet; then
    git commit --allow-empty -m "loop: iteration ${ts} (no stack.py changes)"
  else
    git commit -m "loop: iteration ${ts} - ${approach_short}"
  fi
  commit_hash="$(git rev-parse --short HEAD)"

  {
    echo "# Results ${ts}"
    echo
    echo "- Iteration: ${i}/${ITERATIONS}"
    echo "- Previous analysis: ${old_analysis_file}"
    echo "- Intensity dir: ${intensity_dir}"
    echo "- Git commit: ${commit_hash}"
    echo "- Approach: ${approach_short}"
    echo "- Eval score: ${eval_score}"
    echo
    echo "## Commands"
    echo
    echo '```bash'
    echo "uv run stack.py ${STACK_ARGS[*]}"
    echo "uv run eval.py --input-dir ${intensity_dir} ${POI_ARGS[*]}"
    echo '```'
  } >> "${new_analysis_file}"

  printf "%s\t%s/%s\t%s\t%s\t%s\n" \
    "$ts" "$i" "$ITERATIONS" "$commit_hash" "$eval_score" "$approach_short" >> "$RESULTS_TSV"

  echo "commit: ${commit_hash}"
  echo "eval_score: ${eval_score}"
  echo "wrote: ${new_analysis_file}"
  echo "updated: ${RESULTS_TSV}"
done
