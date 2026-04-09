#!/usr/bin/env bash
set -euo pipefail

# Autonomous experimentation loop:
# 1) Ask Codex (non-interactive) to improve the target stack script using prior analysis.
# 2) Run the stack script.
# 3) Run score.py on the latest intensity frame directory.
# 4) Write a new timestamped results markdown file.
#
# Defaults still match this repo's current workflow. Override env vars to adapt
# the loop to another dataset or to run a non-destructive smoke test.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

ITERATIONS="${ITERATIONS:-10}"
OUTPUT_DIR="${OUTPUT_DIR:-output_files}"
INPUT_DIR="${INPUT_DIR:-frames_data}"
FRAME_PATTERN="${FRAME_PATTERN:-frame_*.png}"
RESULTS_TSV="${RESULTS_TSV:-${OUTPUT_DIR}/results.tsv}"

STACK_SCRIPT="${STACK_SCRIPT:-stack.py}"
SCORE_SCRIPT="${SCORE_SCRIPT:-score.py}"
STACK_OUTPUT_NAME="${STACK_OUTPUT_NAME:-moon_stack_uv.png}"
STACK_DEBUG_CSV="${STACK_DEBUG_CSV:-stack_debug.csv}"
MAX_CANDIDATES="${MAX_CANDIDATES:-80}"
MIN_KEEP="${MIN_KEEP:-16}"

CODEX_BIN="${CODEX_BIN:-codex}"
SKIP_CODEX="${SKIP_CODEX:-0}"
SKIP_GIT_COMMIT="${SKIP_GIT_COMMIT:-0}"

DEFAULT_POI_COORDS="1684,599 1656,670 412,584"
POI_COORDS="${POI_COORDS:-$DEFAULT_POI_COORDS}"
POI_FILE="${POI_FILE:-}"

POI_ARGS=()

require_command() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $cmd" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: required file not found: $path" >&2
    exit 1
  fi
}

build_poi_args() {
  local raw_point=""
  local -a poi_points=()

  POI_ARGS=()
  if [[ -n "$POI_FILE" ]]; then
    if [[ ! -f "$POI_FILE" ]]; then
      echo "ERROR: POI_FILE does not exist: $POI_FILE" >&2
      exit 1
    fi

    while IFS= read -r raw_point || [[ -n "$raw_point" ]]; do
      raw_point="${raw_point%%#*}"
      raw_point="$(printf '%s' "$raw_point" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
      [[ -n "$raw_point" ]] || continue
      POI_ARGS+=(--poi "$raw_point")
    done < "$POI_FILE"
  else
    read -r -a poi_points <<< "$POI_COORDS"
    for raw_point in "${poi_points[@]}"; do
      [[ -n "$raw_point" ]] || continue
      POI_ARGS+=(--poi "$raw_point")
    done
  fi

  if [[ ${#POI_ARGS[@]} -lt 4 ]]; then
    echo "ERROR: provide at least 2 POIs via POI_COORDS or POI_FILE." >&2
    exit 1
  fi
}

current_commit_hash() {
  if git rev-parse --short HEAD >/dev/null 2>&1; then
    git rev-parse --short HEAD
  else
    printf "no-git"
  fi
}

latest_results_file() {
  ls -1t "$OUTPUT_DIR"/results_*.md 2>/dev/null | head -n 1 || true
}

latest_intensity_dir() {
  ls -1dt "$OUTPUT_DIR"/frame_intensity_* 2>/dev/null | head -n 1 || true
}

write_skip_codex_files() {
  local analysis_file="$1"
  local approach_file="$2"
  cat > "$analysis_file" <<'EOF'
# Loop Run

Codex edit step skipped via `SKIP_CODEX=1`.
EOF
  printf "Skipped Codex iteration.\n" > "$approach_file"
}

run_codex_iteration() {
  local old_analysis_file="$1"
  local new_analysis_file="$2"
  local approach_file="$3"

  if [[ "$SKIP_CODEX" == "1" ]]; then
    echo "[skip-codex] leaving ${STACK_SCRIPT} unchanged"
    write_skip_codex_files "$new_analysis_file" "$approach_file"
    return
  fi

  "$CODEX_BIN" exec \
    --skip-git-repo-check \
    --full-auto \
    "Read ${old_analysis_file}. Improve ${STACK_SCRIPT} to increase the score while keeping the strategy simple and robust. Write a concise plan and what you changed to ${new_analysis_file}. Also write exactly one short plain-text sentence describing this iteration's approach to ${approach_file}. Then implement the change in ${STACK_SCRIPT}."
}

commit_iteration() {
  local ts="$1"
  local approach_short="$2"

  if [[ "$SKIP_GIT_COMMIT" == "1" ]]; then
    printf "%s" "$(current_commit_hash)"
    return
  fi

  git add "$STACK_SCRIPT"
  if git diff --cached --quiet; then
    git commit --allow-empty -m "loop: iteration ${ts} (no ${STACK_SCRIPT} changes)"
  else
    git commit -m "loop: iteration ${ts} - ${approach_short}"
  fi
  git rev-parse --short HEAD
}

require_command uv
require_command git
if [[ "$SKIP_CODEX" != "1" ]]; then
  require_command "$CODEX_BIN"
fi
require_file "$STACK_SCRIPT"
require_file "$SCORE_SCRIPT"

build_poi_args

STACK_ARGS=(
  --input-dir "$INPUT_DIR"
  --pattern "$FRAME_PATTERN"
  --output-dir "$OUTPUT_DIR"
  --output "$STACK_OUTPUT_NAME"
  --max-candidates "$MAX_CANDIDATES"
  --min-keep "$MIN_KEEP"
  --verbose
  --debug-csv "$STACK_DEBUG_CSV"
  "${POI_ARGS[@]}"
)

mkdir -p "$OUTPUT_DIR"

if [[ ! -f "$RESULTS_TSV" ]]; then
  printf "timestamp\titeration\tgit_commit\teval_score\tapproach\n" > "$RESULTS_TSV"
fi

for ((i=1; i<=ITERATIONS; i++)); do
  ts="$(date '+%Y%m%d_%H%M%S')"
  old_analysis_file="$(latest_results_file)"
  new_analysis_file="$OUTPUT_DIR/results_${ts}.md"
  approach_file="$OUTPUT_DIR/approach_${ts}.txt"

  if [[ -z "$old_analysis_file" ]]; then
    old_analysis_file="README.md"
  fi

  echo "=== Iteration ${i}/${ITERATIONS} @ ${ts} ==="
  echo "repo_root: ${REPO_ROOT}"
  echo "input_dir: ${INPUT_DIR}"
  echo "frame_pattern: ${FRAME_PATTERN}"
  echo "old_analysis_file: ${old_analysis_file}"
  echo "new_analysis_file: ${new_analysis_file}"
  echo "skip_codex: ${SKIP_CODEX}"
  echo "skip_git_commit: ${SKIP_GIT_COMMIT}"

  run_codex_iteration "$old_analysis_file" "$new_analysis_file" "$approach_file"

  uv run "$STACK_SCRIPT" "${STACK_ARGS[@]}"

  intensity_dir="$(latest_intensity_dir)"
  if [[ -z "$intensity_dir" ]]; then
    echo "ERROR: no frame_intensity_* directory found in ${OUTPUT_DIR}" >&2
    exit 1
  fi

  eval_score="$(uv run "$SCORE_SCRIPT" --input-dir "${intensity_dir}" "${POI_ARGS[@]}")"
  eval_score="$(printf "%s" "$eval_score" | tail -n 1 | tr -d '\r')"

  approach_short="(no approach written)"
  if [[ -f "$approach_file" ]]; then
    approach_short="$(head -n 1 "$approach_file" | tr '\t' ' ' | sed 's/[[:space:]]\+/ /g' | sed 's/^ //; s/ $//')"
    if [[ -z "$approach_short" ]]; then
      approach_short="(no approach written)"
    fi
  fi

  commit_hash="$(commit_iteration "$ts" "$approach_short")"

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
    echo "uv run ${STACK_SCRIPT} ${STACK_ARGS[*]}"
    echo "uv run ${SCORE_SCRIPT} --input-dir ${intensity_dir} ${POI_ARGS[*]}"
    echo '```'
  } >> "${new_analysis_file}"

  printf "%s\t%s/%s\t%s\t%s\t%s\n" \
    "$ts" "$i" "$ITERATIONS" "$commit_hash" "$eval_score" "$approach_short" >> "$RESULTS_TSV"

  echo "commit: ${commit_hash}"
  echo "eval_score: ${eval_score}"
  echo "wrote: ${new_analysis_file}"
  echo "updated: ${RESULTS_TSV}"
done
