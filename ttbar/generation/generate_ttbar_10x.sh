#!/usr/bin/env bash
set -uo pipefail

# Wrapper to run generate_ttbar_chunk.sh repeatedly and rename outputs to ttbar_prod_i.
# Usage: ./generate_ttbar_10x.sh [repeat_count]

BASE_DIR="${BASE_DIR:-/home/pengch-pku/project/EntanglementAI/Data_ttbar/ttbar_generation_2}"
CHUNK_SCRIPT="${CHUNK_SCRIPT:-/home/pengch-pku/project/EntanglementAI/Code/ttbar/generation/generate_ttbar_chunk.sh}"
# allow overriding process prefix (default to new R=0.3 sample name)
PROCESS_NAME="${PROCESS_NAME:-ttbar_prod_R03}"
REPEATS="${REPEATS:-10}"
NEVENTS="${NEVENTS:-1000000}"
SEED_BASE="${SEED_BASE:-20000}"
JET_R="${JET_R:-0.3}"

if [[ $# -gt 0 ]]; then
  REPEATS="$1"
fi

if [[ ! -x "$CHUNK_SCRIPT" ]]; then
  echo "Chunk script not found or not executable at ${CHUNK_SCRIPT}" >&2
  exit 1
fi

mkdir -p "$BASE_DIR"

for i in $(seq 1 "$REPEATS"); do
  SEED=$((SEED_BASE + i - 1))
  TARGET_DIR="${BASE_DIR}/${PROCESS_NAME}_${i}"

  if [[ -d "$TARGET_DIR" ]]; then
    echo "Target ${TARGET_DIR} already exists; refusing to overwrite." >&2
    exit 1
  fi

  if [[ -d "${BASE_DIR}/${PROCESS_NAME}" ]]; then
    echo "Working directory ${BASE_DIR}/${PROCESS_NAME} already exists. Remove or rename it before run ${i}." >&2
    exit 1
  fi

  echo "Starting chunk ${i}/${REPEATS} with seed ${SEED}..."
  env NEVENTS="$NEVENTS" SEED="$SEED" JET_R="$JET_R" "$CHUNK_SCRIPT"

  mv "${BASE_DIR}/${PROCESS_NAME}" "$TARGET_DIR"
  echo "Saved to ${TARGET_DIR}"
done

echo "All ${REPEATS} chunks finished."
