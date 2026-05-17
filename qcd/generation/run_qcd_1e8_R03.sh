#!/usr/bin/env bash
set -euo pipefail

# Driver to scale QCD HT-binned production to 1e8 events/bin by grouping runs.
# It reuses:
#   - generate_qcd_multijet_htbins_hepmc.sh
#   - redelphes_QCD_HTbins_R03.sh
#
# Design:
#   TOTAL_RUNS (per bin) is split into GROUPS. Each group runs RUNS_PER_GROUP runs/bin.
#   Each group has its own OUT_BASE + OUT_DIR to avoid collisions.

BASE_DIR="${BASE_DIR:-/home/pengch-pku/project/EntanglementAI/Data_QCD}"
WORK_ROOT="${WORK_ROOT:-${BASE_DIR}/qcd_generation/Prod_QCD_1e8_R03}"
HEPMC_SCRIPT="${HEPMC_SCRIPT:-/home/pengch-pku/project/EntanglementAI/Code/qcd/generation/generate_qcd_multijet_htbins_hepmc.sh}"
DELPHES_SCRIPT="${DELPHES_SCRIPT:-/home/pengch-pku/project/EntanglementAI/Code/qcd/generation/redelphes_QCD_HTbins_R03.sh}"

# Production scale
TOTAL_RUNS="${TOTAL_RUNS:-100}"           # total runs per bin (1 run = 1e6 events by default)
GROUP_COUNT="${GROUP_COUNT:-10}"         # number of groups to split TOTAL_RUNS
RUNS_PER_GROUP="${RUNS_PER_GROUP:-}"     # optional explicit override
EVENTS_PER_RUN="${EVENTS_PER_RUN:-1000000}"
ME_NB_CORE="${ME_NB_CORE:-8}"

# Seeds: each group gets a disjoint seed window to avoid overlap.
SEED_BASE="${SEED_BASE:-40000}"
SEED_STRIDE="${SEED_STRIDE:-100000}"     # must be > (bins*1000 + runs_per_group)

# Parallel controls
GROUP_PARALLEL="${GROUP_PARALLEL:-4}"    # how many groups to run in parallel for HepMC
BIN_PARALLEL="${BIN_PARALLEL:-1}"        # bin-level parallel inside generate script
DELPHES_GROUP_PARALLEL="${DELPHES_GROUP_PARALLEL:-2}"
DELPHES_PARALLEL="${DELPHES_PARALLEL:-4}" # hepmc files per group

# Stage: hepmc | delphes | all
STAGE="${STAGE:-all}"

usage() {
  cat <<EOF
Usage:
  STAGE=hepmc|delphes|all \\
  GROUP_COUNT=10 TOTAL_RUNS=100 EVENTS_PER_RUN=1000000 \\
  GROUP_PARALLEL=4 BIN_PARALLEL=1 DELPHES_PARALLEL=8 \\
  $0

Notes:
  - Each group has its own output base under: ${WORK_ROOT}/group_XX/
  - If a group directory exists without a *.done marker, this script will stop.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "${RUNS_PER_GROUP}" ]]; then
  if (( TOTAL_RUNS % GROUP_COUNT != 0 )); then
    echo "ERROR: TOTAL_RUNS (${TOTAL_RUNS}) must be divisible by GROUP_COUNT (${GROUP_COUNT})." >&2
    exit 1
  fi
  RUNS_PER_GROUP=$((TOTAL_RUNS / GROUP_COUNT))
fi

if [[ ! -x "${HEPMC_SCRIPT}" ]]; then
  echo "ERROR: Missing ${HEPMC_SCRIPT}" >&2
  exit 1
fi
if [[ ! -x "${DELPHES_SCRIPT}" ]]; then
  echo "ERROR: Missing ${DELPHES_SCRIPT}" >&2
  exit 1
fi

mkdir -p "${WORK_ROOT}/logs"

run_hepmc_group() {
  local g="$1"
  local group_dir="${WORK_ROOT}/group_$(printf '%02d' "${g}")"
  local out_base="${group_dir}/QCD_HTbins"
  local done="${group_dir}/hepmc.done"
  local log="${WORK_ROOT}/logs/hepmc_group_$(printf '%02d' "${g}").log"

  if [[ -f "${done}" ]]; then
    echo "HepMC group ${g} already done: ${done}"
    return 0
  fi
  if [[ -d "${out_base}" ]]; then
    echo "ERROR: ${out_base} exists but no ${done}. Clean it before rerun." >&2
    return 1
  fi

  mkdir -p "${group_dir}"
  (
    export OUT_BASE="${out_base}"
    export RUNS_PER_BIN="${RUNS_PER_GROUP}"
    export NEVENTS="${EVENTS_PER_RUN}"
    export SEED_BASE=$((SEED_BASE + g * SEED_STRIDE))
    export BIN_PARALLEL="${BIN_PARALLEL}"
    if [[ -n "${HT_EDGES:-}" ]]; then
      export HT_EDGES
    fi
    bash "${HEPMC_SCRIPT}"
  ) >"${log}" 2>&1

  touch "${done}"
}

run_delphes_group() {
  local g="$1"
  local group_dir="${WORK_ROOT}/group_$(printf '%02d' "${g}")"
  local input_base="${group_dir}/QCD_HTbins"
  local out_dir="${group_dir}/QCD_HTbins_R03_Delphes"
  local done="${group_dir}/delphes.done"
  local log="${WORK_ROOT}/logs/delphes_group_$(printf '%02d' "${g}").log"

  if [[ -f "${done}" ]]; then
    echo "Delphes group ${g} already done: ${done}"
    return 0
  fi
  if [[ ! -d "${input_base}" ]]; then
    echo "ERROR: Missing ${input_base} for group ${g}." >&2
    return 1
  fi

  (
    export INPUT_BASE="${input_base}"
    export OUT_DIR="${out_dir}"
    export PARALLEL="${DELPHES_PARALLEL}"
    if [[ -n "${JET_R:-}" ]]; then
      export JET_R
    fi
    if [[ -n "${KEEP_HEPMC:-}" ]]; then
      export KEEP_HEPMC
    fi
    if [[ -n "${STRIP_HEPMC_WEIGHTS:-}" ]]; then
      export STRIP_HEPMC_WEIGHTS
    fi
    bash "${DELPHES_SCRIPT}"
  ) >"${log}" 2>&1

  touch "${done}"
}

export -f run_hepmc_group run_delphes_group
export WORK_ROOT HEPMC_SCRIPT DELPHES_SCRIPT RUNS_PER_GROUP EVENTS_PER_RUN SEED_BASE SEED_STRIDE BIN_PARALLEL ME_NB_CORE
export DELPHES_PARALLEL JET_R KEEP_HEPMC STRIP_HEPMC_WEIGHTS HT_EDGES

groups=()
for ((g=0; g<GROUP_COUNT; g++)); do
  groups+=("${g}")
done

if [[ "${STAGE}" == "hepmc" || "${STAGE}" == "all" ]]; then
  printf '%s\n' "${groups[@]}" | xargs -n 1 -P "${GROUP_PARALLEL}" -I {} bash -c 'run_hepmc_group "$@"' _ {}
fi

if [[ "${STAGE}" == "delphes" || "${STAGE}" == "all" ]]; then
  printf '%s\n' "${groups[@]}" | xargs -n 1 -P "${DELPHES_GROUP_PARALLEL}" -I {} bash -c 'run_delphes_group "$@"' _ {}
fi

echo "Done. Outputs under ${WORK_ROOT}."
