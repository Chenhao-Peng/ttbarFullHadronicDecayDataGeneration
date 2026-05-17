#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-EnvForMadgraphForAIEntangle}"
MG5_DIR="${MG5_DIR:-/home/pengch-pku/MG5_aMC_v2_9_26}"
MG5_BIN="${MG5_BIN:-${MG5_DIR}/bin/mg5_aMC}"
BASE_DIR="${BASE_DIR:-/home/pengch-pku/project/EntanglementAI/Data_QCD}"
OUT_BASE="${OUT_BASE:-${BASE_DIR}/qcd_generation/QCD_HTbins}"
CODE_DIR="${CODE_DIR:-/home/pengch-pku/project/EntanglementAI/Code/qcd/generation}"

PROC_CARD="${PROC_CARD:-${CODE_DIR}/qcd_multijet_cards/proc_card_qcd_multijet.dat}"
RUN_CARD_TEMPLATE="${RUN_CARD_TEMPLATE:-${CODE_DIR}/qcd_multijet_cards/run_card_qcd_htbin.template.dat}"
PYTHIA8_CARD_TEMPLATE="${PYTHIA8_CARD_TEMPLATE:-${CODE_DIR}/qcd_multijet_cards/pythia8_card_qcd_htbin.template.dat}"

NEVENTS="${NEVENTS:-100000}"
RUNS_PER_BIN="${RUNS_PER_BIN:-1}"
SEED_BASE="${SEED_BASE:-40000}"
EBEAM="${EBEAM:-6500}"
ME_NB_CORE="${ME_NB_CORE:-4}"

PTJ="${PTJ:-20}"
ETAJ="${ETAJ:-5.0}"
DRJJ="${DRJJ:-0}"
XQCUT="${XQCUT:-30}"
QCUT="${QCUT:-40}"
ICKKW="${ICKKW:-1}"
MAXJETFLAVOR="${MAXJETFLAVOR:-5}"

DEFAULT_HT_EDGES=(200 300 500 700 1000 1500 2000 -1)
if [[ -n "${HT_EDGES:-}" ]]; then
  read -r -a HT_EDGES <<< "${HT_EDGES}"
else
  HT_EDGES=("${DEFAULT_HT_EDGES[@]}")
fi

if [[ ! -x "${MG5_BIN}" ]]; then
  echo "MG5 executable not found at ${MG5_BIN}" >&2
  exit 1
fi

if [[ ! -f "${PROC_CARD}" ]]; then
  echo "proc_card not found at ${PROC_CARD}" >&2
  exit 1
fi
if [[ ! -f "${RUN_CARD_TEMPLATE}" ]]; then
  echo "run_card template not found at ${RUN_CARD_TEMPLATE}" >&2
  exit 1
fi
if [[ ! -f "${PYTHIA8_CARD_TEMPLATE}" ]]; then
  echo "pythia8 card template not found at ${PYTHIA8_CARD_TEMPLATE}" >&2
  exit 1
fi

env_dir=""
if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" == "${ENV_NAME}" && -n "${CONDA_PREFIX:-}" ]]; then
  env_dir="${CONDA_PREFIX}"
elif [[ -d "${HOME}/.conda/envs/${ENV_NAME}" ]]; then
  env_dir="${HOME}/.conda/envs/${ENV_NAME}"
elif [[ -d "/opt/miniconda3/envs/${ENV_NAME}" ]]; then
  env_dir="/opt/miniconda3/envs/${ENV_NAME}"
fi

if [[ -n "${env_dir}" ]]; then
  export PATH="${env_dir}/bin:${PATH}"
  export CONDA_PREFIX="${env_dir}"
  export CONDA_DEFAULT_ENV="${ENV_NAME}"
elif command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(CONDA_NO_PLUGINS=true conda info --base 2>/dev/null)/etc/profile.d/conda.sh"
  set +u
  conda activate "${ENV_NAME}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  set -u
else
  echo "conda not available; cannot activate ${ENV_NAME}" >&2
  exit 1
fi

mkdir -p "${OUT_BASE}"

render_run_card() {
  local out_path="$1"
  local run_tag="$2"
  local iseed="$3"
  local ihtmin="$4"
  local ihtmax="$5"
  python - <<PY
from pathlib import Path

template = Path("${RUN_CARD_TEMPLATE}").read_text()
subs = {
    "RUN_TAG": "${run_tag}",
    "NEVENTS": "${NEVENTS}",
    "ISEED": "${iseed}",
    "EBEAM": "${EBEAM}",
    "PTJ": "${PTJ}",
    "ETAJ": "${ETAJ}",
    "DRJJ": "${DRJJ}",
    "XQCUT": "${XQCUT}",
    "ICKKW": "${ICKKW}",
    "MAXJETFLAVOR": "${MAXJETFLAVOR}",
    "IHTMIN": "${ihtmin}",
    "IHTMAX": "${ihtmax}",
}
for key, val in subs.items():
    template = template.replace(f"@{key}@", str(val))
Path("${out_path}").write_text(template)
PY
}

render_pythia8_card() {
  local out_path="$1"
  python - <<PY
from pathlib import Path

template = Path("${PYTHIA8_CARD_TEMPLATE}").read_text()
Path("${out_path}").write_text(template.replace("@QCUT@", "${QCUT}"))
PY
}

bin_count=$(( ${#HT_EDGES[@]} - 1 ))
if [[ "${bin_count}" -le 0 ]]; then
  echo "HT_EDGES must define at least two edges" >&2
  exit 1
fi

BIN_PARALLEL="${BIN_PARALLEL:-${bin_count}}"
if command -v nproc >/dev/null 2>&1; then
  cpu_count=$(nproc)
  if [[ "${BIN_PARALLEL}" -gt "${cpu_count}" ]]; then
    BIN_PARALLEL="${cpu_count}"
  fi
fi
if [[ "${BIN_PARALLEL}" -lt 1 ]]; then
  BIN_PARALLEL=1
fi

run_bin() {
  local idx="$1"
  local low="$2"
  local high="$3"
  local high_label
  if [[ "${high}" == "-1" ]]; then
    high_label="Inf"
  else
    high_label="${high}"
  fi
  local bin_name="QCD_HTbin_${low}_${high_label}"
  local out_dir="${OUT_BASE}/${bin_name}"

  if [[ -d "${out_dir}" ]]; then
    echo "Output directory ${out_dir} already exists; refusing to overwrite." >&2
    exit 1
  fi

  echo "Creating process directory for HT bin ${low}-${high_label}..."
  MG5_CMD=$(mktemp)
  cleanup() { rm -f "${MG5_CMD}"; }
  trap cleanup EXIT
  {
    cat "${PROC_CARD}"
    echo "output ${out_dir}"
    echo "set automatic_html_opening False"
  } > "${MG5_CMD}"
  "${MG5_BIN}" "${MG5_CMD}"
  rm -f "${MG5_CMD}"
  trap - EXIT

  render_pythia8_card "${out_dir}/Cards/pythia8_card.dat"

  for run_idx in $(seq 1 "${RUNS_PER_BIN}"); do
    local run_name
    run_name="run_$(printf '%02d' "${run_idx}")"
    local seed
    seed=$((SEED_BASE + idx * 1000 + run_idx - 1))
    if [[ -d "${out_dir}/Events/${run_name}" ]]; then
      echo "Run ${run_name} already exists in ${out_dir}; refusing to overwrite." >&2
      exit 1
    fi

    render_run_card "${out_dir}/Cards/run_card.dat" "${bin_name}_${run_name}" "${seed}" "${low}" "${high}"

    pushd "${out_dir}" >/dev/null
    echo "Launching ${bin_name} ${run_name} (seed ${seed})..."
    # Run non-interactively; "-f" accepts defaults (shower=PYTHIA8, detector=OFF).
    ./bin/madevent launch "${run_name}" -f --multicore --nb_core="${ME_NB_CORE}"
    popd >/dev/null
  done
}

export -f render_run_card render_pythia8_card run_bin
export MG5_BIN PROC_CARD OUT_BASE RUNS_PER_BIN SEED_BASE NEVENTS EBEAM PTJ ETAJ DRJJ XQCUT ICKKW MAXJETFLAVOR RUN_CARD_TEMPLATE PYTHIA8_CARD_TEMPLATE QCUT

bin_specs=()
for ((i=0; i<bin_count; i++)); do
  bin_specs+=("${i}:${HT_EDGES[i]}:${HT_EDGES[i+1]}")
done

printf '%s\n' "${bin_specs[@]}" | xargs -n 1 -P "${BIN_PARALLEL}" -I {} bash -c 'set -euo pipefail; IFS=: read -r idx low high <<< "$1"; run_bin "$idx" "$low" "$high"' _ {}

echo "All HT bins finished. Outputs under ${OUT_BASE}."
