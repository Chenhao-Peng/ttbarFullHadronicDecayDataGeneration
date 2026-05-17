#!/usr/bin/env bash
set -euo pipefail

MG5_DIR="/home/pengch-pku/MG5_aMC_v2_9_26"
DELPHES_BIN="${MG5_DIR}/delphes-master-3/DelphesHepMC2"
BASE_CARD="${MG5_DIR}/delphes-master-3/cards/delphes_card_CMS.tcl"
OUT_DIR="${OUT_DIR:-/home/pengch-pku/project/EntanglementAI/Data_ttbar/R03Series_ReDelphes}"
JET_R="${JET_R:-0.3}"
KEEP_HEPMC="${KEEP_HEPMC:-0}"
INPUT_PREFIX="${INPUT_PREFIX:-ttbar_prod}"
INPUT_BASE="${INPUT_BASE:-/home/pengch-pku/project/EntanglementAI/Data_ttbar/ttbar_generation_1}"

mkdir -p "${OUT_DIR}"

CARD="${OUT_DIR}/delphes_card_CMS_R${JET_R//./}.tcl"
cp "${BASE_CARD}" "${CARD}"
tmp_card="${CARD}.tmp"
awk -v r="${JET_R}" '
  $1 == "module" && $2 == "FastJetFinder" {mod = $3}
  $1 == "set" && $2 == "ParameterR" && (mod == "GenJetFinder" || mod == "FastJetFinder") {$3 = r}
  {print}
' "${CARD}" > "${tmp_card}"
mv "${tmp_card}" "${CARD}"

param_r_count=$(awk -v r="${JET_R}" '
  $1 == "module" && $2 == "FastJetFinder" {mod = $3}
  $1 == "set" && $2 == "ParameterR" && (mod == "GenJetFinder" || mod == "FastJetFinder") && $3 == r {c++}
  END{print c+0}
' "${CARD}")
if [[ "${param_r_count}" -lt 2 ]]; then
  echo "ERROR: ParameterR not updated to ${JET_R} in ${CARD}" >&2
  echo "Found ${param_r_count} occurrences; expected at least 2 (GenJetFinder/FastJetFinder)." >&2
  exit 1
fi

run_one() {
  local i="$1"
  local in_dir="${INPUT_BASE}/${INPUT_PREFIX}_${i}/Events/run_01_decayed_1"
  local in_hepmc_gz="${in_dir}/tag_2_pythia8_events.hepmc.gz"
  if [[ ! -f "${in_hepmc_gz}" ]]; then
    echo "Missing input: ${in_hepmc_gz}" >&2
    return 0
  fi

  local out_root="${OUT_DIR}/${INPUT_PREFIX}_${i}_delphes_R${JET_R//./}.root"
  if [[ "${KEEP_HEPMC}" == "1" ]]; then
    local tmp_hepmc="${OUT_DIR}/ttbar_prod_R03_${i}_tag_2_pythia8_events.hepmc"
    if [[ ! -f "${tmp_hepmc}" ]]; then
      gzip -dc "${in_hepmc_gz}" > "${tmp_hepmc}"
    fi
    "${DELPHES_BIN}" "${CARD}" "${out_root}" "${tmp_hepmc}"
  else
    gzip -dc "${in_hepmc_gz}" | "${DELPHES_BIN}" "${CARD}" "${out_root}" -
  fi
}

export -f run_one
export OUT_DIR DELPHES_BIN CARD JET_R KEEP_HEPMC

seq 1 10 | xargs -n 1 -P 10 -I {} bash -c 'run_one "$@"' _ {}
