#!/usr/bin/env bash
set -euo pipefail

MG5_DIR="${MG5_DIR:-/home/pengch-pku/MG5_aMC_v2_9_26}"
DELPHES_BIN="${DELPHES_BIN:-${MG5_DIR}/delphes-master-3/DelphesHepMC2}"
BASE_CARD="${BASE_CARD:-${MG5_DIR}/delphes-master-3/cards/delphes_card_CMS.tcl}"
INPUT_BASE="${INPUT_BASE:-/home/pengch-pku/project/EntanglementAI/Data_QCD/qcd_generation/QCD_HTbins}"
OUT_DIR="${OUT_DIR:-/home/pengch-pku/project/EntanglementAI/Data_QCD/qcd_generation/QCD_HTbins_R03_Delphes}"
JET_R="${JET_R:-0.3}"
KEEP_HEPMC="${KEEP_HEPMC:-0}"
PARALLEL="${PARALLEL:-8}"
STRIP_HEPMC_WEIGHTS="${STRIP_HEPMC_WEIGHTS:-1}"

if [[ ! -x "${DELPHES_BIN}" ]]; then
  echo "DelphesHepMC2 not found at ${DELPHES_BIN}" >&2
  exit 1
fi
if [[ ! -f "${BASE_CARD}" ]]; then
  echo "Delphes card not found at ${BASE_CARD}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

CARD="${OUT_DIR}/delphes_card_CMS_R${JET_R//./}.tcl"
cp "${BASE_CARD}" "${CARD}"

awk -v r="${JET_R}" '
  $1 == "module" && $2 == "FastJetFinder" {mod = $3}
  $1 == "set" && $2 == "ParameterR" && (mod == "GenJetFinder" || mod == "FastJetFinder") {$3 = r}
  {print}
' "${CARD}" > "${CARD}.tmp"
mv "${CARD}.tmp" "${CARD}"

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

mapfile -t hepmc_files < <(find "${INPUT_BASE}" -type f -name "*pythia8_events.hepmc*" | sort)
if [[ "${#hepmc_files[@]}" -eq 0 ]]; then
  echo "No HepMC files found under ${INPUT_BASE}" >&2
  exit 1
fi

run_one() {
  local in_hepmc="$1"
  local base
  base=$(basename "${in_hepmc}")
  base=${base%.gz}
  base=${base%.hepmc}
  local out_root="${OUT_DIR}/${base}_delphes_R${JET_R//./}.root"
  if [[ -f "${out_root}" ]]; then
    echo "Skip existing ${out_root}" >&2
    return 0
  fi

  if [[ "${KEEP_HEPMC}" == "1" ]]; then
    local tmp_hepmc="${OUT_DIR}/${base}.hepmc"
    if [[ "${in_hepmc}" == *.gz ]]; then
      gzip -dc "${in_hepmc}" > "${tmp_hepmc}"
    else
      cp "${in_hepmc}" "${tmp_hepmc}"
    fi
    if [[ "${STRIP_HEPMC_WEIGHTS}" == "1" ]]; then
      awk 'BEGIN{OFS=" "} $1=="N"{next} $1=="E"{if(NF>=13){$13=0; if(NF>13){NF=13}}} {print}' "${tmp_hepmc}" | "${DELPHES_BIN}" "${CARD}" "${out_root}" -
    else
      "${DELPHES_BIN}" "${CARD}" "${out_root}" "${tmp_hepmc}"
    fi
  else
    if [[ "${in_hepmc}" == *.gz ]]; then
      if [[ "${STRIP_HEPMC_WEIGHTS}" == "1" ]]; then
        gzip -dc "${in_hepmc}" | awk 'BEGIN{OFS=" "} $1=="N"{next} $1=="E"{if(NF>=13){$13=0; if(NF>13){NF=13}}} {print}' | "${DELPHES_BIN}" "${CARD}" "${out_root}" -
      else
        gzip -dc "${in_hepmc}" | "${DELPHES_BIN}" "${CARD}" "${out_root}" -
      fi
    else
      if [[ "${STRIP_HEPMC_WEIGHTS}" == "1" ]]; then
        awk 'BEGIN{OFS=" "} $1=="N"{next} $1=="E"{if(NF>=13){$13=0; if(NF>13){NF=13}}} {print}' "${in_hepmc}" | "${DELPHES_BIN}" "${CARD}" "${out_root}" -
      else
        "${DELPHES_BIN}" "${CARD}" "${out_root}" "${in_hepmc}"
      fi
    fi
  fi
}

export -f run_one
export OUT_DIR DELPHES_BIN CARD JET_R KEEP_HEPMC STRIP_HEPMC_WEIGHTS

printf '%s\n' "${hepmc_files[@]}" | xargs -n 1 -P "${PARALLEL}" -I {} bash -c 'run_one "$@"' _ {}

echo "Delphes finished. Outputs under ${OUT_DIR}."
