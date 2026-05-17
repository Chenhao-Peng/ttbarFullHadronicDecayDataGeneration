#!/usr/bin/env bash
set -uo pipefail

# One-shot generation of 1e6 pp -> ttbar events with MadSpin hadronic decays
# and Pythia+Delphes showering. Outputs under Data_ttbar/ttbar_generation_2 by default.
# Usage: ./generate_ttbar_chunk.sh [seed]

ENV_NAME="EnvForMadgraphForAIEntangle"
MG5_BIN="/home/pengch-pku/MG5_aMC_v2_9_26/bin/mg5_aMC"
BASE_DIR="${BASE_DIR:-/home/pengch-pku/project/EntanglementAI/Data_ttbar/ttbar_generation_2}"
# allow override to avoid clobbering existing samples; default to R=0.3 tag
PROCESS_NAME="${PROCESS_NAME:-ttbar_prod_R03}"
OUT_DIR="${BASE_DIR}/${PROCESS_NAME}"
RUN_NAME="${RUN_NAME:-run_01}"
NEVENTS="${NEVENTS:-1000000}"
SEED="${SEED:-$(date +%s)}"
# Delphes jet radius for FastJetFinder/GenJetFinder
JET_R="${JET_R:-0.3}"

if [[ $# -gt 0 ]]; then
  SEED="$1"
fi

if [[ ! -x "$MG5_BIN" ]]; then
  echo "MG5 executable not found at $MG5_BIN" >&2
  exit 1
fi

mkdir -p "$BASE_DIR"

if [[ -d "$OUT_DIR" ]]; then
  echo "Output directory $OUT_DIR already exists. Remove or rename it before running." >&2
  exit 1
fi

if command -v conda >/dev/null 2>&1; then
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
conda activate "$ENV_NAME"
# 强制将当前环境的 bin 放到 PATH 最前，避免调用到系统 python/f2py
export PATH="${CONDA_PREFIX}/bin:${PATH}"
set -u
else
  echo "conda not available; cannot activate $ENV_NAME" >&2
  exit 1
fi

echo "Generating ttbar sample with ${NEVENTS} events (seed ${SEED})..."

MG5_CMD=$(mktemp)
cleanup() { rm -f "$MG5_CMD"; }
trap cleanup EXIT

cat > "$MG5_CMD" <<EOF
import model sm
define p = g u c d s u~ c~ d~ s~
generate p p > t t~
output ${OUT_DIR}
set automatic_html_opening False
launch ${OUT_DIR}
shower=OFF
madspin=OFF
detector=OFF
done
set nevents ${NEVENTS}
0
EOF

"$MG5_BIN" "$MG5_CMD"

cat > "${OUT_DIR}/Cards/madspin_card.dat" <<'EOF'
set max_weight_ps_point 400 
set spinmode onshell
define j = u u~ d d~ s s~ c c~
decay t  > b w+, w+ > j j
decay t~ > b~ w-, w- > j j
launch
EOF

pushd "$OUT_DIR" >/dev/null

echo "Decaying events with MadSpin..."
./bin/madevent <<EOF
decay_events ${RUN_NAME}
done
EOF

# Patch Delphes card to use desired R for FastJetFinder/GenJetFinder (leave fat jets untouched)
DELPHES_CARD="${OUT_DIR}/Cards/delphes_card.dat"
DELPHES_DEFAULT="${OUT_DIR}/Cards/delphes_card_default.dat"
patched_any=false
for card in "$DELPHES_CARD" "$DELPHES_DEFAULT"; do
  if [[ -f "$card" ]]; then
    perl -0777 -i -pe 's/(module\\s+FastJetFinder\\s+FastJetFinder\\b.*?set\\s+ParameterR\\s+)\\S+/$1'"${JET_R}"'/s' "$card"
    perl -0777 -i -pe 's/(module\\s+FastJetFinder\\s+GenJetFinder\\b.*?set\\s+ParameterR\\s+)\\S+/$1'"${JET_R}"'/s' "$card"
    patched_any=true
    echo "Set Delphes FastJetFinder/GenJetFinder ParameterR=${JET_R} in ${card}"
  fi
done
if [[ "$patched_any" != "true" ]]; then
  echo "Warning: Delphes card not found at ${DELPHES_CARD} or ${DELPHES_DEFAULT}, skipping R patch" >&2
fi

echo "Running shower (pythia+delphes)..."
./bin/madevent <<EOF
shower ${RUN_NAME}_decayed_1
3
EOF

popd >/dev/null

echo "Done. Check ${OUT_DIR}/Events/${RUN_NAME}_decayed_1 for outputs."
