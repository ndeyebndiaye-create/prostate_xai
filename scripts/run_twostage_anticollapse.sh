#!/usr/bin/env bash
# ==============================================================================
# Two-Stage Anti-Collapse Execution Pipeline (Stage 1 MRI-only -> Stage 2 Fusion)
# Projet : Prostate XAI — Mémoire AIMS Sénégal
#
# Usage:
#   bash scripts/run_twostage_anticollapse.sh [--sync_to_drive]
#
# Prerequisites:
#   - .env configured with DATA_ROOT pointing to PI-CAI data (or DATA_ROOT env var)
#   - .venv activated (or python in .venv/bin/python)
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

SYNC_FLAG=""
if [[ "${1:-}" == "--sync_to_drive" ]]; then
  SYNC_FLAG="--sync_to_drive"
fi

# Verify DATA_ROOT is configured and reachable before starting GPU training
"${PYTHON_BIN}" -c "
from src.config import DATA_ROOT
from src.data.picai_paths import find_complete_patients
assert DATA_ROOT.exists(), f'DATA_ROOT introuvable : {DATA_ROOT}'
complete, incomplete = find_complete_patients(DATA_ROOT)
assert len(complete) > 0, f'Aucun patient complet trouvé dans {DATA_ROOT}'
print(f'[Pre-flight OK] DATA_ROOT={DATA_ROOT} | patients complets={len(complete)} | incomplets={len(incomplete)}')
"

export TRITON_DEFAULT_FP_FUSION=1

echo "================================================================="
echo " [Stage 1/2] MRI-Only Hi-Res Pre-Training (128x128x20)"
echo " Config: configs/phase4_cross_attention_hires.yaml"
echo "================================================================="
"${PYTHON_BIN}" -m src.training.train_cross_attention \
  --config configs/phase4_cross_attention_hires.yaml \
  ${SYNC_FLAG}

echo "================================================================="
echo " [Stage 2/2] Two-Stage Multimodal Fusion (Differential LR + Aux MRI Loss)"
echo " Config: configs/phase5_c7_hires_twostage.yaml"
echo "================================================================="
"${PYTHON_BIN}" -m src.training.train_cross_attention \
  --config configs/phase5_c7_hires_twostage.yaml \
  ${SYNC_FLAG}

echo "================================================================="
echo " Two-Stage Anti-Collapse terminé avec succès !"
echo " Prochaines étapes d'évaluation :"
echo "   ${PYTHON_BIN} -m scripts.evaluate_calibration_and_metrics"
echo "   ${PYTHON_BIN} -m scripts.run_statistical_analysis"
echo "================================================================="
