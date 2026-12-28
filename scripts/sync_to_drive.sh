#!/usr/bin/env bash
# Non-destructive backup of results/, logs/, docs journal, and checkpoints/ to Google Drive.
# Uses `rclone copy` (never deletes existing Drive backups) with rate-limit-safe flags.
#
# Usage:
#   bash scripts/sync_to_drive.sh                 # sync results, logs, journal, and best.pt checkpoints
#   bash scripts/sync_to_drive.sh --include-last  # also copy last.pt optimizer checkpoints

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_BASE="${RCLONE_BACKUP_REMOTE:-gdrive_thesis:thesis_data/prostate_xai_backups}"
CKPT_LOCAL="${RUN_OUTPUT_ROOT:-$REPO_ROOT}/checkpoints"
INCLUDE_LAST="${1:-}"

RCLONE_FLAGS=(
  --transfers 4
  --checkers 4
  --tpslimit 5
  --tpslimit-burst 5
  --drive-chunk-size 64M
  --retries 5
)

echo "[sync_to_drive] Sauvegarde vers ${REMOTE_BASE}..."

if [[ -d "${REPO_ROOT}/results" ]]; then
  rclone copy "${REPO_ROOT}/results" "${REMOTE_BASE}/results" "${RCLONE_FLAGS[@]}"
  echo "  ✓ results/ sauvegardé"
fi

if [[ -d "${REPO_ROOT}/logs" ]]; then
  rclone copy "${REPO_ROOT}/logs" "${REMOTE_BASE}/logs" "${RCLONE_FLAGS[@]}"
  echo "  ✓ logs/ sauvegardé"
fi

if [[ -f "${REPO_ROOT}/docs/JOURNAL_AUDIT_P0_P1_ET_ANTICOLLAPSE.md" ]]; then
  rclone copy "${REPO_ROOT}/docs/JOURNAL_AUDIT_P0_P1_ET_ANTICOLLAPSE.md" "${REMOTE_BASE}/docs" "${RCLONE_FLAGS[@]}"
  echo "  ✓ docs/JOURNAL_AUDIT_P0_P1_ET_ANTICOLLAPSE.md sauvegardé"
fi

if [[ -d "${REPO_ROOT}/docs/figures" ]]; then
  rclone copy "${REPO_ROOT}/docs/figures" "${REMOTE_BASE}/docs/figures" --include "*.png" "${RCLONE_FLAGS[@]}"
  echo "  ✓ docs/figures/ sauvegardé"
fi

if [[ -d "${CKPT_LOCAL}" ]] && [[ -n "$(find "${CKPT_LOCAL}" -name '*.pt' -print -quit 2>/dev/null)" ]]; then
  if [[ "${INCLUDE_LAST}" == "--include-last" ]]; then
    rclone copy "${CKPT_LOCAL}" "${REMOTE_BASE}/checkpoints" --include "**/*.pt" "${RCLONE_FLAGS[@]}"
  else
    rclone copy "${CKPT_LOCAL}" "${REMOTE_BASE}/checkpoints" --include "**/best.pt" "${RCLONE_FLAGS[@]}"
  fi
  echo "  ✓ checkpoints/ sauvegardé (${CKPT_LOCAL})"
else
  echo "  - aucun nouveau checkpoint local dans ${CKPT_LOCAL}"
fi

echo "[sync_to_drive] Sauvegarde Google Drive terminée."
