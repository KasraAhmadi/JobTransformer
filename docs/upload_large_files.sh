#!/usr/bin/env bash
# Upload the artifacts that are too big for git to an rclone remote.
#
#   bash docs/upload_large_files.sh gdrive:JobTransformer          # tiers 1+2 (2.2 GB)
#   TIERS=all bash docs/upload_large_files.sh gdrive:JobTransformer # + old checkpoints (3.6 GB)
#
# One-time setup, since neither rclone nor a Drive client ships on this box:
#   curl https://rclone.org/install.sh | sudo bash
#   rclone config     # interactive; create a remote of type "drive"
#
# Checkpoints are renamed on upload (best.pt -> phase5_best.pt) because three
# files called best.pt in one Drive folder is a trap.
set -euo pipefail

REMOTE="${1:-}"
if [[ -z "$REMOTE" ]]; then
  echo "usage: bash docs/upload_large_files.sh <rclone-remote:path>" >&2
  exit 2
fi
command -v rclone >/dev/null || { echo "rclone not installed -- see docs/LARGE_FILES.md" >&2; exit 1; }

# Check the remote EXISTS before announcing a 2 GB upload. rclone only reports a
# missing config section once it tries the first file, which reads as a transfer
# failure rather than "you never ran rclone config".
REMOTE_NAME="${REMOTE%%:*}"
if ! rclone listremotes 2>/dev/null | grep -qx "${REMOTE_NAME}:"; then
  echo "rclone has no remote called '${REMOTE_NAME}'." >&2
  echo >&2
  echo "Configure one first:" >&2
  echo "    rclone config" >&2
  echo "      n) new remote   name> ${REMOTE_NAME}   Storage> drive" >&2
  echo "      leave client_id/client_secret blank, scope> 3 (drive.file)" >&2
  echo "      'Use auto config?' -> N   (this box has no browser)" >&2
  echo >&2
  echo "Currently configured: $(rclone listremotes 2>/dev/null | tr '\n' ' ' || echo none)" >&2
  exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# local path : name to store it under
TIER12=(
  "llm_judge/data_store/pairs/pairs.full.jsonl.gz:pairs.full.jsonl.gz"
  "llm_judge/data_store/pairs/judge_results_score_only.fast.jsonl.gz:judge_results_score_only.fast.jsonl.gz"
  "training/phase5/runs/phase5_seed42/best.pt:phase5_best.pt"
)
TIER3=(
  "training/phase4/runs/phase4_seed42/best.pt:phase4_best.pt"
  "training/phase3/runs/phase3_seed42/best.pt:phase3_best.pt"
  "llm_judge/data_store/pairs/pairs.ids.jsonl:pairs.ids.jsonl"
)

ITEMS=("${TIER12[@]}")
[[ "${TIERS:-}" == "all" ]] && ITEMS+=("${TIER3[@]}")

missing=0
for item in "${ITEMS[@]}"; do
  src="${item%%:*}"
  [[ -f "$src" ]] || { echo "MISSING: $src"; missing=1; }
done
[[ "$missing" == 0 ]] || { echo "refusing to start with missing files" >&2; exit 1; }

total=$(du -ch $(for i in "${ITEMS[@]}"; do echo "${i%%:*}"; done) | tail -1 | cut -f1)
echo "uploading ${#ITEMS[@]} files ($total) to $REMOTE"

for item in "${ITEMS[@]}"; do
  src="${item%%:*}"
  dst="${item##*:}"
  echo "  -> $dst"
  rclone copyto --progress "$src" "$REMOTE/$dst"
done

echo
echo "done. verify locally with:  sha256sum -c docs/SHA256SUMS.txt"
echo "then record the share links in docs/LARGE_FILES.md"
