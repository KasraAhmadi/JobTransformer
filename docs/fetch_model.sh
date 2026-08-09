#!/usr/bin/env bash
# Fetch the large artifacts from Google Drive into the right paths.
#
#   bash docs/fetch_model.sh            # the checkpoint only (722 MB) -- enough for the playground
#   bash docs/fetch_model.sh --data     # + the two files needed to retrain (1.4 GB)
#   bash docs/fetch_model.sh --check    # verify what is already on disk, download nothing
#
# Why not plain wget/curl on the share link: anything over ~100 MB triggers
# Google's "can't scan this file for viruses" interstitial, and a naive fetch
# silently writes that 2.4 KB HTML page to best.pt. The real endpoint is
# drive.usercontent.google.com with confirm=t, which is what this uses.
#
# Every file is checksum-verified after download and deleted on mismatch, so a
# truncated transfer can never masquerade as a working checkpoint.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# destination path : Drive file id : sha256 : label
MODEL=(
  "training/phase5/runs/phase5_seed42/best.pt:10fPdguZDHaxvukJSwXBN-tBjTAY0zIjX:60d8764e4fddde3d08744f475a9c074429779e208e7e7e20245175b221439e1f:phase 5 checkpoint (722 MB)"
)
DATA=(
  "llm_judge/data_store/pairs/pairs.full.jsonl.gz:1Qf6Z1tChgHsRMXfHkg-8Q5i6MGnCJjqB:aeecefb09f6ea4764f2649f88796807075a5d12045117360ecf2439b3d5e4aa4:pairs, full text  (1.4 GB)"
  "llm_judge/data_store/pairs/judge_results_score_only.fast.jsonl.gz:1DY_NLN6jlY4ujMLOkxkYfe9ICyOtBwkW:f2728ee63a1e006b208234aa312cd717ca264ac92553f709f023af1984837257:judge labels     (37 MB)"
)

ITEMS=("${MODEL[@]}")
CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --data|--all) ITEMS+=("${DATA[@]}") ;;
    --check)      CHECK_ONLY=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

sha_of() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }

rc=0
for item in "${ITEMS[@]}"; do
  IFS=: read -r dest id want label <<< "$item"

  if [[ -f "$dest" ]]; then
    if [[ "$(sha_of "$dest")" == "$want" ]]; then
      echo "ok       $label"
      echo "         $dest"
      continue
    fi
    echo "MISMATCH $label -- on disk but checksum differs"
    [[ "$CHECK_ONLY" == 1 ]] && { rc=1; continue; }
    echo "         re-downloading"
  elif [[ "$CHECK_ONLY" == 1 ]]; then
    echo "MISSING  $label"
    echo "         $dest"
    rc=1
    continue
  fi

  mkdir -p "$(dirname "$dest")"
  echo "fetch    $label"
  # --location follows the redirect chain; confirm=t skips the virus-scan page
  curl --fail --location --progress-bar \
       "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t" \
       -o "$dest.part"

  got="$(sha_of "$dest.part")"
  if [[ "$got" != "$want" ]]; then
    echo "         CHECKSUM FAILED" >&2
    echo "         expected $want" >&2
    echo "         got      $got" >&2
    if head -c 15 "$dest.part" | grep -q "<!DOCTYPE html"; then
      echo "         (that is Google's interstitial, not the file -- the share" >&2
      echo "          link may have been revoked or set back to private)" >&2
    fi
    rm -f "$dest.part"
    rc=1
    continue
  fi
  mv "$dest.part" "$dest"
  echo "         verified -> $dest"
done

echo
if [[ "$rc" == 0 ]]; then
  echo "all present and verified"
else
  echo "some artifacts are missing or failed verification" >&2
fi
exit "$rc"
