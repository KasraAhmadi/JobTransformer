#!/usr/bin/env bash
# Download every HuggingFace source dataset, with retry/backoff.
#
# Anonymous Hub access is capped at 500 API requests per 300s window; a run that
# touches several repos can trip it and fail mid-download. Each repo is retried
# with a widening delay, and `hf download` resumes rather than restarting, so a
# retry costs only the bytes not already fetched.
#
# Setting HF_TOKEN raises the limit substantially and is worth doing:
#   export HF_TOKEN=hf_...
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

TARGETS=(
  # -- paired / small
  "callmeech/resume-score-details|resume-score-details"
  "facehuggerapoorv/resume-jd-match|resume-jd-match"
  "NxtGenIntern/job_titles_and_descriptions|job_titles_and_descriptions"
  "jacob-hugging-face/job-descriptions|job-descriptions"
  # -- large scraped job descriptions
  "ryang2/linkedin-job-scrape|linkedin-job-scrape"
  "lang-uk/recruitment-dataset-job-descriptions-english|lang-uk-job-descriptions"
  "xanderios/linkedin-job-postings|linkedin-job-postings"
  # -- large resume / candidate profile sets
  "lang-uk/recruitment-dataset-candidate-profiles-english|lang-uk-candidate-profiles"
  "InferencePrince555/Resume-Dataset|resume-dataset-32k"
)

fail=0
for entry in "${TARGETS[@]}"; do
  slug="${entry%%|*}"
  name="${entry##*|}"
  ok=0
  for attempt in 1 2 3 4 5; do
    if .venv/bin/hf download "$slug" --repo-type dataset --local-dir "raw/$name" >/dev/null 2>"/tmp/hf_err_$name"; then
      ok=1
      break
    fi
    if grep -q "429\|rate limit" "/tmp/hf_err_$name" 2>/dev/null; then
      wait=$((attempt * 45))
      echo "  $name: rate limited, retrying in ${wait}s (attempt $attempt/5)"
      sleep "$wait"
    else
      echo "  $name: error -- $(tail -2 "/tmp/hf_err_$name" | head -1)"
      sleep 10
    fi
  done
  if [ "$ok" = 1 ]; then
    echo "OK   $name  ($(du -sh "raw/$name" | cut -f1))"
  else
    echo "FAIL $name"
    fail=1
  fi
done
exit "$fail"
