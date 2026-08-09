#!/usr/bin/env bash
# End-to-end check of the resume/JD judging path on a tiny sample.
# Assumes ./scripts/serve.sh is already running (or run_pairs_fast.sh started it).
#
# Judges samples/judge_input.smoke.jsonl and prints the verdicts. Use this after
# any change to templates/resume_jd_fit.yaml or judge/ before committing a
# 874k-pair run to the GPU.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python

if ! curl -fsS "http://127.0.0.1:8000/v1/models" >/dev/null 2>&1; then
  echo "no judge server on 127.0.0.1:8000 -- start it with ./scripts/serve.sh"
  exit 1
fi

$PY -m judge.runner \
  --template resume_jd_fit \
  --input samples/judge_input.smoke.jsonl \
  "$@"
