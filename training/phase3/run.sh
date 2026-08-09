#!/usr/bin/env bash
# Phase 3 driver. Default (no args) runs the whole pipeline; subcommands let you
# do one piece at a time.
#
#   ./run.sh              preflight -> augment (if needed) -> train -> tail
#   ./run.sh augment      build train_aug only
#   ./run.sh train        launch training only (detached)
#   ./run.sh status       progress, GPU, latest eval
#   ./run.sh logs         follow the log
#   ./run.sh plot         rebuild plots (safe to run mid-training)
#   ./run.sh stop         stop the training run
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"
PY=../.venv/bin/python
DATA=$($PY -c "import json;print(json.load(open('config.json'))['data_dir'])")
RUN=$($PY -c "import json;print(json.load(open('config.json'))['run_name'])")
OUT=$($PY -c "import json;print(json.load(open('config.json'))['out_dir'])")
RUNDIR="$OUT/$RUN"
PIDFILE=".train.pid"
LOG="train.log"

c_red=$'\033[31m'; c_grn=$'\033[32m'; c_ylw=$'\033[33m'; c_off=$'\033[0m'
say() { printf '%s\n' "$*"; }
die() { printf '%s%s%s\n' "$c_red" "$*" "$c_off" >&2; exit 1; }
ok()  { printf '%s  ok%s  %s\n' "$c_grn" "$c_off" "$*"; }

running() { [[ -f $PIDFILE ]] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; }

preflight() {
  say "── preflight ─────────────────────────────────────────────"
  [[ -x $PY ]] || die "no interpreter at $PY"
  ok "python $($PY -V 2>&1 | cut -d' ' -f2)"

  $PY -c "import torch;assert torch.cuda.is_available()" 2>/dev/null \
    || die "CUDA not available"
  ok "gpu $($PY -c 'import torch;print(torch.cuda.get_device_name(0))')"

  for f in train.parquet val.parquet test.parquet; do
    [[ -f "$DATA/$f" ]] || die "missing $DATA/$f -- run Phase 1 first"
  done
  ok "phase 1 data present"

  # The imputation gate is checked HERE too, not just inside train.py, so it
  # fires before you spend 15 minutes building train_aug.
  $PY - <<'EOF' || exit 1
import json, sys
c = json.load(open("config.json"))
if c.get("missing_policy") == "impute_3.0" and not c.get("ack_high_imputation"):
    sys.stderr.write(
        "\n\033[31mSTOP: seniority_fit is 34.1% null and would be imputed to 3.0.\033[0m\n"
        "That is ~7x the 5% bar in spec 4.1, and the missingness is non-random\n"
        "(68.8% missing in hard_low vs 5.5% in high), so the imputed rows sit in\n"
        "one region of the input space. Expect a deceptively low MSE next to a\n"
        "low correlation on that head.\n\n"
        "Edit config.json and pick one:\n"
        '  "missing_policy": "mask"        <- recommended, trains on real labels only\n'
        '  "ack_high_imputation": true     <- proceed as specified\n\n')
    sys.exit(1)
print(f"  \033[32m  ok\033[0m  missing_policy={c['missing_policy']} "
      f"ack={c.get('ack_high_imputation')}")
print(f"  \033[32m  ok\033[0m  max_len={c['max_len']} batch={c['batch_size']}x{c['grad_accum']} "
      f"epochs={c['epochs']} eval_every={c['eval_every']}")
EOF

  local free_gb
  free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  [[ $free_gb -ge 15 ]] || die "only ${free_gb}G free; train_aug needs ~10G"
  ok "${free_gb}G disk free"

  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ $used -gt 2000 ]]; then
    printf '%s  !!%s  %sMiB already in use on the GPU\n' "$c_ylw" "$c_off" "$used"
  fi
  say ""
}

do_augment() {
  local arrow="$DATA/train_aug.arrow"
  if [[ -f $arrow && $arrow -nt "$DATA/train.parquet" ]]; then
    ok "train_aug.arrow exists and is newer than train.parquet -- skipping"
    say "    (delete it or run './run.sh augment --force' to rebuild)"
    return
  fi
  say "── augment (~15 min, writes ~10 GB) ──────────────────────"
  $PY augment.py
  say ""
}

do_train() {
  running && die "training already running (pid $(cat $PIDFILE)); './run.sh stop' first"
  [[ -f "$DATA/train_aug.arrow" ]] || die "train_aug.arrow missing -- run './run.sh augment'"
  mkdir -p "$RUNDIR"
  say "── train ─────────────────────────────────────────────────"
  nohup $PY train.py > "$LOG" 2>&1 &
  echo $! > $PIDFILE
  say "launched pid $(cat $PIDFILE), logging to $LOG"
  say "detached: safe to close this shell. './run.sh status' any time."
  say ""
  sleep 5
  running || { say "${c_red}exited immediately:${c_off}"; tail -30 "$LOG"; exit 1; }
}

case "${1:-all}" in
  all)
    preflight; do_augment; do_train
    say "── following log (Ctrl-C stops watching, NOT training) ───"
    tail -f "$LOG"
    ;;
  augment)
    [[ "${2:-}" == "--force" ]] && rm -f "$DATA"/train_aug.*
    preflight; do_augment
    ;;
  train)   preflight; do_train; tail -f "$LOG" ;;
  logs)    tail -f "$LOG" ;;
  plot)    $PY plot.py "$RUNDIR"; say "-> $RUNDIR/*.png" ;;
  status)
    if running; then
      say "${c_grn}running${c_off}  pid $(cat $PIDFILE)  elapsed $(ps -o etime= -p "$(cat $PIDFILE)" | tr -d ' ')"
    else
      say "not running"
    fi
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu \
               --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'
    [[ -f $LOG ]] && { say ""; grep -E '^\[(step|done|plan)' "$LOG" | tail -6; }
    [[ -f "$RUNDIR/results.json" ]] && say "" && say "results.json written -- run finished"
    ;;
  stop)
    running || die "not running"
    kill "$(cat $PIDFILE)"; sleep 3
    running && kill -9 "$(cat $PIDFILE)" 2>/dev/null || true
    rm -f $PIDFILE; say "stopped"
    ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
