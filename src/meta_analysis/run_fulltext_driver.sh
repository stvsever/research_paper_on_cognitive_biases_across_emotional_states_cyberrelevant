#!/bin/zsh
# Driver for the long, unattended part of Stage 18 round 2, in order:
#   1. 04_acquire_fulltext.py               open-access full text for every screened-in record
#                                           (codability order, resumable)
#   2. 04_acquire_fulltext.py --retry-transient   records whose failure was transient,
#      then --retry-pattern for PubMed Central pages that refused automated requests
#   3. 05_build_evidence_packets.py         evidence packets for the whole pool
#   4. _build_extraction_batches.py         full-text prefilter, extraction packets, batches of
#                                           about 60,000 packet tokens (codability order)
#
# Usage
#   zsh src/meta_analysis/run_fulltext_driver.sh                start detached (nohup), print the log path
#   zsh src/meta_analysis/run_fulltext_driver.sh --foreground   run in this shell
#
# The run can be stopped and restarted: step 1 skips every record that is already
# cached or already failed, so a restart continues where it stopped. caffeinate
# keeps the Mac from idle sleep while the driver runs (it ends with the driver).

set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
LOGDIR="$ROOT/src/review_stages/18_meta_analytic_calibration/outputs/_logs"
mkdir -p "$LOGDIR"

if [[ "${1:-}" != "--foreground" ]]; then
  LOG="$LOGDIR/driver_$(date +%Y%m%d_%H%M%S).log"
  nohup caffeinate -i zsh "$0" --foreground > "$LOG" 2>&1 &
  echo $! > "$LOGDIR/driver.pid"
  echo "driver started: pid $! | log $LOG"
  exit 0
fi

step() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }
run() {
  step "start: $*"
  "$PY" -u "$@"
  local rc=$?
  step "end (exit $rc): $*"
  return $rc
}

step "driver started in $ROOT (pid $$)"
run src/meta_analysis/04_acquire_fulltext.py --workers 32 || exit 1
run src/meta_analysis/04_acquire_fulltext.py --workers 16 --retry-transient || exit 1
# PubMed Central article pages that refused automated requests in the first pass
run src/meta_analysis/04_acquire_fulltext.py --workers 16 \
    --retry-pattern 'html:(pmc|www)\.ncbi\.nlm\.nih\.gov:(not_a_body|http_403)' || exit 1
run src/meta_analysis/05_build_evidence_packets.py || exit 1
run src/meta_analysis/_build_extraction_batches.py || exit 1
step "driver finished"
