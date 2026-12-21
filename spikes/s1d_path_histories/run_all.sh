#!/usr/bin/env bash
# Regenerate outputs/. "accuracy" (default) is insensitive to machine load; "timing" (q7, q9
# instances) should be run on a quiet machine. The scripts need Metal. About 25 minutes in total,
# most of it q1_bias.
set -euo pipefail
cd "$(dirname "$0")"
run() { uptime; mise exec -- uv run --locked python "$@"; }
case "${1:-accuracy}" in
  accuracy)
    for script in q1_unbiased q1_groove_and_units q5_gloss q6_truth q9_textures q3_memory q4_depth; do
      run "$script.py"
    done
    run q1_bias.py 384 64 128
    ;;
  timing)
    run q7_cost.py
    run q9_instances.py
    ;;
  *) echo "usage: run_all.sh [accuracy|timing]" >&2; exit 2 ;;
esac
