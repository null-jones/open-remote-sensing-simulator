#!/bin/sh
# Every measurement of RESULT.md. Usage: ./run_all.sh NEW_SCRATCH_DIRECTORY
# About ten minutes on a busy machine; uses one thread and about 2 GB.
set -eu
cd "$(dirname "$0")"
work="$1"
python="$PWD/../../.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$work/files"
"$python" lift_limits.py "$work/lifted"
run() { nice -n 10 "$python" "$@"; }
export PYTHONPATH="$work/lifted"
for count in 1000 5000 50000; do
  for kind in boxes houses; do
    run measure_document.py write "$kind" "$count" "$work/files/$kind$count.yaml"
    view=""
    [ "$count" = 50000 ] && [ "$kind" = houses ] && view="--no-view"
    run measure_document.py "$work/files/$kind$count.yaml" $view
  done
done
for count in 5000 50000 200000; do
  run measure_table.py "$count" "$work/files"
  run measure_scatter.py random "$count"
  run measure_scatter.py rows "$count"
done
run measure_table.py 200000 "$work/files" 3 # crowns that meet
run measure_outlines.py 8000 "$work/files"
run measure_outlines.py 50000 "$work/files"
run measure_scatter.py random 2000 5000
run try_obstacle_index.py 2000 5000
run try_obstacle_index.py 20000 8000
unset PYTHONPATH # today's limits from here on
run measure_scatter.py random 5000
run measure_scatter.py random 2000 2900
run measure_project.py boxes 5000 "$work/files"
run measure_project.py houses 5000 "$work/files"
