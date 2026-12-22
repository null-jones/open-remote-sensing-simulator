#!/bin/sh
# Every measurement of RESULT.md, one process at a time; about 15 minutes of CPU time on an M2.
#   spikes/rust-core/run_all.sh WORK [stages|memory|growth|instances|ground|parts NAME]
# Needs ORSS_OPENSPECLIB_DIR and ORSS_ASSET_LIBRARY; `instances` needs the `render` extra
# (Mitsuba) and `ground` a Rust toolchain.
set -eu
here=$(dirname "$0"); work=$1; out=$work/results; mkdir -p "$out"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python=${PYTHON:-python}
m() { file=$1; shift; "$python" "$here/measure.py" "$work" "$@" | tail -1 >> "$out/$file.jsonl"; }
stages() {
  for s in car_park_demo worn_car_park lawn terrain; do m stages $s --rows 128 --cols 128 --spp 64; done
}
memory() {
  for s in car_park_demo worn_car_park lawn terrain; do m memory $s --rows 128 --cols 128 --spp 64 --memory; done
}
growth() {
  for spp in 16 32 64 128; do m samples worn_car_park --rows 128 --cols 128 --spp $spp; done
  for n in 64 128 256; do m pixels worn_car_park --rows $n --cols $n --spp 16; done
  m bands lawn --rows 128 --cols 128 --spp 16
  m bands lawn --rows 128 --cols 128 --spp 16 --spectrometer
}
instances() {
  for a in "flat 12" "boxes 12" "mitsuba 12" "boxes 200" "mitsuba 200" "mitsuba 2000"; do
    # shellcheck disable=SC2086
    "$python" "$here/two_level.py" "$work" $a | tail -1 >> "$out/instances.jsonl"
  done
}
ground() {
  cargo build --release --offline --manifest-path "$here/ground/Cargo.toml"
  "$python" "$here/ground_compare.py" "$work" > "$out/ground.json"
}
parts() { "$python" "$here/growth.py" "$work" "$@"; }
case ${2:-all} in
  stages) stages ;;
  memory) memory ;;
  growth) growth ;;
  instances) instances ;;
  ground) ground ;;
  parts) shift 2; parts "$@" ;;
  all) stages; memory; growth; instances; ground; for p in layers triangles objects locks; do parts $p > "$out/$p.json"; done ;;
esac
