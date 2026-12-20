#!/usr/bin/env bash
# Regenerates every committed output of spike S1 (WP-0.2), in order, with the exact commands used.
# Run from the repository root:  bash spikes/s1_mitsuba_swir/run_all.sh
# Each script's defaults equal the committed configuration; arguments are spelled out anyway.
# Metal steps need an Apple-silicon Mac; skip them elsewhere with SKIP_METAL=1.
# CPU outputs are bit-reproducible (box filter + fixed block_size, hashed seeds) except the
# wall-time fields; Metal outputs agree only to float32 rounding (RESULT.md, Q6).
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { echo "+ $*"; uv run --project spikes/s1_mitsuba_swir python "$@"; }
S=spikes/s1_mitsuba_swir

run $S/s00_quadrature_check.py                                  # outputs/00_quadrature_check.json
run $S/s01_variants.py                                          # outputs/01_variants.json
run $S/s02_mechanism.py scalar_spectral                         # outputs/02_mechanism_scalar_spectral.json
run $S/s03_pitfalls.py                                          # outputs/03_pitfalls.json
run $S/s03b_more_pitfalls.py scalar_spectral                    # outputs/03b_more_pitfalls.json
run $S/s04a_lambertian_plate.py scalar_spectral 32 4096         # outputs/04a_lambertian_scalar_spectral.{csv,json}
run $S/s04a_test_margin.py 50                                   # outputs/04a_test_margin.json
run $S/s04b_furnace.py scalar_spectral 256 1024 cube            # outputs/04b_furnace_scalar_spectral.{csv,json}
run $S/s04b_sphere_emitter_bias.py                              # outputs/04b_sphere_emitter_bias.json
run $S/s05_cost.py scalar_spectral                              # outputs/05_cost_*scalar_spectral*
run $S/s05b_stratified_bias_check.py scalar_spectral            # outputs/05b_stratified_bias_check.json
run $S/s06_determinism.py                                       # outputs/06_determinism.json (also runs Metal)
run $S/s07_mixed_pixel.py scalar_spectral                       # outputs/07_mixed_pixel_scalar_spectral.{csv,json}
run $S/s08_grid_aggregation.py scalar_spectral                  # outputs/08_grid_aggregation_scalar_spectral.json
run $S/s09_roulette.py scalar_spectral                          # outputs/09_roulette.json

if [[ "${SKIP_METAL:-0}" != "1" ]]; then
  run $S/s04a_lambertian_plate.py metal_ad_spectral 256 4096    # outputs/04a_lambertian_metal_ad_spectral.{csv,json}
  run $S/s04b_furnace.py metal_ad_spectral 256 1024 cube        # outputs/04b_furnace_metal_ad_spectral.{csv,json}
  run $S/s05_cost.py metal_ad_spectral                          # outputs/05_cost_*metal_ad_spectral*
fi

echo "+ slow tests"
uv run --project spikes/s1_mitsuba_swir pytest spikes/s1_mitsuba_swir/tests -m slow
