#!/usr/bin/env bash
# Regenerate every committed output of spike S1c (WP-0.4). Run from the repository root:
#   bash spikes/s1c_common_random_numbers/run_all.sh [metal|cpu|all]
# Wall time on an Apple M2 (other processes share the machine): metal ~15 min, cpu ~50 min (CPU q2 at 256 spp x 64 seeds only; a 1024-spp CPU run was dropped as redundant with Metal).
# Seeds are hashed with numpy SeedSequence from the base seeds in each script and recorded in every JSON.
set -euo pipefail
P=spikes/s1c_common_random_numbers
RUN="mise exec -- uv run --project $P python $P"
what="${1:-all}"

if [[ "$what" == metal || "$what" == all ]]; then
  $RUN/q1_paths.py metal_ad_mono
  for map in B2 B1; do for samp in independent stratified; do for spp in 256 1024; do
    $RUN/q2_noise.py metal_ad_mono $map 64 $spp --sampler $samp
    $RUN/q2_spectral.py $map 64 $spp --sampler $samp
  done; done; done
  # contiguous 64-band comparison at equal samples per band (spectral: 4096 spp = 256 x 64 / 4 hero wavelengths)
  $RUN/q2_noise.py metal_ad_mono B2 16 256 --n-bands 64
  $RUN/q2_spectral.py B2 16 256 --n-bands 64
  $RUN/q2_spectral.py B2 16 4096 --n-bands 64
  $RUN/q3_groove.py metal_ad_mono 32 512
  $RUN/q5_sources.py metal_ad_mono
  $RUN/q7_limits.py metal_ad_mono
  $RUN/q6_cost.py metal_ad_mono
  $RUN/q6_cost.py metal_ad_spectral || true   # may fail to compile with many channels; the failure is recorded in the JSON where possible
fi

if [[ "$what" == cpu || "$what" == all ]]; then
  $RUN/q1_paths.py scalar_rgb
  $RUN/q2_noise.py scalar_rgb B2 64 256
  $RUN/q3_groove.py scalar_rgb 16 256
  $RUN/q5_sources.py scalar_rgb
  $RUN/q5_units.py
  $RUN/q7_limits.py scalar_rgb
  $RUN/q6_cost.py scalar_rgb
  $RUN/q6_cost.py scalar_spectral
fi

$RUN/q2_prediction.py
$RUN/q4_compare.py
