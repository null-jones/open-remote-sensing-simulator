#!/usr/bin/env bash
# Regenerate every committed output of spike S1b (WP-0.3). Run from the repository root:
#   bash spikes/s1b_spectral_sky_texture/run_all.sh [cpu|metal|probes|all]
# Wall time on an Apple M2: cpu ~60 min, metal ~15 min (plus up to 11 x 180 s of timeouts), probes ~10 min.
# Timings in the outputs are only meaningful if nothing else is rendering at the same time.
set -euo pipefail
P=spikes/s1b_spectral_sky_texture
RUN="uv run --project $P python $P"
what="${1:-all}"

if [[ "$what" == cpu || "$what" == all ]]; then
  for m in constant directional dome; do $RUN/a_sky_checks.py "$m" scalar_spectral 32 1024; done
  $RUN/a_sky_checks.py pyemitter scalar_spectral 32 256
  $RUN/a_sky_checks.py pyemitter scalar_spectral 32 256 --cases A2_nonsep,A3,A4_open --seed-offset 1000
  for m in chain bitplane geometry; do $RUN/b_material_checks.py "$m" scalar_spectral 16 1024; done
  $RUN/b_material_checks.py pytexture scalar_spectral 16 256
  $RUN/b4_scaling.py scalar_spectral --timeout-s 900
fi

if [[ "$what" == metal || "$what" == all ]]; then
  for m in constant directional dome; do $RUN/a_sky_checks.py "$m" metal_ad_spectral 64 1024; done
  # The Python emitter on Metal: one process per case, because kernel compilation can stall
  # (see RESULT.md, A, "JIT variants"); a stalled case is recorded by a_metal_pyemitter_cases.py.
  $RUN/a_metal_pyemitter_cases.py --timeout-s 180
  for m in chain bitplane geometry pytexture; do $RUN/b_material_checks.py "$m" metal_ad_spectral 16 1024; done
  $RUN/b4_scaling.py metal_ad_spectral --timeout-s 300
fi

if [[ "$what" == probes || "$what" == all ]]; then
  $RUN/a0_probes.py --metal-timeout-s 120
  $RUN/c_recommended.py
  $RUN/summarize.py
fi

# Slow tests (A2 and B2 at low sample counts), about 3 minutes:
#   uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow
