#!/usr/bin/env bash
# Regenerate every committed output of spike S1b (WP-0.3). Run from the repository root:
#   bash spikes/s1b_spectral_sky_texture/run_all.sh [cpu|metal|probes|w3b|all]
# Wall time on an Apple M2: cpu ~75 min, metal ~10 min plus up to 11 x 120 s of compile timeouts,
# probes ~10 min, w3b ~6 min. Timings in the outputs are only meaningful if nothing else renders meanwhile.
# Render seeds are hashed from fixed base seeds (s1lib.derive_seeds, numpy SeedSequence) and are
# recorded in every JSON output; box filter and block_size 16 make CPU outputs bit-reproducible.
set -euo pipefail
P=spikes/s1b_spectral_sky_texture
RUN="uv run --project $P python $P"
what="${1:-all}"

if [[ "$what" == cpu || "$what" == all ]]; then
  for m in constant directional dome; do $RUN/a_sky_checks.py "$m" scalar_spectral 32 1024; done
  $RUN/a_sky_checks.py pyemitter scalar_spectral 32 256
  $RUN/a_sky_checks.py pyemitter scalar_spectral 32 256 --cases A2_nonsep,A3,A4_open --seed-offset 1000
  $RUN/a5_sky_basis.py constant scalar_spectral 32 1024
  $RUN/a5_sky_basis.py texdome scalar_spectral 32 1024
  $RUN/a5_sky_basis.py pyemitter scalar_spectral 32 128
  for m in chain bitplane geometry; do $RUN/b_material_checks.py "$m" scalar_spectral 16 1024; done
  $RUN/b_material_checks.py pytexture scalar_spectral 16 256
  $RUN/b5_mixed_pixel_noise.py 16 1024
  $RUN/b4_scaling.py scalar_spectral --timeout-s 900
fi

if [[ "$what" == metal || "$what" == all ]]; then
  for m in constant directional dome; do $RUN/a_sky_checks.py "$m" metal_ad_spectral 64 1024; done
  $RUN/a5_sky_basis.py constant metal_ad_spectral 64 1024
  $RUN/a5_sky_basis.py texdome metal_ad_spectral 64 1024
  # The Python emitter on Metal: one process per case, because kernel compilation can stall
  # (RESULT.md, A, "JIT variant"); a stalled case is recorded by a_metal_pyemitter_cases.py.
  $RUN/a_metal_pyemitter_cases.py --timeout-s 120
  for m in chain bitplane geometry pytexture; do $RUN/b_material_checks.py "$m" metal_ad_spectral 16 1024; done
  $RUN/b4_scaling.py metal_ad_spectral --timeout-s 300
fi

if [[ "$what" == probes || "$what" == all ]]; then
  $RUN/a0_probes.py --metal-timeout-s 120
  $RUN/c_recommended.py
  $RUN/summarize.py
fi

if [[ "$what" == w3b || "$what" == all ]]; then
  # WP-0.3b: noise model, renders, numerics and scaling (about 6 min on an Apple M2, CPU only)
  $RUN/w3b_noise_model.py 16
  $RUN/w3b_noise_renders.py 16
  $RUN/w3b_numerics.py
  $RUN/w3b_renders.py radius parallax tilt blend bilinear
  $RUN/w3b_texel_scaling.py
fi

# Slow tests (A2, A5, B2 and the WP-0.3b additions), 49 tests, about 3.5 minutes:
#   uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow
