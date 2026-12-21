"""Shared fixtures for the S1c slow tests. Every test file is marked ``slow``; run with ``-m slow``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SPIKE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPIKE))

import crn  # noqa: E402

crn.set_variant(crn.CPU_VARIANT)


def run_spike_script(args: list[str], out_dir: Path) -> None:
    """Run a spike script in its own process (a process holds one Mitsuba variant), outputs redirected to out_dir."""
    env = {"S1C_OUTPUT_DIR": str(out_dir), "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, str(SPIKE / args[0]), *args[1:]], check=True, env=env, cwd=SPIKE, capture_output=True)


@pytest.fixture(scope="session")
def mixed_pixel_runs(tmp_path_factory):
    """24 hashed seeds, 128 spp, S1b's B2 scene: per-seed band values by the monochrome method (this process, CPU ``scalar_rgb``)
    and by the hero-wavelength ``scalar_spectral`` render (subprocess, same seeds)."""
    import numpy as np

    import q2_noise as Q
    import s1lib

    n_seeds, spp = 24, 128
    out = tmp_path_factory.mktemp("s1c")
    run_spike_script(["q2_spectral.py", "B2", str(n_seeds), str(spp)], out)
    spectral = dict(np.load(out / f"q2_scalar_spectral_B2_independent_{spp}.npz"))
    import json

    spectral_stats = json.loads((out / f"q2_scalar_spectral_B2_independent_{spp}.json").read_text())

    bs = crn.bandset()
    grid = crn.grid_nm(bs)
    amat = crn.assembly_matrix(bs, grid, s1lib.solar_like_irradiance_spectrum())
    nodes = np.nonzero(np.abs(amat).sum(axis=0) > 0)[0]
    scene, params, case, present = crn.mixed_pixel_scene("B2", "independent")
    sp = crn.library()
    seeds = s1lib.derive_seeds(Q.BASE_SEED, n_seeds)
    bands = np.zeros((n_seeds, crn.IMAGE_PX, crn.IMAGE_PX, len(bs)))
    node_means = np.zeros((n_seeds, len(nodes)))
    for i, seed in enumerate(seeds):
        cube = crn.render_cube(scene, params, present, sp, grid, spp, seed, nodes)
        node_means[i] = cube.mean(axis=(1, 2))
        bands[i] = np.einsum("jn,nhw->hwj", amat[:, nodes], cube.astype(np.float64))
    return {
        "bands": bands,
        "node_means": node_means,
        "nodes_nm": grid[nodes],
        "case": case,
        "spectra": sp,
        "bs": bs,
        "expected_bands": crn.B.expected_image(case, bs, sp),
        "spectral": spectral,
        "spectral_stats": spectral_stats,
        "n_seeds": n_seeds,
        "spp": spp,
    }
