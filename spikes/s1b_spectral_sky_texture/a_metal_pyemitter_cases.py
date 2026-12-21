"""Run the A cases for the Python sky emitter on ``metal_ad_spectral``, one process per case.

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/a_metal_pyemitter_cases.py [--timeout-s 180] [N_SEEDS SPP]

Why a wrapper: on Metal, kernel compilation for a scene containing the Python emitter sometimes
does not finish (observed: minutes to never, depending on the case and even on the sample count;
see RESULT.md). Each case therefore runs in its own process with a timeout, and a stalled case is
recorded as such instead of hanging the whole run. Symbolic loops are disabled (a_sky_checks.run
does this for the Python emitter on Metal). Writes outputs/a_pyemitter_metal_ad_spectral.{csv,json}.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import a_sky_checks as A
import s1lib

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n_seeds", type=int, nargs="?", default=64)
    ap.add_argument("spp", type=int, nargs="?", default=128)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--one", default=None)
    args = ap.parse_args()
    if args.one:
        res = A.run("pyemitter", "metal_ad_spectral", args.n_seeds, args.spp, [args.one])
        print("RESULT " + json.dumps(res[args.one]), flush=True)
        return
    results, status = {}, {}
    for name in A.SUPPORTED["pyemitter"]:
        cmd = [sys.executable, str(HERE / "a_metal_pyemitter_cases.py"), str(args.n_seeds), str(args.spp), "--one", name]
        t = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout_s, cwd=HERE)
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if line:
                results[name] = json.loads(line[7:])
                status[name] = "ok"
            else:
                status[name] = "error: " + " | ".join((p.stderr or "").strip().splitlines()[-2:])
        except subprocess.TimeoutExpired:
            status[name] = f"no result within {args.timeout_s:.0f} s (killed; kernel compilation stall)"
        print(f"{name:18s} {status[name]:60s} wall {time.perf_counter() - t:6.1f} s", flush=True)
        if name in results:
            r = results[name]
            print(
                f"    max|rel err| {r['max_abs_rel_err_continuous']:.2e}  max|z| {r['max_abs_z_continuous']:.2f}  {r['us_per_sample']:.3f} us/sample",
                flush=True,
            )
    stem = "a_pyemitter_metal_ad_spectral"
    header = [
        "case",
        "band",
        "centre_nm",
        "expected_continuous",
        "expected_discretised",
        "rendered",
        "se",
        "rel_err_continuous",
        "rel_err_discretised",
        "rel_se",
        "z_continuous",
        "z_discretised",
    ]
    rows = [[name] + [b[h] for h in header[1:]] for name, res in results.items() for b in res["bands"]]
    s1lib.write_csv(stem + ".csv", header, rows)
    s1lib.write_json(
        stem + ".json",
        {
            "script": "a_metal_pyemitter_cases.py",
            "args": vars(args),
            "seeds": s1lib.derive_seeds(A.BASE_SEED, args.n_seeds),
            "environment": {"variant": "metal_ad_spectral", "symbolic_loops": False},
            "status": status,
            "results": {k: {kk: vv for kk, vv in v.items() if kk != "bands"} for k, v in results.items()},
        },
    )


if __name__ == "__main__":
    main()
