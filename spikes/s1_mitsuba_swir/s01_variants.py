"""Q1: which Mitsuba variants are installed and which actually run on this machine.

Each variant is tried in a fresh subprocess (a failed JIT backend initialisation
can leave the process in a bad state), with a tiny spectral render that uses a
SWIR-only band so the check is relevant to this spike.

Output: outputs/01_variants.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s01_variants.py
"""

from __future__ import annotations

import os
import subprocess
import sys

import s1lib

PROBE = r"""
import json, sys, time
import mitsuba as mi
variant = sys.argv[1]
out = {"variant": variant}
try:
    mi.set_variant(variant)
    scene = {
        "type": "scene",
        "integrator": {"type": "path"},
        "sensor": {"type": "perspective", "film": {"type": "hdrfilm", "width": 8, "height": 8}},
        "emitter": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
    }
    if "spectral" in variant:
        scene["sensor"]["film"] = {
            "type": "specfilm", "width": 8, "height": 8, "component_format": "float32",
            "swir_band": {"type": "regular", "wavelength_min": 2000.0, "wavelength_max": 2400.0, "values": "1, 1"},
        }
    t0 = time.perf_counter()
    img = mi.render(mi.load_dict(scene), spp=16, seed=0)
    import numpy as np
    arr = np.array(img)
    out.update(ok=True, mean=float(arr.mean()), shape=list(arr.shape), seconds=time.perf_counter() - t0)
except Exception as e:  # noqa: BLE001 - this is a probe; record any failure
    out.update(ok=False, error=f"{type(e).__name__}: {e}")
print("RESULT_JSON " + json.dumps(out))
"""


def main() -> None:
    import drjit as dr
    import mitsuba as mi

    results = []
    for variant in mi.variants():
        env = dict(os.environ)
        proc = subprocess.run([sys.executable, "-c", PROBE, variant], capture_output=True, text=True, timeout=600, env=env)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON ")), None)
        if line is None:
            entry = {"variant": variant, "ok": False, "error": f"probe crashed (exit {proc.returncode}): {proc.stderr.strip()[-500:]}"}
        else:
            import json

            entry = json.loads(line.removeprefix("RESULT_JSON "))
        entry["stderr_tail"] = proc.stderr.strip()[-300:]
        results.append(entry)
        print(f"{variant:32s} ok={entry['ok']}  {entry.get('error', '')[:150]}  mean={entry.get('mean')}")

    # Where Dr.Jit looks for LLVM (strings embedded in libdrjit-core): recorded, not installed.
    llvm_probe = {
        "DRJIT_LIBLLVM_PATH": os.environ.get("DRJIT_LIBLLVM_PATH"),
        "searched_default": ["libLLVM.dylib", "/opt/homebrew/Cellar/llvm/*/lib/libLLVM.dylib"],
        "how_determined": "strings libdrjit-core.dylib | grep -i libLLVM, plus the ImportError text of the llvm_* probe",
    }
    payload = {
        "mitsuba_version": mi.__version__,
        "drjit_version": dr.__version__,
        "python": sys.version,
        "installed_variants": list(mi.variants()),
        "probes": results,
        "llvm": llvm_probe,
    }
    path = s1lib.write_json("01_variants.json", payload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
