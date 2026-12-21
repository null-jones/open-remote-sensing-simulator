"""Run in a subprocess by ``test_pack_limits.py`` and ``test_pack_perf.py``: load a pack file
and report the time and the peak resident memory the load added.

Usage: ``python loadprobe.py WARMUP_FILE TARGET_FILE [LIMITS_JSON]``. ``LIMITS_JSON`` is a JSON
object of ``PackLimits`` fields, or the string ``tight``. Prints one JSON line:
``{"baseline_mb", "peak_mb", "delta_mb", "seconds", "outcome", "limit"}``.

``resource.getrusage(RUSAGE_SELF).ru_maxrss`` is the high-water mark of the whole process, in
bytes on macOS and in kilobytes on Linux. The warm-up load of a small valid pack first brings the
interpreter, pyarrow and NumPy to their steady state, so the delta is what the target added.
"""

from __future__ import annotations

import json
import resource
import sys
import time


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def main() -> None:
    from orss.errors import MaterialPackFormatError, PackLimitError
    from orss.materials.pack import TIGHT_PACK_LIMITS, MaterialPack, PackLimits

    warmup, target = sys.argv[1], sys.argv[2]
    spec = sys.argv[3] if len(sys.argv) > 3 else "{}"
    limits = TIGHT_PACK_LIMITS if spec == "tight" else PackLimits(**json.loads(spec))
    MaterialPack.load(warmup)
    baseline = peak_mb()
    started = time.perf_counter()
    limit = None
    try:
        pack = MaterialPack.load(target, limits=limits)
        outcome = f"loaded {len(pack)} spectra"
    except PackLimitError as exc:
        outcome, limit = "PackLimitError", exc.limit
    except MaterialPackFormatError as exc:
        outcome = f"MaterialPackFormatError {str(exc)[:200]}"
    seconds = time.perf_counter() - started
    peak = peak_mb()
    report = {
        "baseline_mb": baseline,
        "peak_mb": peak,
        "delta_mb": peak - baseline,
        "seconds": seconds,
        "outcome": outcome,
        "limit": limit,
    }
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
