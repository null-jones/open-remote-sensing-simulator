"""Run in a subprocess by ``test_collection_limits.py``: read a collection file and report
the peak resident memory the read added.

Usage: ``python memprobe.py WARMUP_FILE TARGET_FILE``. Prints one JSON line:
``{"baseline_mb", "peak_mb", "delta_mb", "outcome"}``. ``outcome`` is ``"read N rows"`` or
``"CollectionFormatError rule=... message"``.

``resource.getrusage(RUSAGE_SELF).ru_maxrss`` is the high-water mark of the whole process, in
bytes on macOS and in kilobytes on Linux. The warm-up read of a small valid file first brings
the interpreter, pyarrow and NumPy to their steady state, so the delta is what the target
file added.
"""

from __future__ import annotations

import json
import resource
import sys


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def main() -> None:
    from orss.errors import CollectionFormatError
    from orss.materials.collection import open_collection

    warmup, target = sys.argv[1], sys.argv[2]
    for _ in open_collection(warmup).rows():
        pass
    baseline = peak_mb()
    try:
        count = sum(1 for _ in open_collection(target).rows())
        outcome = f"read {count} rows"
    except CollectionFormatError as exc:
        outcome = f"CollectionFormatError rule={exc.rule} {exc}"
    peak = peak_mb()
    report = {
        "baseline_mb": baseline,
        "peak_mb": peak,
        "delta_mb": peak - baseline,
        "outcome": outcome,
    }
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
