"""``mise run build-gas-table``: download (once), build (resumably), check, report."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from orss.atmosphere.gas_build.build import MAX_JOBS, build_table
from orss.atmosphere.gas_build.lines import download_all
from orss.errors import GasBuildError


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build-gas-table", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/hitran"))
    parser.add_argument("--jobs", type=int, default=MAX_JOBS, help=f"1 to {MAX_JOBS}")
    args = parser.parse_args(argv)
    began = time.monotonic()
    try:
        download_all(args.data_dir, report=_say)
        build_table(args.data_dir, jobs=args.jobs, report=_say)
    except GasBuildError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    _say(f"Total time: {(time.monotonic() - began) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
