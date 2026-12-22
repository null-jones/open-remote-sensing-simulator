"""``mise run build-gas-table``: download (once), build (resumably), check, report."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from orss.atmosphere.gas_build.build import MAX_JOBS, build_table
from orss.atmosphere.gas_build.engine import WING_CM1
from orss.atmosphere.gas_build.lines import NUMAX_CM1, download_all
from orss.atmosphere.gas_build.reduce import DEFAULT_STOP_NM, Grid
from orss.errors import GasBuildError


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build-gas-table", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/hitran"))
    parser.add_argument("--jobs", type=int, default=MAX_JOBS, help=f"1 to {MAX_JOBS}")
    parser.add_argument(
        "--max-wavelength-nm",
        type=float,
        default=DEFAULT_STOP_NM,
        help=f"last cell edge, nm (default {DEFAULT_STOP_NM:g}; 1000.5 to 2600.5)",
    )
    args = parser.parse_args(argv)
    stop_nm = args.max_wavelength_nm
    if not 1000.5 <= stop_nm <= 2600.5 or (stop_nm - 399.5) % 1 != 0:
        parser.error("--max-wavelength-nm must be a half nanometre from 1000.5 to 2600.5")
    began = time.monotonic()
    try:
        download_all(
            args.data_dir,
            report=_say,
            numin_cm1=float(math.floor(1e7 / stop_nm - WING_CM1)),
            numax_cm1=NUMAX_CM1,
        )
        build_table(args.data_dir, grid=Grid.default(stop_nm), jobs=args.jobs, report=_say)
    except GasBuildError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    _say(f"Total time: {(time.monotonic() - began) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
