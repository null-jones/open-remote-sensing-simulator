"""The five numbers of "Your first image": the pixel marked 1 of the car park example, at Quick.

    mise exec -- uv run python scripts/first_image.py           print them and compare with the page
    mise exec -- uv run python scripts/first_image.py --write   put them in the page

It does what the Studio does: writes the example, simulates it at Quick and takes the first of the
pixels the Studio chooses. It needs the data and the 3D models (`orss data get`), so CI does not
run it. ``scripts/pictures.py`` takes the picture on that page from the running Studio.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

from orss.io import read_zarr
from orss.services.car_park_example import save_car_park_example
from orss.services.find_data import use_data
from orss.services.geometry import check_project_run
from orss.services.picks import pick_pixels
from orss.services.projects import Workspace
from orss.services.run.api import run_simulation
from orss.services.run.plan import open_materials

PAGE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "getting-started.md"
BLOCK = re.compile(r"(<!-- first-image:[^\n]*-->\n).*?(<!-- /first-image -->)", re.DOTALL)
NAMES = {475: " (blue)", 560: " (green)", 670: " (red)", 840: " (infrared)"}


def table(wavelengths_nm: list[float], percent: list[float]) -> str:
    """The table of the page, with three figures as the Studio shows them."""
    heads = [f"{w:.0f}{NAMES.get(round(w), '')}" for w in wavelengths_nm]
    values = [f"{v:#.3g}".rstrip(".") for v in percent]
    return (
        "| Band | " + " | ".join(heads) + " |\n"
        "|" + "---|" * (len(heads) + 1) + "\n"
        "| Reflectance, % | " + " | ".join(values) + " |\n"
    )


def compute() -> tuple[str, str]:
    """The name of the material of pixel 1 and the table."""
    for line in use_data():
        sys.stderr.write(line + "\n")
    with tempfile.TemporaryDirectory() as folder:
        workspace = Workspace(folder, create=True)
        workspace.create("first", "First image")
        root = workspace.path("first")
        if not save_car_park_example(root, author="first_image").vehicle_models:
            raise SystemExit("no 3D models: run `orss data get models` first")
        output = root / "outputs" / "quick"
        bundle = check_project_run(root, "car_park").bundle
        pack = open_materials(None)
        run_simulation(bundle, root / "documents", output, pack=pack, preview=True)
        pick = pick_pixels(root, "quick~product.zarr").picks[0]
        layer = read_zarr(output / "product.zarr")["surface_reflectance"]
        assert layer.bands is not None  # noqa: S101
        percent = [100 * float(v) for v in layer[pick.row, pick.col]]
        return pick.name or "", table([float(w) for w in layer.bands.centre_nm], percent)


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="put the numbers in the page")
    write = parser.parse_args(arguments).write
    name, computed = compute()
    page = PAGE.read_text("utf-8")
    found = BLOCK.search(page)
    if found is None:
        raise SystemExit(f"{PAGE.name} has no first-image block")
    sys.stdout.write(f"pixel 1: {name}\n{computed}")
    new = BLOCK.sub(lambda m: m[1] + computed + m[2], page)
    if new == page:
        sys.stdout.write("the page has these numbers\n")
        return 0
    if write:
        PAGE.write_text(new, "utf-8")
        sys.stdout.write("written to the page\n")
        return 0
    sys.stdout.write("the page has other numbers: run with --write\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
