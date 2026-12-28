"""WP-2.18a: ``orss export``."""

from pathlib import Path

import numpy as np
import tifffile
from tests.services.test_export import make_run
from typer.testing import CliRunner

from orss.cli.main import app


def test_export_makes_a_new_folder_beside_the_run_and_never_writes_over(tmp_path: Path) -> None:
    run, data = make_run(tmp_path / "myrun")
    result = CliRunner().invoke(app, ["export", str(run)])
    assert result.exit_code == 0, result.output
    (folder,) = tmp_path.glob("myrun_drone-camera-5-bands_sun40deg_??????")  # ends in the run's id
    np.testing.assert_array_equal(tifffile.imread(folder / f"{folder.name}_radiance.tif"), data)
    assert "No place on the map" in " ".join(result.output.split())
    again = CliRunner().invoke(app, ["export", str(run), "--format", "envi", "--labels"])
    assert again.exit_code == 0, again.output
    assert (tmp_path / f"{folder.name}-2" / "radiance.img").is_file()


def test_export_says_what_is_wrong(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "myrun")
    for arguments, said in (
        ([str(tmp_path)], "holds no run"),
        ([str(run), "--format", "png"], "--format"),
        ([str(run), "--layer", "nothing"], "radiance"),
        ([str(run), "--no-cube"], "nothing to export"),
    ):
        result = CliRunner().invoke(app, ["export", *arguments])
        assert result.exit_code == 2, (arguments, result.output)
        assert said in " ".join(result.output.split()), (arguments, result.output)
