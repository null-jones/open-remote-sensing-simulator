"""WP-1.17a: a run whose product cannot be written or read back is refused when it is planned."""

from __future__ import annotations

import inspect
from collections import namedtuple
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from typer.testing import CliRunner

from orss.cli.main import app
from orss.errors import InvalidProductError, LimitExceededError, SpecValidationError
from orss.io import DEFAULT_READ_LIMITS, ReadLimits, read_zarr, store_problems, write_zarr, zarr_io
from orss.render import assembly
from orss.render.assembly import MAX_IMAGE_PIXELS
from orss.services.geometry import RunCheck, check_run, check_run_file, run_qualities
from orss.services.run import plan as plan_module
from orss.services.run import product as product_module
from orss.services.run.api import run_file
from orss.services.run.estimate import estimate_run
from orss.services.run.plan import plan_run
from orss.services.run.product import product_issues, product_layers, require_product
from orss.services.specs.crosscheck import load_run_bundle
from orss.specs.codes import IssueCode

ALL_OUTPUTS = [
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "material_id",
    "class_mask",
    "instance_id",
    "abundance",
    "shadow_fraction",
    "height",
]

#: The limits planning applies, through store_problems.
PLANNED = (
    "max_rows",
    "max_cols",
    "max_bands",
    "max_layer_bytes",
    "max_layers",
    "max_chunk_bytes",
    "max_files",
)
#: How a message names each.
SAID = {
    "max_rows": "rows in one layer",
    "max_cols": "columns in one layer",
    "max_bands": "bands in one layer",
    "max_layer_bytes": "for one layer",
    "max_layers": "layers in one product",
    "max_chunk_bytes": "for one chunk",
    "max_files": "files in one product",
}
#: Metadata cannot be sized from the documents; their own limits (20000 objects, 1000 materials)
#: keep it far below these. write_zarr refuses it.
WRITE_ONLY = ("max_metadata_bytes", "max_total_metadata_bytes")
#: ENVI headers; a run writes no ENVI.
ENVI_ONLY = ("max_header_bytes",)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """One small run with every output and the noise layers: ``(run file, store)``."""
    import yaml

    directory = tmp_path_factory.mktemp("limits")
    documents: dict[str, dict[str, Any]] = {
        "scene": plate_scene(),
        "sensor": sensor_document(),
        "atmosphere": {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}},
        "case.run": {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scene.yaml"},
            "sensor": {"path": "sensor.yaml"},
            "atmosphere": {"path": "atmosphere.yaml"},
            "seed": 11,
            "samples_per_pixel": 8,
            "outputs": ALL_OUTPUTS,
        },
    }
    for name, document in documents.items():
        (directory / f"{name}.yaml").write_text(yaml.safe_dump(document))
    run_file(directory / "case.run.yaml", directory / "out")
    return directory / "case.run.yaml", directory / "out" / "product.zarr"


def test_every_reader_limit_is_accounted_for() -> None:
    """A new ReadLimits field fails here until planning knows it (or says why it need not)."""
    assert {f.name for f in fields(ReadLimits)} == {*PLANNED, *WRITE_ONLY, *ENVI_ONLY}


def test_the_writer_has_no_size_limits_of_its_own(
    made: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for function in (zarr_io._check_writable, zarr_io.write_zarr):
        assert "limits." not in inspect.getsource(function)
    seen = []

    def refuse(layers: Any, **kwargs: Any) -> Any:
        seen.append(layers)
        return store_problems(layers, limits=replace(DEFAULT_READ_LIMITS, max_layers=1))

    monkeypatch.setattr(zarr_io, "store_problems", refuse)
    with read_zarr(made[1]) as product, pytest.raises(InvalidProductError, match="max_layers"):
        write_zarr(product, tmp_path, "copy.zarr")
    assert seen
    assert not (tmp_path / "copy.zarr").exists()


def test_the_planned_layers_are_the_ones_written(made: tuple[Path, Path]) -> None:
    declared = product_layers(load_run_bundle(made[0]))
    with read_zarr(made[1]) as product:
        written = {n: (product[n].shape, product[n].dtype.itemsize) for n in product.names}
    assert {name: (shape, size) for name, shape, size in declared} == written


def _needed(field: str, made: tuple[Path, Path]) -> int:
    """What the small product needs of a limit."""
    layers = product_layers(load_run_bundle(made[0]))
    if field == "max_layers":
        return len(layers)
    if field == "max_files":
        return len(list(made[1].rglob("*")))  # what the reader counts
    axis = {"max_rows": 0, "max_cols": 1, "max_bands": 2}.get(field)
    if axis is not None:
        return max(shape[axis] for _, shape, _ in layers if len(shape) > axis)
    # layer and chunk bytes: a 32 x 32 layer is one chunk
    return max(size * _product(shape) for _, shape, size in layers)


def _product(shape: tuple[int, ...]) -> int:
    total = 1
    for n in shape:
        total *= n
    return total


@pytest.mark.parametrize("field", PLANNED)
def test_planning_writing_and_reading_agree_at_the_limit_and_above(
    field: str, made: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = load_run_bundle(made[0])
    needed = _needed(field, made)
    at = replace(DEFAULT_READ_LIMITS, **{field: needed})
    below = replace(DEFAULT_READ_LIMITS, **{field: needed - 1})

    assert product_issues(bundle, limits=at) == ()
    refused = product_issues(bundle, limits=below)
    assert refused
    assert all(i.code is IssueCode.TOO_MANY and SAID[field] in i.message for i in refused)
    assert not any("ReadLimits" in i.message for i in refused)

    with read_zarr(made[1], limits=at):
        pass
    with pytest.raises(LimitExceededError):
        read_zarr(made[1], limits=below)

    with read_zarr(made[1]) as product:
        monkeypatch.setattr(zarr_io, "DEFAULT_READ_LIMITS", at)
        write_zarr(product, tmp_path, "at.zarr")
        monkeypatch.setattr(zarr_io, "DEFAULT_READ_LIMITS", below)
        with pytest.raises(InvalidProductError, match=field):
            write_zarr(product, tmp_path, "below.zarr")
    assert not (tmp_path / "below.zarr").exists()


@pytest.mark.parametrize("field", WRITE_ONLY)
def test_metadata_a_reader_would_refuse_is_not_written(
    field: str, made: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = [made[1] / "zarr.json", *made[1].glob("*/zarr.json")]
    sizes = [p.stat().st_size for p in documents]
    needed = max(sizes) if field == "max_metadata_bytes" else sum(sizes)
    real = zarr_io.metadata_problems
    with read_zarr(made[1]) as product:
        for limit, ok in ((needed, True), (needed - 1, False)):
            limits = replace(DEFAULT_READ_LIMITS, **{field: limit})
            monkeypatch.setattr(
                zarr_io, "metadata_problems", lambda found, at=limits: real(found, at)
            )
            name = f"{limit}.zarr"
            if ok:
                write_zarr(product, tmp_path, name)
            else:
                with pytest.raises(InvalidProductError, match=field):
                    write_zarr(product, tmp_path, name)
                assert not (tmp_path / name).exists()


def _huge(write_run: RunWriter, *, bands: int, rows: int = 16384, **run: Any) -> Path:
    sensor = sensor_document()
    sensor["bands"] = {
        "type": "list",
        "items": [
            {"id": f"b{i}", "center_nm": 450.0 + 5 * i, "fwhm_nm": 6.0} for i in range(bands)
        ],
    }
    sensor["camera"] = {"type": "gsd", "gsd_m": 0.3, "swath_m": 0.3 * 16384}
    sensor["camera"]["along_track_m"] = 0.3 * rows
    return write_run(plate_scene(), sensor, **run)


def test_exactly_32_gib_is_allowed_and_one_band_more_is_not(write_run: RunWriter) -> None:
    # 16384^2 pixels x 32 bands x 4 bytes = 2^35 = the default max_layer_bytes
    at = load_run_bundle(_huge(write_run, bands=32, noise_estimate=False))
    assert product_issues(at) == ()
    over = load_run_bundle(_huge(write_run, bands=33, noise_estimate=False))
    (issue,) = product_issues(over)
    assert issue.path == "/outputs"
    for part in ("layer 'radiance'", "16384 x 16384 pixels x 33 bands", "35.4 GB", "34.4 GB"):
        assert part in issue.message
    assert "fewer bands" in issue.message
    assert "leave" not in issue.message  # radiance is the only output
    assert "the limit is 34.4 GB for one layer" in issue.message
    assert issue.message.endswith("A preview of this run is possible.")
    assert "ReadLimits" not in issue.message
    # a preview of the same run is small enough
    require_product(over, preview=True)
    # and no promise where a preview is refused too
    tight = replace(DEFAULT_READ_LIMITS, max_layer_bytes=1000)
    assert all("preview" not in i.message for i in product_issues(over, limits=tight))


def test_more_pixels_than_assembly_can_average(write_run: RunWriter) -> None:
    assert MAX_IMAGE_PIXELS == 16384**2
    over = load_run_bundle(_huge(write_run, bands=1, rows=16385, noise_estimate=False))
    (issue,) = product_issues(over)
    assert "268,451,840 pixels" in issue.message


def test_a_layer_that_can_be_left_out_is_named(write_run: RunWriter) -> None:
    path = _huge(write_run, bands=33, noise_estimate=False, outputs=["radiance", "dn"])
    messages = [i.message for i in product_issues(load_run_bundle(path))]
    assert any("leave 'radiance' out of outputs" in m for m in messages)


def test_every_way_of_planning_refuses_before_anything_slow(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_late(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the atmosphere was resolved before the run was refused")

    monkeypatch.setattr(plan_module, "resolve_atmosphere", too_late)
    path = _huge(write_run, bands=33, noise_estimate=False)
    with pytest.raises(SpecValidationError, match="for one layer"):
        plan_run(load_run_bundle(path), path.parent)
    with pytest.raises(SpecValidationError, match="for one layer"):
        run_file(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(SpecValidationError, match="for one layer"):
        check_run_file(path)
    for command in (["check", str(path)], ["run", str(path), "-o", str(tmp_path / "cli")]):
        result = CliRunner().invoke(app, command)
        assert result.exit_code == 1, result.output
        assert "for one layer" in result.output


def unrefused_check(path: Path) -> RunCheck:
    """The check of a run file, without the refusal of :func:`check_run_file`."""
    bundle = load_run_bundle(path)
    return check_run(bundle, path.parent)


Usage = namedtuple("Usage", "total used free")


def _free(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    monkeypatch.setattr("shutil.disk_usage", lambda path: Usage(10**15, 0, free))


def test_low_disk_is_a_warning_of_the_check(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_run(plate_scene())
    _free(monkeypatch, 10**12)
    assert not [w for w in check_run_file(path).warnings if w.code is IssueCode.LOW_DISK_SPACE]
    _free(monkeypatch, 1000)
    (warning,) = [w for w in check_run_file(path).warnings if w.code is IssueCode.LOW_DISK_SPACE]
    assert "of it scratch" in warning.message
    assert not warning.is_error
    result = CliRunner().invoke(app, ["check", str(path)])
    assert result.exit_code == 0, result.output
    assert "of it scratch" in result.output


def test_the_run_still_starts_with_a_refusal_when_the_disk_is_too_small(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orss.errors import RunOutputError

    _free(monkeypatch, 1000)
    path = write_run(plate_scene())
    with pytest.raises(RunOutputError, match="of disk while it works"):
        run_file(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("short", ["memory", "disk"])
def test_a_reason_is_neutral_and_only_the_command_line_advises(
    short: str, write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_run(plate_scene())
    if short == "memory":
        monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", "0.001")
    else:
        _free(monkeypatch, 1000)
    qualities = run_qualities(unrefused_check(path), tmp_path)
    for quality in (qualities.preview, qualities.full):
        assert not quality.can_run
        assert quality.reason is not None
        assert f"of {short}" in quality.reason
        for advice in ("preview", "try ", "--"):
            assert advice not in quality.reason

    out = str(tmp_path / "out")
    full = CliRunner().invoke(app, ["run", str(path), "-o", out])
    assert full.exit_code == 2, full.output
    assert "; try --preview, a smaller camera" in full.output
    preview = CliRunner().invoke(app, ["run", str(path), "-o", out, "--preview"])
    assert preview.exit_code == 2, preview.output
    assert "; try a smaller camera" in preview.output
    assert "--preview" not in preview.output


def test_no_preview_is_promised_when_it_cannot_start_either(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _huge(write_run, bands=33, noise_estimate=False)
    assert "A preview" in str(run_qualities(unrefused_check(path), tmp_path).full.reason)
    monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", "0.001")
    reason = run_qualities(unrefused_check(path), tmp_path).full.reason
    assert reason is not None
    assert "preview" not in reason


def test_the_pixel_limit_is_the_frames_not_the_blurs_border(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blurred run renders a border round the frame; assembly averages the frame alone, so a
    frame at the limit runs, and one pixel above it is refused when planned."""
    sensor = sensor_document()
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 0.8}
    path = write_run(plate_scene(), sensor)
    for module in (assembly, product_module):
        monkeypatch.setattr(module, "MAX_IMAGE_PIXELS", 32 * 32)
    run_file(path, tmp_path / "out")
    with read_zarr(tmp_path / "out" / "product.zarr") as product:
        assert product.provenance.extra["blur"]["margin_px"] > 0
        assert product["radiance"].shape[:2] == (32, 32)
    plain = estimate_run(load_run_bundle(write_run(plate_scene(), name="sharp")))
    blurred = estimate_run(load_run_bundle(path))
    assert blurred.memory_bytes > plain.memory_bytes  # the border is rendered and held
    assert blurred.scratch_bytes > plain.scratch_bytes

    for module in (assembly, product_module):
        monkeypatch.setattr(module, "MAX_IMAGE_PIXELS", 32 * 32 - 1)
    with pytest.raises(SpecValidationError, match="1,024 pixels"):
        run_file(path, tmp_path / "refused")


def test_a_blur_that_cannot_be_simulated_is_the_reason_of_the_quality(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sensor = sensor_document()
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 12.0}
    path = write_run(plate_scene(), sensor)
    check = check_run_file(path)
    full = run_qualities(check, tmp_path).full
    assert not full.can_run
    assert full.reason is not None
    assert "the stated blur is too wide" in full.reason
