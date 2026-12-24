"""The pixels a product is first looked at."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from orss.io import BandTable, Layer, LayerKind, Product, Provenance, write_zarr
from orss.services.picks import choose_pixels, pick_pixels
from orss.services.projects import create_project


def _scene() -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Ground with a small bright square, a dark one and one nearly like the ground."""
    labels = np.zeros((60, 80), dtype=np.int64)
    labels[5:20, 5:20] = 1  # bright
    labels[30:45, 30:45] = 2  # nearly the ground
    labels[40:55, 60:75] = 3  # dark
    reflectance = np.array([0.20, 0.80, 0.22, 0.02])
    return labels, np.repeat(reflectance[labels][:, :, None], 3, axis=2)


def _provenance(extra: dict[str, object]) -> Provenance:
    return Provenance.from_dict(
        {
            "schema_version": 2,
            "seed": "1",
            "software_name": "orss",
            "software_version": "0",
            "renderer_name": "test",
            "renderer_version": "1",
            "input_documents_hash": "sha256:" + "0" * 64,
            "spectra": [],
            "extra": extra,
        }
    )


def test_three_clearly_different_surfaces_inside_each() -> None:
    labels, spectra = _scene()
    picked = choose_pixels(labels, spectra)
    assert [value for _, _, value in picked] == [0, 1, 3]  # the largest, then the furthest
    for row, col, value in picked:
        around = labels[row - 2 : row + 3, col - 2 : col + 3]
        assert (around == value).all()
    assert choose_pixels(labels, spectra) == picked


def test_the_lit_part_of_a_surface_is_preferred() -> None:
    labels, spectra = _scene()
    shadow = np.zeros(labels.shape)
    shadow[5:20, 5:13] = 1.0  # the left of the bright square
    row, col, _ = choose_pixels(labels, spectra, shadow)[1]
    assert labels[row, col] == 1
    assert col >= 13


def test_two_surfaces_and_the_spectrum_furthest_from_both() -> None:
    labels = np.zeros((40, 40), dtype=np.int64)
    labels[5:35, 20:35] = 1
    spectra = np.where(labels[:, :, None] == 1, 0.5, 0.2).astype(np.float64)
    spectra[25:30, 25:30] = 0.9  # a panel of the second surface that differs
    picked = choose_pixels(labels, spectra)
    assert len(picked) == 3
    row, col, _ = picked[2]
    assert spectra[row, col, 0] == 0.9


def test_without_labels_the_spectra_decide() -> None:
    spectra = np.zeros((30, 30, 2))
    spectra[:, 20:] = 1.0
    spectra[:, 10:20] = 0.4
    picked = choose_pixels(None, spectra)
    assert sorted(spectra[r, c, 0] for r, c, _ in picked) == [0.0, 0.4, 1.0]


@pytest.mark.parametrize("kind", ["material_id", "abundance"])
def test_a_product_names_what_was_picked(tmp_path: Path, kind: str) -> None:
    labels, spectra = _scene()
    project = tmp_path / "p"
    create_project(project, "p")
    out = project / "outputs" / "job-1"
    out.mkdir(parents=True)
    if kind == "material_id":
        told = Layer("material_id", labels.astype(np.int16), LayerKind.MASK, "1", None, -1)
    else:
        shares = np.eye(4, dtype=np.float32)[labels]
        told = Layer("abundance", shares, LayerKind.TRUTH, "1", None, None)
    reflectance = Layer(
        "surface_reflectance", spectra.astype(np.float32), LayerKind.TRUTH, "1", None, None
    )
    names = ["grass", "white_paint", "concrete", "asphalt"]
    write_zarr(
        Product([told, reflectance], _provenance({"labels": {kind: names}})), out, "product.zarr"
    )
    found = pick_pixels(project, "job-1~product.zarr")
    assert found.label_layer == kind
    assert [p.name for p in found.picks] == ["grass", "white_paint", "asphalt"]
    assert found.names["2"] == "concrete"


def test_a_product_without_spectra_has_nothing_to_pick(tmp_path: Path) -> None:
    create_project(tmp_path, "p")
    out = tmp_path / "outputs" / "job-1"
    out.mkdir(parents=True)
    mask = Layer("class_mask", np.zeros((8, 8), np.int16), LayerKind.MASK, "1", None, -1)
    write_zarr(Product([mask], _provenance({})), out, "product.zarr")
    assert pick_pixels(tmp_path, "job-1~product.zarr").picks == ()


def test_a_large_surface_counts_before_a_small_one_that_differs_a_little_more() -> None:
    labels = np.zeros((100, 100), dtype=np.int64)
    labels[60:, :] = 1  # large, 0.3 from the ground
    labels[5:10, 5:10] = 2  # tiny, 0.35 from the ground
    reflectance = np.array([0.1, 0.4, 0.45])
    spectra = reflectance[labels][:, :, None]
    assert [value for _, _, value in choose_pixels(labels, spectra, count=2)] == [0, 1]


def test_the_purest_part_of_a_surface_is_preferred_and_picks_stand_apart() -> None:
    labels = np.zeros((100, 100), dtype=np.int64)
    labels[40:60, 40:60] = 1
    spectra = np.where(labels[:, :, None] == 1, 0.8, 0.1).astype(np.float64)
    purity = np.full(labels.shape, 0.5)
    purity[10:30, 60:80] = 1.0  # the ground is unmixed only here
    purity[labels == 1] = 1.0
    (row, col, _), (r2, c2, _), *_ = choose_pixels(labels, spectra, purity=purity)
    assert purity[row, col] == 1.0
    assert labels[row, col] == 0
    assert np.hypot(row - r2, col - c2) >= 0.08 * np.hypot(100, 100)


def test_a_pixel_without_data_is_never_picked() -> None:
    spectra = np.full((30, 30, 4), 0.3)
    spectra[:, 15:] = 0.6
    spectra[:, :, 3] = np.nan  # an absorption band: nowhere has data, so it says nothing
    spectra[10:20, 10:20] = np.nan
    labels = np.zeros((30, 30), dtype=np.int64)
    labels[10:20, 10:20] = 1  # a surface of nothing but holes is no surface
    picked = choose_pixels(labels, spectra)
    assert len(picked) == 3
    assert all(np.isfinite(spectra[r, c, :3]).all() and value == 0 for r, c, value in picked)


def test_nothing_is_picked_where_nothing_has_data() -> None:
    assert choose_pixels(None, np.full((8, 8, 3), np.nan)) == []


def test_picks_on_one_surface_stand_in_different_places() -> None:
    labels = np.zeros((100, 100), dtype=np.int64)
    picked = choose_pixels(labels, np.full((100, 100, 1), 0.2))
    for i, (row, col, _) in enumerate(picked):
        for other_row, other_col, _ in picked[i + 1 :]:
            assert np.hypot(row - other_row, col - other_col) >= 0.19 * np.hypot(100, 100)


def _radiance(cube: NDArray[np.float32]) -> Layer:
    centres = np.linspace(500.0, 600.0, cube.shape[2])
    table = BandTable(centres, np.full(cube.shape[2], 10.0))
    return Layer("radiance", cube, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", table)


def _write(project: Path, layers: list[Layer]) -> None:
    out = project / "outputs" / "job-1"
    out.mkdir(parents=True, exist_ok=True)
    write_zarr(Product(layers, _provenance({})), out, "product.zarr", overwrite=True, chunk_side=16)


def test_a_large_image_is_searched_coarsely_and_answers_in_its_own_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_project(tmp_path, "p")
    monkeypatch.setattr("orss.services.picks._SEARCH_PIXELS", 900)  # every 4th of 120 x 120
    monkeypatch.setattr("orss.services.picks._SEARCH_BANDS", 5)
    labels = np.zeros((120, 120), np.int16)
    labels[60:110, 70:110] = 1
    cube = np.where(labels[:, :, None] == 1, 0.7, 0.2).astype(np.float32).repeat(20, axis=2)
    cube[0:40, 0:40] = np.nan
    _write(
        tmp_path,
        [
            Layer("material_id", labels, LayerKind.MASK, "1", None, -1),
            Layer("surface_reflectance", cube, LayerKind.TRUTH, "1", None, None),
        ],
    )
    picks = pick_pixels(tmp_path, "job-1~product.zarr").picks
    assert [p.value for p in picks[:2]] == [0, 1]
    for p in picks:
        assert labels[p.row, p.col] == p.value
        assert np.isfinite(cube[p.row, p.col]).all()
    assert 60 < picks[1].row < 110  # a row of the image, not of the sample
    assert 70 < picks[1].col < 110


def test_picks_are_remembered_until_the_product_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orss.services.picks as module

    create_project(tmp_path, "p")
    cube = np.full((8, 8, 2), 0.5, np.float32)
    _write(tmp_path, [_radiance(cube)])
    searches = []
    search = module._search
    monkeypatch.setattr(module, "_search", lambda p: searches.append(1) or search(p))
    first = pick_pixels(tmp_path, "job-1~product.zarr")
    assert pick_pixels(tmp_path, "job-1~product.zarr") == first
    assert len(searches) == 1
    _write(tmp_path, [_radiance(cube[:4])])
    pick_pixels(tmp_path, "job-1~product.zarr")
    assert len(searches) == 2


def test_the_no_data_value_of_a_mask_is_not_a_surface(tmp_path: Path) -> None:
    create_project(tmp_path, "p")
    ids = np.full((40, 40), 99, np.int16)  # mostly no data
    ids[:, :8] = 0
    ids[:, 8:14] = 1
    ids[:, 14:18] = 2
    cube = np.where(ids == 99, 0.9, ids * 0.1).astype(np.float32)[:, :, None].repeat(2, axis=2)
    _write(
        tmp_path,
        [
            Layer("material_id", ids, LayerKind.MASK, "1", None, 99),
            Layer("surface_reflectance", cube, LayerKind.TRUTH, "1", None, None),
        ],
    )
    picks = pick_pixels(tmp_path, "job-1~product.zarr").picks
    assert sorted(p.value for p in picks if p.value is not None) == [0, 1, 2]


def test_wp217g_a_new_class_comes_before_a_second_surface_of_one_taken() -> None:
    """The first spectrum chart showed two car paints and no ground."""
    labels, spectra = _scene()
    classes = np.where(np.isin(labels, (1, 3)), 7, labels)  # surfaces 1 and 3 are one class
    picked = [value for _, _, value in choose_pixels(labels, spectra, classes=classes)]
    assert picked[:2] == [0, 1]
    assert picked[2] not in (0, 1, 3)
    one = np.zeros_like(labels)  # no other class to take: as without classes
    assert choose_pixels(labels, spectra, classes=one) == choose_pixels(labels, spectra)
