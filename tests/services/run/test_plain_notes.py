"""What a viewer shows of a run's notes: everyday words, without fields, ids or paths."""

import re

from orss.services.run.notes import (
    key_notes,
    plain_blur,
    plain_fills,
    plain_names,
    plain_noise,
    plain_terrain,
)

#: A field, an id or a path as a document would write it.
_CODE = re.compile(r"[a-z]_[a-z]|\brun:/|\[[a-z_]+\]|--[a-z]|\.[a-z]+_")


def test_ids_read_as_names() -> None:
    assert plain_names(["illustrative_bark", "grass_thin", "bark"]) == "bark, thin grass"


def test_the_key_notes_name_no_field_or_id_to_a_viewer() -> None:
    found = key_notes(
        {"illustrative_bark": "illustrative: typed in", "(surroundings)": "library: x"},
        sun_override="the run's time and place (run:/acquisition) give another sun",
        no_gas_absorption=True,
        synthetic_sun=True,
        image_surroundings=True,
        preview=True,
    )
    assert {c.code for c in found} >= {"typed_spectra", "surroundings", "sun_from_run", "preview"}
    for caveat in found:
        shown = caveat.plain or caveat.text
        assert not _CODE.search(shown), (caveat.code, shown)


def test_other_notes_lose_their_field_names() -> None:
    noise = plain_noise("64 samples per pixel (samples_per_pixel) should bring it to 3%")
    assert noise == "64 light paths per pixel should bring it to 3%"
    fills = plain_fills(
        "2 spectra (grass_thin, asphalt) lack some wavelengths and were completed by estimate "
        "(provenance 'gap_fills'); radiance and the surface_reflectance label in band 3 hold "
        "estimated values. Set strict_spectra: true to refuse these spectra instead."
    )
    assert not _CODE.search(fills)
    assert "(thin grass, asphalt)" in fills
    blur = plain_blur("Sharpness: not stated (optics.blur), aperture_diameter_mm is wrong.")
    assert blur == "Sharpness: not stated, the aperture is wrong."
    assert plain_terrain("with a margin (--margin-m, or margin_m) reads") == "with a margin reads"
