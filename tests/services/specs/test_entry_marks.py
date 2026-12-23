"""WP-2.11b2: the marks kept from a full read say where each entry's own lines are."""

from orss.services.specs.documents import check_known_data, check_text, known_scene

TEXT = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 160}
ground: {material: m0}
materials:
  m0:
    reflectance: 0.1
    # deeper, so it is the entry's

  # shallow, so it is not
  m1: {reflectance: 0.4}
objects:
  car:
    geometry: {type: box, size_m: [4, 2, 1]}
    material: m0
    semantic_class: vehicle
    instance_id: 1
"""


def test_marks_are_kept_with_a_validated_text() -> None:
    assert known_scene(TEXT) is None
    assert check_text(TEXT, kind="scene").ok
    known = known_scene(TEXT)
    assert known is not None
    spans = {key: TEXT[a:b] for key, (a, b) in known.marks.spans.items()}
    assert spans[("materials", "m0")] == (
        "  m0:\n    reflectance: 0.1\n    # deeper, so it is the entry's\n"
    )
    # an entry written in braces is not edited by itself
    assert ("materials", "m1") not in spans
    assert spans[("objects", "car")] == TEXT[TEXT.index("  car:") :]


def test_data_with_errors_is_not_remembered() -> None:
    assert check_text(TEXT, kind="scene").ok
    known = known_scene(TEXT)
    assert known is not None
    data = {**known.data, "ground": {"material": "nothing"}}
    assert check_known_data("other", data, known.lines, known.marks) is None
    assert known_scene("other") is None
