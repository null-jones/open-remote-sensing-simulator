"""WP-2.11d: a scene's tables of places: the same objects as a list, safe reading, files never
overwritten, older revisions."""

import copy
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from orss.errors import SpecValidationError, TargetExistsError, UnsafePathError
from orss.scene.spec.models import MAX_SCENE_OBJECTS, SceneSpec
from orss.services.geometry.checks import check_geometry
from orss.services.projects import create_project, get_document, save_document
from orss.services.run.plan import _heaviest, _object_path
from orss.services.scene3d.service import build_view, view_revision
from orss.services.specs import tables as tables_service
from orss.services.specs.crosscheck import expand_scene
from orss.services.specs.documents import check_data, check_text, dump_text
from orss.services.specs.tables import import_table, read_tables
from orss.specs.codes import IssueCode

PLACES = (
    "id,choice,x_m,y_m,heading_deg\n"
    "a1,van,12.31,-4.2,87.5\n"
    "w2,car,-10.5,3.25,-15\n"
    "c_3,van,0.125,20,360\n"
)
VAN = {"type": "box", "size_m": [5.0, 2.0, 2.2]}
CAR = {"type": "sphere", "radius_m": 0.9}
ROWS = [("a1", VAN, 12.31, -4.2, 87.5, 1.1, "paint"), ("w2", CAR, -10.5, 3.25, -15.0, 0.9, "grit"),
        ("c_3", VAN, 0.125, 20.0, 360.0, 1.1, "paint")]  # fmt: skip
POSTS = {  # a rule, whose copies must keep clear of the listed or tabled ones
    "count": 150,
    "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [30, 45]},
    "seed": 3,
    "choices": [
        {"geometry": {"type": "cylinder", "radius_m": 0.5, "height_m": 2}, "material": "grit",
         "semantic_class": "post"}
    ],
}  # fmt: skip


def scene(**changes: Any) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 135},
        "ground": {"material": "soil"},
        "materials": {
            name: {"reflectance": {"type": "constant", "value": value}}
            for name, value in (("soil", 0.2), ("paint", 0.5), ("grit", 0.3))
        },
        "objects": {
            "shed": {
                "geometry": {"type": "box", "size_m": [4, 4, 3]},
                "transform": {"translation_m": [30, 30, 1.5]},
                "material": "paint",
                "semantic_class": "building",
                "instance_id": 7,
            }
        },
        **copy.deepcopy(changes),
    }


def fleet(path: str, sha256: str) -> dict[str, Any]:
    return {
        "layout": {"type": "table", "path": path, "sha256": sha256},
        "choices": [
            {"name": "van", "geometry": VAN, "material": "paint", "semantic_class": "vehicle"},
            {"name": "car", "geometry": CAR, "material": "grit", "semantic_class": "vehicle"},
        ],
    }


def write(folder: Path, text: str | bytes = PLACES, name: str = "places.csv") -> dict[str, Any]:
    data = text.encode() if isinstance(text, str) else text
    (folder / name).write_bytes(data)
    return fleet(name, hashlib.sha256(data).hexdigest())


def model(data: dict[str, Any]) -> SceneSpec:
    result = check_data(data, "scene")
    assert result.ok, result.errors
    assert isinstance(result.spec, SceneSpec)
    return result.spec


def listed() -> dict[str, Any]:
    """The scene of :data:`PLACES` with every row written out in ``objects``."""
    data = scene(scatter={"posts": POSTS})
    for index, (ident, shape, x, y, heading, z, material) in enumerate(ROWS):
        data["objects"][f"fleet-{ident}"] = {
            "geometry": shape,
            "transform": {"translation_m": [x, y, z], "rotation_deg": [0, 0, heading]},
            "material": material,
            "semantic_class": "vehicle",
            "instance_id": 8 + index,
        }
    return data


def test_the_same_objects_as_a_table_and_as_a_list(tmp_path: Path) -> None:
    """Names, instance ids, shapes, places, materials, classes, and the copies of a rule that
    must keep clear of them."""
    tabled = expand_scene(
        model(scene(scatter={"fleet": write(tmp_path), "posts": POSTS})), tmp_path
    )
    by_list = expand_scene(model(listed()), tmp_path)
    assert list(tabled.objects) == list(by_list.objects)
    for name, obj in by_list.objects.items():
        assert tabled.objects[name].model_dump() == obj.model_dump(), name
    assert tabled.model_dump() == by_list.model_dump()
    # The rule was moved by them: without the fleet its posts stand elsewhere.
    alone = expand_scene(model(scene(scatter={"posts": POSTS})), tmp_path)
    assert [o.transform for n, o in alone.objects.items() if n.startswith("posts")] != [
        o.transform for n, o in tabled.objects.items() if n.startswith("posts")
    ]
    assert check_geometry(tabled).counts == check_geometry(by_list).counts


def test_drawn_materials_and_dirt_come_from_the_row_id(tmp_path: Path) -> None:
    entry = write(tmp_path)
    entry["choices"][0].pop("material")
    entry["choices"][0]["materials"] = [{"material": "paint"}, {"material": "grit"}]
    entry["choices"][0]["dirt"] = {"material": "grit", "amount": [0.0, 0.5]}
    first = expand_scene(model(scene(scatter={"fleet": entry})), tmp_path)
    # One row more, above the others: their draws stay.
    more = PLACES.replace("a1,van", "n9,van,50,50,0\na1,van")
    entry.update(layout=write(tmp_path, more, "more.csv")["layout"])
    second = expand_scene(model(scene(scatter={"fleet": entry})), tmp_path)
    for name, obj in first.objects.items():
        other = second.objects[name]
        assert (obj.material, obj.dirt) == (other.material, other.dirt), name
    assert first.objects["fleet-a1"].dirt != first.objects["fleet-c_3"].dirt
    assert second.objects["fleet-n9"].instance_id == 8


def test_two_entries_one_file_and_copies_counted_as_one_entry(tmp_path: Path) -> None:
    entry = write(tmp_path)
    expanded = expand_scene(model(scene(scatter={"b": entry, "a-1": entry})), tmp_path)
    # Entry by entry in id order, row by row within one.
    order = sorted((o.instance_id, n) for n, o in expanded.objects.items() if n != "shed")
    assert order == list(
        enumerate(["a-1-a1", "a-1-w2", "a-1-c_3", "b-a1", "b-w2", "b-c_3"], start=8)
    )


@pytest.mark.parametrize(
    ("entry", "where", "words"),
    [
        ({"region": {"type": "rectangle", "size_m": [1, 1]}}, "region", "does not apply"),
        ({"count": 3}, "count", "each row is one copy"),
        ({"density_per_ha": 3}, "density_per_ha", "each row"),
        ({"min_spacing_m": 3}, "min_spacing_m", "as written"),
        ({"rotation_deg": [0, 1]}, "rotation_deg", "heading_deg"),
        ({"scale": [1, 2]}, "scale", "add a choice"),
    ],
)
def test_a_table_layout_refuses_what_it_does_not_use(
    entry: dict[str, Any], where: str, words: str
) -> None:
    result = check_data(scene(scatter={"fleet": fleet("t.csv", "0" * 64) | entry}), "scene")
    assert [(e.path, words in e.message) for e in result.errors] == [
        (f"/scatter/fleet/{where}", True)
    ], result.errors


def test_names_weights_extensions_and_regions() -> None:
    entry = fleet("t.tsv", "0" * 64)
    result = check_data(scene(scatter={"fleet": entry}), "scene")
    assert [e.path for e in result.errors] == ["/scatter/fleet/layout/table/path"] or [
        e.path for e in result.errors
    ] == ["/scatter/fleet/layout/path"]
    entry = fleet("t.csv", "0" * 64)
    entry["choices"][0].pop("name")
    entry["choices"][1]["weight"] = 2
    result = check_data(scene(scatter={"fleet": entry}), "scene")
    assert [e.path for e in result.errors] == [
        "/scatter/fleet/choices/0/name",
        "/scatter/fleet/choices/1/weight",
    ]
    entry["choices"][0]["name"] = "car"
    entry["choices"][1].pop("weight")
    result = check_data(scene(scatter={"fleet": entry}), "scene")
    assert [(e.code, e.path) for e in result.errors] == [
        (IssueCode.DUPLICATE_VALUE, "/scatter/fleet/choices/1/name")
    ]
    rule = {k: v for k, v in POSTS.items() if k != "region"}
    result = check_data(scene(scatter={"posts": rule}), "scene")
    assert [(e.code, e.path) for e in result.errors] == [
        (IssueCode.REQUIRED, "/scatter/posts/region")
    ]
    data = scene(scatter={"fleet": fleet("t.csv", "0" * 64)})
    data["objects"]["fleet-left"] = data["objects"].pop("shed")
    result = check_data(data, "scene")
    assert [(e.code, e.path) for e in result.errors] == [
        (IssueCode.DUPLICATE_ID, "/objects/fleet-left")
    ]


def refused(tmp_path: Path, entry: dict[str, Any]) -> list[tuple[str, str]]:
    with pytest.raises(SpecValidationError) as error:
        expand_scene(model(scene(scatter={"fleet": entry})), tmp_path)
    return [(i.path, i.message) for i in error.value.issues]


def test_a_refusal_names_file_row_and_column(tmp_path: Path) -> None:
    text = PLACES.replace("w2,car,-10.5", "w2,truck,nan").replace("c_3", "a1")
    found = refused(tmp_path, write(tmp_path, text))
    assert [p for p, _ in found] == ["/scatter/fleet/layout/path"] * 3
    assert [m.split(": ")[0] for _, m in found] == [
        "places.csv row 3, column choice",
        "places.csv row 3, column x_m",
        "places.csv row 4, column id",
    ]
    assert "car, van" in found[0][1]


def test_a_row_id_too_long_for_its_entry(tmp_path: Path) -> None:
    entry = write(tmp_path, PLACES.replace("a1,", "a" * 60 + ","))
    assert "column id: must be 1-58" in refused(tmp_path, entry)[0][1]


def test_missing_changed_and_linked_files_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "scenes"
    folder.mkdir()
    entry = write(folder)
    outside = tmp_path / "outside.csv"
    outside.write_text(PLACES, encoding="utf-8")

    with_hash = lambda path: fleet(path, entry["layout"]["sha256"])  # noqa: E731
    assert "no file" in refused(folder, with_hash("gone.csv"))[0][1]
    (folder / "places.csv").write_text(PLACES + "z,van,1,1,0\n", encoding="utf-8")
    path, message = refused(folder, entry)[0]
    assert (path, "not edited in place" in message) == ("/scatter/fleet/layout/sha256", True)
    (folder / "link.csv").symlink_to(outside)
    assert "symbolic link" in refused(folder, with_hash("link.csv"))[0][1]
    (folder / "linked").symlink_to(tmp_path, target_is_directory=True)
    assert "symbolic link" in refused(folder, with_hash("linked/outside.csv"))[0][1]
    if hasattr(os, "mkfifo"):
        os.mkfifo(folder / "pipe.csv")
        assert refused(folder, with_hash("pipe.csv"))  # and does not block


def test_the_byte_and_row_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = write(tmp_path)
    monkeypatch.setattr(tables_service, "MAX_TABLE_BYTES", len(PLACES))
    assert read_tables(model(scene(scatter={"fleet": entry})), tmp_path)[1] == []
    other = write(tmp_path, PLACES + "\n", "other.csv")
    both = model(scene(scatter={"fleet": entry, "more": other}))
    found, issues = read_tables(both, tmp_path)
    assert (list(found), [i.code for i in issues]) == (["fleet"], [IssueCode.TOO_MANY])
    monkeypatch.undo()
    monkeypatch.setattr(tables_service, "MAX_SCENE_OBJECTS", 6)  # one listed object
    found, issues = read_tables(model(scene(scatter={"fleet": entry, "more": entry})), tmp_path)
    assert list(found) == ["fleet"]
    assert "more than 2 rows" in issues[0].message


def test_a_file_named_by_many_entries_is_read_hashed_and_parsed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = write(tmp_path)
    calls = {"read": 0, "hash": 0, "parse": 0}

    def counted(name: str, function: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls[name] += 1
            return function(*args, **kwargs)

        return call

    for name, attribute in (("read", "read_relative_file"), ("parse", "read_places")):
        real = getattr(tables_service, attribute)
        monkeypatch.setattr(tables_service, attribute, counted(name, real))
    monkeypatch.setattr(
        tables_service, "hashlib", SimpleNamespace(sha256=counted("hash", hashlib.sha256))
    )
    spec = model(scene(scatter={f"e{i}": entry for i in range(4)}))
    found, issues = read_tables(spec, tmp_path)
    assert (len(found), issues, calls) == (4, [], {"read": 1, "hash": 1, "parse": 1})


def test_entries_of_one_file_are_each_checked_for_choices_and_ids(tmp_path: Path) -> None:
    entry = write(tmp_path, PLACES.replace("a1,", "a" * 57 + ","))
    narrow = copy.deepcopy(entry)
    narrow["choices"] = narrow["choices"][:1]  # no 'car'
    long = "long" + "g" * 20
    spec = model(scene(scatter={"fleet": entry, "narrow": narrow, long: entry}))
    found, issues = read_tables(spec, tmp_path)
    assert list(found) == ["fleet"]
    assert [(i.path, i.message.split(": ")[0]) for i in issues] == [
        (f"/scatter/{long}/layout/path", "places.csv row 2, column id"),
        ("/scatter/narrow/layout/path", "places.csv row 3, column choice"),
    ]


def test_two_tables_that_each_fit_but_not_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = write(tmp_path)
    other = write(tmp_path, PLACES.replace("a1,", "b1,"), "other.csv")
    monkeypatch.setattr(tables_service, "MAX_TABLE_BYTES", 2 * len(PLACES) - 1)
    for alone in (entry, other):
        assert read_tables(model(scene(scatter={"fleet": alone})), tmp_path)[1] == []
    found, issues = read_tables(model(scene(scatter={"a": entry, "b": other})), tmp_path)
    assert (list(found), [(i.path, i.code) for i in issues]) == (
        ["a"],
        [("/scatter/b/layout/path", IssueCode.TOO_MANY)],
    )


@pytest.mark.parametrize(
    "choice", ["\x1b]0;PWNED\x07", "\x1b[2J", "\u202eevil", "Van Car", "Van", "1van"]
)
def test_an_import_takes_only_names_as_choices_and_prints_no_control_characters(
    tmp_path: Path, choice: str
) -> None:
    source = tmp_path / "in.csv"
    source.write_text(PLACES.replace("car", choice), encoding="utf-8")
    with pytest.raises(SpecValidationError) as caught:
        import_table(source, tmp_path)
    message = caught.value.issues[0].message
    assert "row 3, column choice" in message
    assert message.isprintable()
    assert not (tmp_path / "tables").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows allows no such file name")
def test_an_import_error_shows_a_hostile_file_name_escaped(tmp_path: Path) -> None:
    source = tmp_path / "a\x1b[2Jb.csv"
    source.write_text("nothing\n", encoding="utf-8")
    with pytest.raises(SpecValidationError) as caught:
        import_table(source, tmp_path)
    assert caught.value.issues[0].message.isprintable()


def test_the_listed_objects_and_the_rows_share_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    most = 20_000  # the limit of a scene is 250,000: the sharing is the same, and quicker
    monkeypatch.setattr(tables_service, "MAX_SCENE_OBJECTS", most)
    rows = "".join(f"r{i},van,{i % 200 * 8},{i // 200 * 4},0\n" for i in range(most - 1))
    header = PLACES.splitlines()[0] + "\n"
    expanded = expand_scene(
        model(scene(scatter={"fleet": write(tmp_path, header + rows)})), tmp_path
    )
    assert len(expanded.objects) == most
    over = write(tmp_path, header + rows + "one,van,-9,-9,0\n", "over.csv")
    assert f"more than {most - 1} rows" in refused(tmp_path, over)[0][1]


def test_rules_and_tables_together_stay_within_the_total(tmp_path: Path) -> None:
    result = check_data(scene(scatter={"posts": POSTS | {"count": MAX_SCENE_OBJECTS}}), "scene")
    assert any(e.code == IssueCode.TOO_MANY for e in result.errors)
    rule = POSTS | {"count": MAX_SCENE_OBJECTS - 2}
    rule["region"] = {"type": "rectangle", "center_m": [0, 0], "size_m": [2000, 2000]}
    with pytest.raises(SpecValidationError, match=f"at most {MAX_SCENE_OBJECTS}"):
        expand_scene(model(scene(scatter={"fleet": write(tmp_path), "posts": rule})), tmp_path)


def test_an_import_writes_a_new_file_and_never_over_one(tmp_path: Path) -> None:
    source = tmp_path / "my places (1).CSV"
    source.write_bytes(PLACES.encode())
    folder = tmp_path / "scenes"
    folder.mkdir()
    digest = hashlib.sha256(PLACES.encode()).hexdigest()
    first = import_table(source, folder)
    assert (first.path, first.sha256, first.rows, first.choices) == (
        f"tables/my_places_1.{digest[:16]}.csv", digest, 3, ("car", "van"),
    )  # fmt: skip
    target = folder / first.path
    assert target.read_bytes() == PLACES.encode()
    stamp = target.stat().st_mtime_ns
    assert import_table(source, folder) == first
    assert target.stat().st_mtime_ns == stamp
    target.write_bytes(b"other")
    with pytest.raises(TargetExistsError, match="not overwritten"):
        import_table(source, folder)
    assert target.read_bytes() == b"other"


def test_an_import_of_a_bad_table_or_into_a_link_writes_nothing(tmp_path: Path) -> None:
    source = tmp_path / "places.csv"
    source.write_text(PLACES.replace("87.5", "east"), encoding="utf-8")
    with pytest.raises(SpecValidationError, match="row 2, column heading_deg"):
        import_table(source, tmp_path)
    assert not (tmp_path / "tables").exists()
    with pytest.raises(SpecValidationError, match="no file"):
        import_table(tmp_path / "gone.csv", tmp_path)
    source.write_text(PLACES, encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "tables").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(UnsafePathError):
        import_table(source, tmp_path)
    assert list(elsewhere.iterdir()) == []


def test_an_older_revision_still_loads_its_table(tmp_path: Path) -> None:
    project = tmp_path / "project"
    create_project(project, "yard")
    scenes = project / "documents" / "scenes"
    source = tmp_path / "places.csv"

    def save(text: str) -> None:
        source.write_text(text, encoding="utf-8")
        table = import_table(source, scenes)
        data = scene(scatter={"fleet": fleet(table.path, table.sha256)})
        saved = save_document(
            project, "scene", "yard", dump_text(model(data)),
            base_revision=head,
        )  # fmt: skip
        assert saved.valid, saved.issues
        assert not saved.warnings, saved.warnings

    head: int | None = None
    save(PLACES)
    head = 1
    save(PLACES + "n4,van,40,40,0\n")
    for revision, copies in ((1, 3), (2, 4)):
        text = get_document(project, "scene", "yard", revision).text
        spec = check_text(text, kind="scene").spec
        assert isinstance(spec, SceneSpec)
        assert len(expand_scene(spec, project / "documents", "scenes").objects) == copies + 1


def test_the_project_names_a_missing_table_and_the_view_marks_copies(tmp_path: Path) -> None:
    project = tmp_path / "project"
    create_project(project, "yard")
    data = scene(scatter={"fleet": fleet("tables/none.csv", "0" * 64)})
    saved = save_document(project, "scene", "yard", dump_text(model(data)))
    assert [(w.code, w.path) for w in saved.warnings] == [
        ("reference_not_found", "/scatter/fleet/layout/path")
    ]
    with pytest.raises(SpecValidationError, match="no file"):
        build_view(project, scene="yard")
    scenes = project / "documents" / "scenes"
    source = tmp_path / "places.csv"
    source.write_text(PLACES, encoding="utf-8")
    table = import_table(source, scenes)
    data = scene(scatter={"fleet": fleet(table.path, table.sha256)})
    save_document(project, "scene", "yard", dump_text(model(data)), base_revision=1)
    view = build_view(project, scene="yard")
    assert {o.id: o.scatter for o in view.info.objects if o.id.startswith("fleet")} == {
        "fleet-a1": "fleet",
        "fleet-c_3": "fleet",
        "fleet-w2": "fleet",
    }


def _clash() -> dict[str, Any]:
    """An entry ``car`` whose row ``10x`` is named ``car-10x``, beside an entry ``car-1``."""
    other = copy.deepcopy(POSTS)
    other["count"] = 2
    return {"car-1": other}


def test_a_copy_is_traced_to_its_own_entry(tmp_path: Path) -> None:
    entry = write(tmp_path, PLACES.replace("a1,", "10x,"))
    document = model(scene(scatter={"car": entry, **_clash()}))
    expanded = expand_scene(document, tmp_path)
    assert "car-10x" in expanded.objects
    assert _object_path(document, expanded, "/objects/car-10x", "") == "/scatter/car"
    mesh = SimpleNamespace(faces=np.zeros((4, 3)))
    names = {1: "car-10x", 2: "car-w2", 3: "car-c_3"}
    rendered = SimpleNamespace(
        meshes=[mesh],
        instances=[SimpleNamespace(mesh=0, instance_id=i, matrix=np.eye(3, 4)) for i in names],
        labels=SimpleNamespace(instances=names),
    )
    assert _heaviest(rendered, document) == ("car", 3, 12)  # type: ignore[arg-type]


@pytest.mark.parametrize("expanded_first", [False, True])
def test_the_advice_for_table_copies_names_the_table_column(
    tmp_path: Path, expanded_first: bool
) -> None:
    text = "id,choice,x_m,y_m,heading_deg\na,van,0,0,0\nb,van,1,0.5,0\n"
    document = model(scene(scatter={"fleet": write(tmp_path, text)}))
    if expanded_first:  # as the 3D view does
        report = check_geometry(
            expand_scene(document, tmp_path), scatter_ids=("fleet",), table_ids=("fleet",)
        )
    else:
        report = check_geometry(document, tables=read_tables(document, tmp_path)[0])
    said = " ".join(p.message for p in report.problems if p.code == "objects_overlap")
    assert "(y_m " in said or "(x_m " in said
    assert "in its table)" in said
    assert "translation_m" not in said


def test_a_hash_with_a_newline_is_refused_by_the_document(tmp_path: Path) -> None:
    entry = write(tmp_path)
    entry["layout"]["sha256"] += "\n"
    result = check_data(scene(scatter={"fleet": entry}), "scene")
    assert [e.path for e in result.errors] == ["/scatter/fleet/layout/sha256"]


def _project_with_table(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    project = tmp_path / "project"
    create_project(project, "yard")
    scenes = project / "documents" / "scenes"
    source = tmp_path / "places.csv"
    source.write_text(PLACES, encoding="utf-8")
    table = import_table(source, scenes)
    data = scene(scatter={"fleet": fleet(table.path, table.sha256)})
    save_document(project, "scene", "yard", dump_text(model(data)))
    return project, scenes / table.path, data


def test_the_view_revision_follows_the_table_file(tmp_path: Path) -> None:
    project, path, _ = _project_with_table(tmp_path)
    before = view_revision(project, scene="yard")
    path.write_text(PLACES + "z,van,1,1,0\n", encoding="utf-8")
    assert view_revision(project, scene="yard") != before


def test_saving_warns_of_a_table_behind_a_link(tmp_path: Path) -> None:
    project, path, data = _project_with_table(tmp_path)
    outside = tmp_path / "outside.csv"
    path.rename(outside)
    path.symlink_to(outside)
    saved = save_document(project, "scene", "yard", dump_text(model(data)), base_revision=1)
    assert [w.code for w in saved.warnings] == ["reference_not_found"]
