"""WP-2.4g1: the kinds of dataset and the sets of a project."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from orss.errors import (
    DatasetExistsError,
    DocumentNotFoundError,
    InvalidArgumentError,
    UnknownDatasetKindError,
)
from orss.factory.spec import DatasetSpec
from orss.services import dataset_sets
from orss.services.dataset_kinds import dataset_document, dataset_kinds, kind_of
from orss.services.dataset_sets import create_dataset, delete_dataset, list_datasets
from orss.services.jobs import JobRunner
from orss.services.projects import (
    Workspace,
    apply_merge_patch,
    get_document,
    save_document,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    found = Workspace(tmp_path / "ws", create=True)
    found.create("p", "P")
    return found


@pytest.fixture
def runner(workspace: Workspace) -> JobRunner:
    return JobRunner.for_workspace(workspace)


def _values(control: Any) -> list[Any]:
    low, high = control.min, control.max
    if control.type == "int_range":
        low, high = int(low), int(high)
    if control.type in ("range", "int_range"):
        return [
            {"min": low, "max": high},
            {"min": low, "max": low},
            {"min": high, "max": high},
        ]
    return [low, high]


def _set(document: dict[str, Any], pointer: str, value: Any) -> None:
    *path, last = pointer.strip("/").split("/")
    for part in path:
        document = document[part]
    assert last in document, f"{pointer} is not in the document"
    document[last] = value


@pytest.mark.parametrize("kind", [k.id for k in dataset_kinds()])
def test_wp24g1_1_every_control_has_a_path_whose_ends_give_a_valid_document(kind: str) -> None:
    found = next(k for k in dataset_kinds() if k.id == kind)
    for control in found.controls:
        for value in _values(control):
            document = dataset_document(kind, 1).model_dump(mode="json")
            _set(document, control.path, value)
            DatasetSpec.model_validate(document)
    # all of them at once, at either end
    for end in (0, -1):
        document = dataset_document(kind, 1).model_dump(mode="json")
        for control in found.controls:
            _set(document, control.path, _values(control)[end])
        DatasetSpec.model_validate(document)


def test_wp24g1_1_the_kinds_say_what_a_page_draws() -> None:
    kinds = dataset_kinds()
    assert [k.id for k in kinds] == ["car-parks", "lawns", "terminals"]
    for kind in kinds:
        assert set(kind.first.values) == {c.id for c in kind.controls}
        assert kind.first.time.low_s < kind.first.time.high_s
        assert (kind.first.count, kind.first.time.measured_here) == (100, False)
        assert min(kind.first.bytes, kind.first.time.low_s) > 0
        assert kind_of(dataset_document(kind.id, 1)) == kind.id
        for sensor in kind.sensors:
            merged = apply_merge_patch(
                dataset_document(kind.id, 1).model_dump(mode="json"), sensor.patch
            )
            assert DatasetSpec.model_validate(merged) == dataset_document(kind.id, 1)
    assert [c.id for c in kinds[0].classes if c.boxes] == ["vehicle", "truck"]
    assert not any(c.boxes for c in kinds[1].classes)


def test_wp24g1_2_two_sets_of_one_kind_get_different_seeds_and_a_list_with_states(
    runner: JobRunner, workspace: Workspace
) -> None:
    root = str(workspace.path("p"))
    assert list_datasets(runner, root, "p").datasets == ()
    first = create_dataset(runner, root, "p", kind="car-parks")
    second = create_dataset(runner, root, "p", kind="car-parks")
    lawns = create_dataset(runner, root, "p", kind="lawns")
    assert [first.name, second.name, lawns.name] == ["car-parks", "car-parks-2", "lawns"]
    seeds = [get_document(root, "dataset", s.name).data["seed"] for s in (first, second, lawns)]
    assert seeds == [1, 2, 3]
    listed = list_datasets(runner, root, "p")
    assert [(s.name, s.title, s.kind, s.state, s.count, s.made) for s in listed.datasets] == [
        ("car-parks", "Car parks", "car-parks", "draft", 100, 0),
        ("car-parks-2", "Car parks 2", "car-parks", "draft", 100, 0),
        ("lawns", "Lawns", "lawns", "draft", 100, 0),
    ]


def test_wp24g1_2_a_seed_is_above_the_highest_of_a_hand_written_set(
    runner: JobRunner, workspace: Workspace
) -> None:
    root = str(workspace.path("p"))
    save_document(root, "dataset", "mine", {"kind": "dataset", "schema_version": 0, "seed": 40})
    made = create_dataset(runner, root, "p", kind="car-parks", name="next")
    assert get_document(root, "dataset", made.name).data["seed"] == 41


def test_wp24g1_3_a_copy_equals_its_original_but_for_name_and_seed(
    runner: JobRunner, workspace: Workspace
) -> None:
    root = str(workspace.path("p"))
    document = dataset_document("car-parks", 7).model_dump(mode="json")
    document["car_park"]["occupancy"] = {"min": 0.2, "max": 0.4}
    document["metadata"]["name"] = "Night shift"
    save_document(root, "dataset", "cars", document)
    before = get_document(root, "dataset", "cars")
    copy = create_dataset(runner, root, "p", copy_of="cars")
    again = create_dataset(runner, root, "p", copy_of=copy.name)
    assert [copy.name, again.name] == ["cars-2", "cars-3"]
    after = get_document(root, "dataset", copy.name).data
    assert after["seed"] != before.data["seed"]
    assert {**after, "seed": 0} == {**before.data, "seed": 0}
    assert get_document(root, "dataset", "cars").revision == before.revision
    seeds = [get_document(root, "dataset", n).data["seed"] for n in ("cars", "cars-2", "cars-3")]
    assert len(set(seeds)) == 3


def test_wp24g1_requests_that_cannot_be_met_say_why(
    runner: JobRunner, workspace: Workspace
) -> None:
    root = str(workspace.path("p"))
    create_dataset(runner, root, "p", kind="car-parks")
    for kind, copy_of in itertools.product((None, "car-parks"), (None, "car-parks")):
        if (kind is None) == (copy_of is None):
            with pytest.raises(InvalidArgumentError, match="exactly one"):
                create_dataset(runner, root, "p", kind=kind, copy_of=copy_of)
    with pytest.raises(UnknownDatasetKindError, match="car-parks, lawns"):
        create_dataset(runner, root, "p", kind="boats")
    with pytest.raises(DocumentNotFoundError):
        create_dataset(runner, root, "p", copy_of="nothing")
    with pytest.raises(DatasetExistsError):
        create_dataset(runner, root, "p", kind="lawns", name="car-parks")
    with pytest.raises(DocumentNotFoundError):
        delete_dataset(runner, root, "p", "nothing")


def test_wp24g1_a_set_is_removed_and_its_name_is_free_again(
    runner: JobRunner, workspace: Workspace
) -> None:
    root = str(workspace.path("p"))
    create_dataset(runner, root, "p", kind="car-parks")
    assert delete_dataset(runner, root, "p", "car-parks").freed_bytes == 0
    assert list_datasets(runner, root, "p").datasets == ()
    assert create_dataset(runner, root, "p", kind="car-parks").name == "car-parks"


@pytest.mark.parametrize(
    "marker",
    [
        {"stopped": "there is no room left", "stopped_code": "disk_full"},
        {"stopped": "under 5 MB of disk was free"},  # a set written before there was a code
    ],
)
def test_wp217i_why_a_build_stopped_does_not_hang_on_its_words(
    marker: dict[str, str], tmp_path: Path
) -> None:
    (tmp_path / "dataset.json").write_text(json.dumps(marker))
    view: Any = SimpleNamespace(folder=tmp_path, failed={})
    job: Any = SimpleNamespace(error=None)
    assert dataset_sets._problem(job, view).cause == "disk_full"
