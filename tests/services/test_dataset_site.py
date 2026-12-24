"""WP-2.11k: dataset chips from one saved site: build, resume, check and the adapters."""

import hashlib
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from tests.factory.fake_run import fake_render
from tests.factory.site_scene import scene_data, site_data, site_spec, write_scene
from tests.factory.test_draws import dataset
from typer.testing import CliRunner

from orss.cli.main import build_app
from orss.factory.checks import read_json
from orss.factory.documents import scene_documents
from orss.factory.draws import draw_facts, draw_scene
from orss.services import dataset_site, datasets
from orss.services.datasets import build_dataset, check_dataset, dataset_chip, plan_dataset
from orss.services.specs.serialization import dump_yaml

_FIXED = ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_GAS_TABLE", "ORSS_ASSET_LIBRARY")


@pytest.fixture(autouse=True)
def quiet_inputs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in _FIXED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(datasets, "input_warnings", lambda: ())
    dataset_site._KEPT.clear()
    yield
    dataset_site._KEPT.clear()


def manifest(out: Path) -> dict[str, dict[str, Any]]:
    lines = (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return {e["id"]: e for e in map(json.loads, lines)}


def pixels(out: Path) -> dict[str, dict[str, str]]:
    return {p.parent.name: read_json(p)["sha256_of_values"] for p in out.glob("chips/*/chip.json")}


class StopError(Exception):
    pass


def test_criterion_1_twenty_chips_stop_resume_and_pass_the_check(tmp_path: Path) -> None:
    folder = write_scene(tmp_path / "site")
    spec = site_spec()
    rendered: list[int] = []

    def render(documents: Any, work: Path, **kwargs: Any) -> Any:
        rendered.append(1)
        return fake_render(documents, work, **kwargs)

    def stop() -> None:
        if len(rendered) == 7:
            raise StopError

    with pytest.raises(StopError):
        build_dataset(
            spec,
            tmp_path / "out",
            cache=tmp_path / "cache",
            render=render,
            folder=folder,
            check_cancelled=stop,
        )
    report = build_dataset(
        spec, tmp_path / "out", cache=tmp_path / "cache", render=render, folder=folder
    )
    assert (report.chips, report.reused, report.failed, report.fails) == (20, 7, 0, ())
    assert len(rendered) == 20
    straight = build_dataset(
        spec, tmp_path / "straight", cache=tmp_path / "other", render=fake_render, folder=folder
    )
    assert straight.ok
    assert pixels(tmp_path / "out") == pixels(tmp_path / "straight")
    assert manifest(tmp_path / "out") == manifest(tmp_path / "straight")
    checked = check_dataset(tmp_path / "out")
    assert (checked["chips"], checked["fails"], checked["complete"]) == (20, [], True)
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "one saved scene" in card
    # criterion 5: the manifest says what was drawn for each chip
    entry = manifest(tmp_path / "out")["00003"]["drawn"]
    assert entry["drawn"] == ["place", "view", "sun", "scatter"]
    assert set(entry) == {"drawn", "centre_m", "view", "render_seed", "sun", "scatter_seeds"}
    assert set(entry["scatter_seeds"]) == {"trees"}


def test_criterion_3_alone_in_any_order_with_two_builders_and_any_count(tmp_path: Path) -> None:
    folder = write_scene(tmp_path / "site")
    spec, results = site_spec(count=8), {}

    def run(name: str) -> None:
        results[name] = build_dataset(
            spec, tmp_path / name, cache=tmp_path / "shared", render=fake_render, folder=folder
        )

    threads = [threading.Thread(target=run, args=(name,)) for name in ("one", "two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=200)
    assert results["one"].ok
    assert results["two"].ok
    assert pixels(tmp_path / "one") == pixels(tmp_path / "two")
    for index in (6, 2):  # alone, out of order, in a set of another size
        alone = dataset_chip(
            site_spec(count=1000),
            index,
            tmp_path / f"alone{index}",
            render=fake_render,
            folder=folder,
        )
        assert (
            read_json(alone / "chip.json")["sha256_of_values"]
            == pixels(tmp_path / "one")[f"{index:05d}"]
        )
    build_dataset(
        site_spec(count=12),
        tmp_path / "more",
        cache=tmp_path / "shared",
        render=fake_render,
        folder=folder,
    )
    first = {k: v for k, v in manifest(tmp_path / "more").items() if k < "00008"}
    assert first == manifest(tmp_path / "one")


def test_criterion_4_the_site_is_read_and_validated_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write_scene(tmp_path / "site")
    reads: list[str] = []
    real = dataset_site.check_text

    def counting(text: str, **kwargs: Any) -> Any:
        reads.append(kwargs["kind"])
        return real(text, **kwargs)

    monkeypatch.setattr(dataset_site, "check_text", counting)
    plan_dataset(site_spec(), folder=folder)
    report = build_dataset(
        site_spec(), tmp_path / "out", cache=tmp_path / "c", render=fake_render, folder=folder
    )
    assert report.chips == 20
    assert reads == ["scene", "scene"]  # whether it needs spectra, then validated
    # a changed scene is read again, and its chips are not mixed with the old ones
    write_scene(folder, scene_data(objects={}))
    report = build_dataset(
        site_spec(count=2),
        tmp_path / "new",
        cache=tmp_path / "c",
        render=fake_render,
        folder=folder,
    )
    assert (report.reused, len(reads)) == (0, 4)


def test_criterion_4_and_1_the_real_renderer_reads_no_scene_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write_scene(tmp_path / "site")
    from orss.services.specs import crosscheck

    def refused(*_: object, **__: object) -> Any:
        raise AssertionError("a chip must not load documents from files")

    monkeypatch.setattr(crosscheck, "load_run_bundle", refused)
    report = build_dataset(
        site_spec(count=2), tmp_path / "out", cache=tmp_path / "c", folder=folder
    )
    failures = (tmp_path / "out" / "failures.jsonl").read_text(encoding="utf-8")
    assert (report.chips, report.failed, report.fails) == (2, 0, ()), failures[:3000]
    chip = read_json(tmp_path / "out" / "chips" / "00000" / "chip.json")
    assert any("'other' in the surface labels" in w for w in chip["warnings"])
    assert str(tmp_path) not in json.dumps(chip)  # no local path in what is shared
    assert chip["view_and_sun_verified"]


def test_criterion_6_a_small_site_is_refused_before_anything_is_made(tmp_path: Path) -> None:
    folder = write_scene(tmp_path / "site")
    small = site_spec(site={"area_m": [0, 0, 15, 15]})
    with pytest.raises(datasets.OrssError, match=r"smaller than one chip.*needs"):
        build_dataset(
            small, tmp_path / "out", cache=tmp_path / "c", render=fake_render, folder=folder
        )
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "c").exists()


def test_criterion_7_other_recipes_plan_and_write_what_they_did_before() -> None:
    """The digest was taken with the code of the branch this one started from."""
    spec = dataset(count=40, held_out_assets=("hatchback_supermini",))
    digest = hashlib.sha256()
    for index in range(40):
        draw = draw_scene(spec, index)
        documents = scene_documents(spec, draw)
        digest.update(
            json.dumps(
                [
                    draw_facts(spec, draw),
                    documents.scene,
                    documents.sensor,
                    documents.atmosphere,
                    documents.run,
                ],
                sort_keys=True,
            ).encode()
        )
    digest.update(json.dumps(datasets._plain(spec), sort_keys=True).encode())
    assert digest.hexdigest() == BASE_DIGEST


def test_criterion_8_the_command_line_plans_builds_and_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write_scene(tmp_path / "site")
    (folder / "dataset.yaml").write_text(dump_yaml(site_data(count=2)), encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # not the document's folder
    app, runner = build_app(), CliRunner()
    planned = runner.invoke(app, ["dataset", "plan", str(folder / "dataset.yaml")])
    assert planned.exit_code == 0, planned.output
    assert "recipes: site 2" in planned.output
    assert "held out" not in planned.output
    chip = runner.invoke(
        app,
        ["dataset", "chip", str(folder / "dataset.yaml"), "--index", "1", "--out", "one"],
    )
    assert chip.exit_code == 0, chip.output
    assert read_json(tmp_path / "one" / "chip.json")["recipe"] == "site"


BASE_DIGEST = "761cc87079e730d71c5469cdc4b08b60da258e45b4ef0ce032fee3e94d318b39"
