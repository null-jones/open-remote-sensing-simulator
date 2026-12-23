"""A scene text is validated once per process, and nobody can change what the next caller gets."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from orss.scene.catalog import MaterialCatalog
from orss.scene.spec.models import SceneSpec
from orss.services.specs import documents, scene_cache, serialization
from orss.services.specs.documents import CheckResult, check_text
from orss.services.specs.scene_cache import SCENES

ROOT = Path(__file__).resolve().parents[3]
SCENES_DIR = ROOT / "examples" / "scenes"
FLAT = (SCENES_DIR / "flat_site.yaml").read_text(encoding="utf-8")


def _scene(**changes: Any) -> str:
    """A small valid scene as JSON, with top-level ``changes``."""
    scene: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 160.0},
        "ground": {"material": "asphalt"},
        "materials": {"asphalt": {"reflectance": 0.1}},
        "objects": {
            "car": {
                "geometry": {"type": "box", "size_m": [4.5, 1.8, 1.5]},
                "transform": {"translation_m": [0, 0, 0.75]},
                "material": "asphalt",
                "semantic_class": "vehicle",
                "instance_id": 1,
            }
        },
    }
    return json.dumps(scene | changes)


WARNED = _scene(
    materials={
        "asphalt": {"reflectance": {"type": "class", "class": "made.up"}},
        "spare": {"reflectance": {"type": "library", "spectrum_ids": ["x:y"]}},
    }
)
CROWDED = _scene(
    scatter={
        "trees": {
            "count": 500,
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [10, 10]},
            "min_spacing_m": 5.0,
            "choices": [
                {
                    "geometry": {"type": "sphere", "radius_m": 2.0},
                    "material": "asphalt",
                    "semantic_class": "tree",
                }
            ],
        }
    }
)
BROKEN = _scene(ground={"material": "nothing"})


@pytest.fixture(autouse=True)
def _default_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORSS_SCENE_CACHE", raising=False)
    monkeypatch.delenv("ORSS_SCENE_CACHE_MB", raising=False)


@pytest.fixture
def validations(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The data of every scene model that gets built."""
    seen: list[object] = []
    original = SceneSpec.model_validate

    def counted(data: object, *args: Any, **kwargs: Any) -> SceneSpec:
        seen.append(data)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(SceneSpec, "model_validate", counted)
    return seen


def _form(result: CheckResult) -> tuple[object, ...]:
    spec = None if result.spec is None else result.spec.model_dump(mode="json")
    return spec, result.issues


@pytest.mark.parametrize("text", [FLAT, WARNED, CROWDED, BROKEN, "kind: scene\n: :", ""])
@pytest.mark.parametrize("kind", ["scene", None])
def test_the_result_is_the_one_without_the_cache(
    text: str, kind: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalogs = [None, MaterialCatalog.of(classes=["pavement.asphalt"], spectrum_ids=["a:b"])]
    arguments = [(c, s) for c in catalogs for s in ("", "scenes/main.yaml")]

    def results() -> list[tuple[object, ...]]:
        return [
            _form(check_text(text, kind=kind, catalog=c, source=s))  # type: ignore[arg-type]
            for c, s in arguments
        ]

    monkeypatch.setenv("ORSS_SCENE_CACHE", "off")
    plain = results()
    assert len(SCENES) == 0
    monkeypatch.delenv("ORSS_SCENE_CACHE")
    assert results() == plain
    assert results() == plain


def test_messages_and_order_of_a_scene_with_warnings_and_errors() -> None:
    catalog = MaterialCatalog.of(classes=["pavement.asphalt"])
    first = check_text(WARNED, kind="scene", catalog=catalog)
    assert first.errors
    assert first.warnings
    assert check_text(WARNED, kind="scene", catalog=catalog).issues == first.issues


def test_one_text_is_validated_once_whatever_the_caller_adds(validations: list[object]) -> None:
    check_text(FLAT, kind="scene")
    check_text(FLAT)
    check_text(FLAT.encode(), source="x.yaml", catalog=MaterialCatalog.of(classes=["a.b"]))
    assert len(validations) == 1
    check_text(FLAT + "\n")  # another text
    assert len(validations) == 2


def test_a_scene_asked_for_as_something_else_is_refused_as_before() -> None:
    check_text(FLAT, kind="scene")
    assert check_text(FLAT, kind="sensor").errors[0].code == "wrong_kind"


def test_what_a_caller_changes_reaches_no_other_caller() -> None:
    first = check_text(WARNED, kind="scene").spec
    assert isinstance(first, SceneSpec)
    kept = first.model_dump(mode="json")
    first.objects.clear()
    first.materials.clear()
    second = check_text(WARNED, kind="scene")
    assert second.spec is not first
    assert second.spec is not None
    assert second.spec.model_dump(mode="json") == kept
    second.spec.objects.clear()  # also what a hit gave
    third = check_text(WARNED, kind="scene")
    assert third.spec is not None
    assert third.spec.model_dump(mode="json") == kept
    assert third.issues == second.issues
    assert isinstance(third.issues, tuple)
    with pytest.raises(AttributeError):
        third.issues[0].message = "changed"  # type: ignore[misc]


def test_a_document_that_builds_no_model_is_not_kept(validations: list[object]) -> None:
    assert not check_text(BROKEN, kind="scene").ok
    assert len(SCENES) == 0
    assert not check_text(BROKEN, kind="scene").ok
    assert len(validations) == 2


def test_a_scene_with_placement_errors_stays_an_error(validations: list[object]) -> None:
    for _ in range(2):
        result = check_text(CROWDED, kind="scene")
        assert result.spec is not None
        assert not result.ok
    assert len(validations) == 1


def test_an_exception_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(documents, "scatter_problems", fail)
        with pytest.raises(MemoryError):
            check_text(FLAT, kind="scene")
    assert len(SCENES) == 0
    assert check_text(FLAT, kind="scene").ok


def _in_thread(results: list[object]) -> threading.Thread:
    def run() -> None:
        try:
            results.append(check_text(FLAT, kind="scene"))
        except MemoryError as exc:
            results.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize("fail_first", [False, True])
def test_of_two_threads_one_validates_and_the_other_waits(
    fail_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, go = threading.Event(), threading.Event()
    calls: list[int] = []
    original = documents.scatter_problems

    def slow(scene: SceneSpec) -> object:
        calls.append(1)
        if len(calls) == 1:
            started.set()
            assert go.wait(30)
            if fail_first:
                raise MemoryError
        return original(scene)

    monkeypatch.setattr(documents, "scatter_problems", slow)
    results: list[object] = []
    first = _in_thread(results)
    assert started.wait(30)
    second = _in_thread(results)
    second.join(0.3)
    assert second.is_alive()  # it waits for the first and validates nothing itself
    assert len(calls) == 1
    go.set()
    first.join(30)
    second.join(30)
    assert not first.is_alive()
    assert not second.is_alive()
    good = [r for r in results if isinstance(r, CheckResult)]
    if fail_first:
        assert len(calls) == 2
        assert len(good) == 1
        assert good[0].ok
    else:
        assert len(calls) == 1
        assert len(good) == 2
        assert good[0].spec is not good[1].spec
    assert not SCENES._working


def _variant(number: int) -> str:
    return FLAT + f"# {number}\n"


def test_the_cache_is_bounded_in_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    check_text(_variant(0), kind="scene")
    one = SCENES.size_bytes
    assert one > 0
    monkeypatch.setattr(scene_cache, "limit_bytes", lambda: int(2.5 * one))
    for number in range(1, 3):
        check_text(_variant(number), kind="scene")
    assert len(SCENES) == 2
    assert SCENES.size_bytes <= 2.5 * one
    kept = [scene_cache.text_key(_variant(n), "yaml", _limits()) for n in range(3)]
    assert [SCENES.get(k) is not None for k in kept] == [False, True, True]
    # the one used least recently goes first
    assert SCENES.get(kept[1]) is not None
    check_text(_variant(3), kind="scene")
    assert [SCENES.get(k) is not None for k in kept] == [False, True, False]


def _limits() -> tuple[int, ...]:
    return (serialization.MAX_DOCUMENT_BYTES, serialization.MAX_DEPTH, serialization.MAX_NODES)


def test_an_entry_over_the_limit_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scene_cache, "limit_bytes", lambda: 100)
    assert check_text(FLAT, kind="scene").ok
    assert len(SCENES) == 0
    assert SCENES.size_bytes == 0


@pytest.mark.parametrize(
    ("name", "value"),
    [("ORSS_SCENE_CACHE", "off"), ("ORSS_SCENE_CACHE_MB", "0")],
)
def test_the_cache_can_be_switched_off(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch, validations: list[object]
) -> None:
    monkeypatch.setenv(name, value)
    check_text(FLAT, kind="scene")
    check_text(FLAT, kind="scene")
    assert len(validations) == 2
    assert len(SCENES) == 0


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", scene_cache.DEFAULT_SIZE_MB), ("many", scene_cache.DEFAULT_SIZE_MB), ("-1", 0), ("7", 7)],
)
def test_the_size_comes_from_the_environment(
    value: str, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_SCENE_CACHE_MB", value)
    assert scene_cache.limit_bytes() == expected * 1_000_000


_OPENS_NOTHING = """
import os, sys
from pathlib import Path
from orss.services.specs.documents import check_text
from orss.services.specs.scene_cache import SCENES

root = Path(sys.argv[1])
texts = [p.read_text() for p in sorted((root / "examples" / "scenes").glob("*.yaml"))]
texts.append(sys.argv[2])
for text in texts:  # import what validation needs
    check_text(text, kind="scene")
SCENES.clear()
seen, active = [], [True]

environ = type(os.environ)
read = environ.__getitem__
def getitem(self, key):
    if active and self is os.environ and key not in ("ORSS_SCENE_CACHE", "ORSS_SCENE_CACHE_MB"):
        seen.append(f"environ {key}")
    return read(self, key)

def hook(event, args):
    if active and event in ("open", "os.scandir", "os.listdir", "subprocess.Popen"):
        seen.append(f"{event} {args[0]}")

real = os.stat
def stat(path, *a, **k):
    if active:
        seen.append(f"stat {path}")
    return real(path, *a, **k)

sys.addaudithook(hook)
os.stat = stat
environ.__getitem__ = getitem
for text in texts:
    result = check_text(text, kind="scene")
    assert result.spec is not None
active.clear()
assert len(SCENES) == len(texts)
print("\\n".join(seen))
"""


def test_validating_a_scene_opens_no_file(clean_subprocess_env: dict[str, str]) -> None:
    """Why the cache key needs no base folder and no file times: a mesh is read after
    validation. A scene type that reads a file while validating must add it to the key."""
    mesh = _scene(
        objects={
            "shed": {
                "geometry": {"type": "mesh", "path": "meshes/shed.obj"},
                "slots": {"roof": "asphalt"},
                "material": "asphalt",
                "semantic_class": "building",
                "instance_id": 1,
            }
        }
    )
    done = subprocess.run(
        [sys.executable, "-c", _OPENS_NOTHING, str(ROOT), mesh],
        env=clean_subprocess_env,
        cwd=ROOT / "examples" / "scenes",
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == ""


def test_the_module_imports_nothing_heavy(clean_subprocess_env: dict[str, str]) -> None:
    code = (
        "import sys, orss.services.specs.scene_cache;"
        "print([m for m in ('numpy', 'scipy', 'yaml', 'pydantic') if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=clean_subprocess_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


def test_the_format_is_part_of_the_key() -> None:
    """The same bytes read as JSON and as YAML, each as without the cache."""
    for text_format in ("json", "yaml", "json", "yaml"):
        cached = check_text(WARNED, text_format=text_format, kind="scene")  # type: ignore[arg-type]
        kept = len(SCENES)
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("ORSS_SCENE_CACHE", "off")
            fresh = check_text(WARNED, text_format=text_format, kind="scene")  # type: ignore[arg-type]
        assert cached.issues == fresh.issues
        assert cached.spec == fresh.spec
        assert len(SCENES) == kept
    # A YAML answer carries line numbers, a JSON one none: one must not stand in for the other.
    assert any(i.line is not None for i in check_text(WARNED, kind="scene").issues)
    as_json = check_text(WARNED, text_format="json", kind="scene")
    assert all(i.line is None for i in as_json.issues)
    assert len(SCENES) == 2


@pytest.mark.parametrize("limit", ["MAX_NODES", "MAX_DEPTH", "MAX_DOCUMENT_BYTES"])
def test_the_limits_are_part_of_the_key(limit: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert check_text(FLAT, kind="scene").ok
    monkeypatch.setattr(serialization, limit, 2)
    lowered = check_text(FLAT, kind="scene")
    assert not lowered.ok
    monkeypatch.setenv("ORSS_SCENE_CACHE", "off")
    assert lowered.issues == check_text(FLAT, kind="scene").issues


@pytest.mark.parametrize("where", ["pickling", "storing"])
def test_a_result_that_cannot_be_kept_is_still_given(
    where: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_memory(*args: object) -> None:
        raise MemoryError

    if where == "pickling":
        monkeypatch.setattr(documents.pickle, "dumps", no_memory)
    else:
        monkeypatch.setattr(SCENES, "put", no_memory)
    result = check_text(FLAT, kind="scene")
    assert result.ok
    assert result.spec is not None
    assert len(SCENES) == 0
    assert not SCENES._working


def test_a_replaced_entry_is_counted_once() -> None:
    key = scene_cache.text_key("a", "yaml", ())
    SCENES.put(key, b"x" * 100, 10_000)
    one = SCENES.size_bytes
    SCENES.put(key, b"y" * 100, 10_000)
    assert SCENES.size_bytes == one
    SCENES.put(key, b"z" * 40, 10_000)
    assert SCENES.size_bytes == one - 60
    assert len(SCENES) == 1


_FORKS = """
import os, sys
from orss.services.specs.scene_cache import SCENES, text_key
key = text_key("a", "yaml", ())
with SCENES.working_on(key):
    with SCENES._lock:  # a thread of the parent holds it at the moment of the fork
        child = os.fork()
        if child == 0:
            import signal
            signal.alarm(20)  # a child that waits for the parent's lock dies instead
            with SCENES.working_on(key):
                SCENES.put(key, b"x", 10_000)
            os._exit(0 if SCENES.get(key) == b"x" else 3)
_, status = os.waitpid(child, 0)
sys.exit(os.waitstatus_to_exitcode(status) != 0)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot fork")
@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_forked_child_does_not_wait_for_its_parents_locks(
    clean_subprocess_env: dict[str, str],
) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _FORKS],
        env=clean_subprocess_env,
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert done.returncode == 0, done.stderr
