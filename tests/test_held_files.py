"""WP-2.14e: every final replace and remove waits for a file that is held open (Windows).

Here a direct call fails as Windows' would while a scanner holds the file; only the calls
through `orss._os`, which wait there, succeed.
"""

import io
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss import _os
from orss.atmosphere.gas_build.hitran import HitranClient
from orss.io import _fs
from orss.scene.recipes import assets
from orss.services.specs.schema_export import export_json_schemas
from orss.services.studio import Instance, Record


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> None:
    rmtree = shutil.rmtree

    def refuse(*_: Any, **__: Any) -> None:
        raise PermissionError(13, "in use")

    def refuse_tree(path: Any, ignore_errors: bool = False, onexc: Any = None) -> None:
        if onexc is not None:
            onexc(None, path, PermissionError(13, "in use"))
        elif not ignore_errors:
            refuse()

    def waited_remove(path: Path, *, missing_ok: bool = False) -> None:
        if not missing_ok or os.path.lexists(path):
            os.unlink(path)  # noqa: PTH108 - Path.unlink is what fails here

    def waited_tree(path: Any, *, ignore_errors: bool = False) -> None:
        rmtree(path, ignore_errors=ignore_errors)

    for name in ("replace", "rename", "unlink"):
        monkeypatch.setattr(Path, name, refuse)
    monkeypatch.setattr(_os, "replace", os.replace)
    monkeypatch.setattr(_os, "rename", os.rename)
    monkeypatch.setattr(_os, "remove_file", waited_remove, raising=False)
    monkeypatch.setattr(_os, "remove_tree", waited_tree)
    monkeypatch.setattr(shutil, "rmtree", refuse_tree)


def _schemas(folder: Path) -> None:
    export_json_schemas(folder)


def _download(folder: Path) -> None:
    client = HitranClient(opener=lambda _url: io.BytesIO(b"lines"))
    client._fetch("/x", folder / "lines", "lines", keyed=False)


def _asset(folder: Path) -> None:
    assets._put(folder / "mesh", b"data", "mesh")


def _overwrite_a_product(folder: Path) -> None:
    for _ in range(2):
        with _fs.atomic_directory(folder, "p", overwrite=True, replaceable=lambda _: None) as tmp:
            (tmp / "data").write_text("x")


def _studio_record(folder: Path) -> None:
    instance = Instance(folder / "workspace", folder=folder)
    for _ in range(2):
        instance.write(Record(8000, "token"))
    instance.forget()


@pytest.mark.parametrize(
    "write", [_schemas, _download, _asset, _overwrite_a_product, _studio_record]
)
def test_a_held_file_does_not_fail_the_write(
    held: None, tmp_path: Path, write: Callable[[Path], None]
) -> None:
    write(tmp_path)
    assert not [p.name for p in tmp_path.rglob(".*")]
