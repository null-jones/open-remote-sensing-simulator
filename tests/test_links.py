"""WP-2.14e: a junction is refused wherever a symbolic link is.

On Windows the junction is a real one. Elsewhere there are none, so a plain directory is
reported as a link by `orss._os`, which every such check has to ask.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from orss import _fsutil, _os
from orss.errors import UnsafePathError
from orss.io import _fs
from orss.services.projects import Workspace
from orss.services.projects._paths import check_real_directory
from orss.services.projects.documents import _is_file_below


@pytest.fixture
def junction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = tmp_path / "workspace" / "alpha"
    link.parent.mkdir()
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(elsewhere), str(link))
        return link
    link.mkdir()
    ident = os.lstat(link).st_ino
    real = getattr(_os, "is_link", lambda info: False)
    real_path = getattr(_os, "is_link_path", Path.is_symlink)
    monkeypatch.setattr(
        _os, "is_link", lambda info: info.st_ino == ident or real(info), raising=False
    )
    monkeypatch.setattr(
        _os, "is_link_path", lambda path: path == link or real_path(path), raising=False
    )
    return link


def _write_into(link: Path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "supports_dir_fd", set())  # Windows' route: no *at calls
        with _fsutil.atomic_file(link, "x", overwrite=True) as handle:
            handle.write(b"x")


def _overwrite(link: Path) -> None:
    with _fs.atomic_directory(link.parent, link.name, overwrite=True):
        pass


@pytest.mark.parametrize(
    "use",
    [
        pytest.param(lambda link: check_real_directory(link, "directory"), id="project-directory"),
        pytest.param(lambda link: Workspace(link.parent).path(link.name), id="workspace-project"),
        pytest.param(_write_into, id="atomic-file"),
        pytest.param(_overwrite, id="atomic-directory"),
    ],
)
def test_a_junction_is_refused_like_a_link(junction: Path, use: Callable[[Path], object]) -> None:
    with pytest.raises(UnsafePathError):
        use(junction)


def test_a_drive_letter_is_not_below_the_project(tmp_path: Path) -> None:
    """``folder / "C:/x"`` is ``C:/x`` on Windows: such a name is refused on every system."""
    (tmp_path / "x.glb").write_text("")
    if sys.platform != "win32":  # where it is an ordinary, existing name
        (tmp_path / "C:").mkdir()
        (tmp_path / "C:" / "x.glb").write_text("")
    assert _is_file_below(tmp_path, "x.glb")
    assert not _is_file_below(tmp_path, "C:/x.glb")
