"""WP-1.7f follow-up (m2): every interleaving of concurrent ``overwrite=True`` commits.

Writers run in real threads, but each step that touches the file system is released by a
script, so a chosen interleaving is reproduced exactly. The steps are named
``<writer>:<kind>``:

* ``M``: move the old product aside (rename target -> ``.t.<hex>.old``);
* ``N``: move the new product into place (rename ``.t.<hex>.tmp`` -> target);
* ``X``: restore (rename backup -> target) after a failure;
* ``R``: remove the backup (``rmtree`` of a ``.old`` directory);
* ``L``: look whether the target exists (``os.path.lexists``);
* ``I``: inspect the target (``_check_existing``). Each writer does it once before building
  its product and once at the start of each commit attempt; the latter decides between the
  "target exists" and the "target absent" path. Only the two-writer scripts schedule it.

A script entry that its writer never reaches (because an earlier step failed or took another
path) is dropped as soon as that is certain, so one script covers the nominal order and
whatever the writers actually do. The invariant, for every script: when all writers have
returned or raised, the parent holds exactly the target, and the target is a complete product
written by one of them.
"""

from __future__ import annotations

import itertools
import os
import shutil
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import orss.io._fs as fs
from orss.errors import OrssError


def accepts_marked(path: Path) -> str | None:
    return None if (path / "who").is_file() else "no marker"


def make_product_dir(root: Path, name: str, who: str) -> Path:
    directory = root / name
    directory.mkdir()
    (directory / "who").write_text(who)
    (directory / "payload").write_text(who * 1000)
    return directory


class Script:
    """Releases file-system steps of labelled threads in a given order."""

    def __init__(self, steps: list[str]) -> None:
        self.steps = list(steps)
        self.cond = threading.Condition()
        self.local = threading.local()
        self.waiting: dict[str, str] = {}
        self.done: set[str] = set()
        self.performed: list[str] = []

    def kind(self, name: str, *, target_name: str) -> str | None:
        if name == target_name:
            return "M"
        if name.endswith(".tmp"):
            return "N"
        if name.endswith(".old"):
            return "X"
        return None

    def step(self, key: str, action: Callable[[], Any]) -> Any:
        label = getattr(self.local, "label", None)
        if label is None or key not in self.steps:
            return action()
        with self.cond:
            self.waiting[label] = key
            while key in self.steps and self.steps[0] != key:
                owner = self.steps[0].partition(":")[0]
                waiting_on = self.waiting.get(owner)
                if owner in self.done or (waiting_on is not None and waiting_on != self.steps[0]):
                    self.steps.pop(0)  # that step can no longer happen
                    self.cond.notify_all()
                    continue
                self.cond.wait(0.01)
            del self.waiting[label]
        try:
            return action()
        finally:
            with self.cond:
                if self.steps and self.steps[0] == key:
                    self.steps.pop(0)
                    self.performed.append(key)
                self.cond.notify_all()

    def finish(self, label: str) -> None:
        with self.cond:
            self.done.add(label)
            self.cond.notify_all()


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str]], Script]:
    real_rename, real_rmtree, real_lexists = Path.rename, shutil.rmtree, os.path.lexists
    holder: list[Script] = []

    def rename(self: Path, target: Any) -> Path:
        script = holder[0]
        kind = script.kind(self.name, target_name="t")
        label = getattr(script.local, "label", "?")
        if kind is None:
            return real_rename(self, target)
        return script.step(f"{label}:{kind}", lambda: real_rename(self, target))  # type: ignore[no-any-return]

    def rmtree(path: Any, *args: Any, **kwargs: Any) -> Any:
        script = holder[0]
        label = getattr(script.local, "label", "?")
        if str(path).endswith(".old"):
            return script.step(f"{label}:R", lambda: real_rmtree(path, *args, **kwargs))
        return real_rmtree(path, *args, **kwargs)

    real_check = fs._check_existing

    def check_existing(target: Path, **kwargs: Any) -> bool:
        script = holder[0]
        label = getattr(script.local, "label", "?")
        return script.step(f"{label}:I", lambda: real_check(target, **kwargs))  # type: ignore[no-any-return]

    def lexists(path: Any) -> bool:
        script = holder[0]
        label = getattr(script.local, "label", "?")
        return script.step(f"{label}:L", lambda: real_lexists(path))  # type: ignore[no-any-return]

    def make(steps: list[str]) -> Script:
        script = Script(steps)
        holder.clear()
        holder.append(script)
        monkeypatch.setattr(Path, "rename", rename)
        monkeypatch.setattr(shutil, "rmtree", rmtree)
        monkeypatch.setattr(os.path, "lexists", lexists)
        monkeypatch.setattr(fs, "_check_existing", check_existing)
        return script

    return make


def run_writers(script: Script, root: Path, labels: list[str]) -> dict[str, str]:
    """Each writer replaces ``root/t`` with its own product; returns label -> outcome."""
    outcomes: dict[str, str] = {}

    def work(label: str) -> None:
        script.local.label = label
        try:
            with fs.atomic_directory(root, "t", overwrite=True, replaceable=accepts_marked) as tmp:
                (tmp / "who").write_text(label)
                (tmp / "payload").write_text(label * 1000)
            outcomes[label] = "ok"
        except OrssError as exc:
            outcomes[label] = type(exc).__name__
        except BaseException as exc:  # a raw error would be a bug: record it
            outcomes[label] = f"RAW {type(exc).__name__}: {exc}"
        finally:
            script.finish(label)

    threads = [threading.Thread(target=work, args=(label,), daemon=True) for label in labels]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive(), f"deadlock; performed {script.performed}"
    return outcomes


def check_invariant(root: Path, outcomes: dict[str, str], labels: list[str]) -> None:
    assert not [o for o in outcomes.values() if o.startswith("RAW")], outcomes
    assert sorted(p.name for p in root.iterdir()) == ["t"], outcomes
    who = (root / "t" / "who").read_text()
    assert who in labels, "the target must be a product written by one of the writers"
    assert (root / "t" / "payload").read_text() == who * 1000  # complete, not a mixture
    assert "ok" in outcomes.values()


def nominal(label: str) -> list[str]:
    return [f"{label}:I", f"{label}:M", f"{label}:N", f"{label}:R"]


def interleavings(first: list[str], second: list[str]) -> Iterator[list[str]]:
    total = len(first) + len(second)
    for picks in itertools.combinations(range(total), len(first)):
        a, b = iter(first), iter(second)
        yield [next(a) if i in picks else next(b) for i in range(total)]


TWO_WRITER_SCRIPTS = [["A:I", "B:I", *steps] for steps in interleavings(nominal("A"), nominal("B"))]


@pytest.mark.parametrize(
    "steps", TWO_WRITER_SCRIPTS, ids=["-".join(s).replace(":", "") for s in TWO_WRITER_SCRIPTS]
)
def test_two_writers_every_interleaving_leaves_exactly_the_target(
    tmp_path: Path, scripted: Callable[[list[str]], Script], steps: list[str]
) -> None:
    """m2: all 70 orderings of (move old aside, move new into place, remove backup) for two
    writers; includes the loser that finds the target occupied (A:M B:N A:N) and the writer that
    moves the other's fresh product aside (A:N B:M A:R)."""
    make_product_dir(tmp_path, "t", "P0")
    script = scripted(steps)
    outcomes = run_writers(script, tmp_path, ["A", "B"])
    check_invariant(tmp_path, outcomes, ["A", "B"])


def test_three_writers_target_flickers_while_a_loser_decides(
    tmp_path: Path, scripted: Callable[[list[str]], Script]
) -> None:
    """m2: A moves the old product aside, B commits into the empty target, A's own commit fails
    (occupied); then C moves B's product away before A looks at the target again. The earlier
    code decided from that look ("the target is gone, restore") and could end with a backup it
    neither restored nor deleted."""
    make_product_dir(tmp_path, "t", "P0")
    script = scripted(
        [
            "A:M", "B:M", "B:N", "A:N", "C:M", "A:L", "C:N", "A:X", "A:L", "C:R",
        ]
    )  # fmt: skip
    outcomes = run_writers(script, tmp_path, ["A", "B", "C"])
    check_invariant(tmp_path, outcomes, ["A", "B", "C"])


def test_four_writers_two_flickers_do_not_strand_a_backup(
    tmp_path: Path, scripted: Callable[[list[str]], Script]
) -> None:
    """m2: the exact leak seen in the stress test (``.t.<hex>.old`` left beside ``t``): A's
    commit fails because B's product is in place; C moves B's product away, so A sees an empty
    target (first look) and tries to restore; C commits, so A's restore fails; D moves C's
    product away, so A sees an empty target again (second look) and gave up with the backup."""
    make_product_dir(tmp_path, "t", "P0")
    script = scripted(
        [
            "A:M", "B:M", "B:N", "A:N", "C:M", "A:L", "C:N", "A:X", "D:M", "A:L", "D:N",
            "D:R", "C:R",
        ]
    )  # fmt: skip
    outcomes = run_writers(script, tmp_path, ["A", "B", "C", "D"])
    check_invariant(tmp_path, outcomes, ["A", "B", "C", "D"])


def test_unscripted_threads_and_unknown_steps_run_free(
    tmp_path: Path, scripted: Callable[[list[str]], Script]
) -> None:
    """m2 (harness): steps for writers that never reach them are dropped, so a script naming a
    step nobody performs does not hang."""
    make_product_dir(tmp_path, "t", "P0")
    script = scripted(["A:X", "A:M", "A:N", "A:R"])
    outcomes = run_writers(script, tmp_path, ["A"])
    check_invariant(tmp_path, outcomes, ["A"])
