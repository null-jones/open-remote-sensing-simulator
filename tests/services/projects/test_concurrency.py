"""WP-1.8 AC2/AC6: concurrent saves from real, freshly spawned processes never lose a revision
or corrupt the store.

Each worker is a new Python interpreter (``sys.executable -I -c``), the same as a ``spawn``
start method. Workers wait on a file so that they start saving at the same moment.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orss.errors import ProjectExistsError
from orss.services.projects import (
    create_project,
    describe_project,
    document_history,
    get_document,
    open_project,
    save_document,
    verify_project,
)

WORKER = r"""
import json, sys, time
from pathlib import Path
from orss.errors import RevisionConflictError, ProjectExistsError
from orss.services.projects import (
    create_project, describe_project, get_document, patch_document, save_document, open_project,
)

mode, root, worker = sys.argv[1], sys.argv[2], int(sys.argv[3])
count, go = int(sys.argv[4]), sys.argv[5]
deadline = time.time() + 60
while not Path(go).exists():
    if time.time() > deadline:
        sys.exit("no start signal")
    time.sleep(0.001)
out = {"conflicts": 0, "won": 0, "lost": 0, "revisions": []}
if mode == "patch":
    for i in range(count):
        while True:
            current = get_document(root, "atmosphere", "a")
            try:
                r = patch_document(
                    root, "atmosphere", "a",
                    {"metadata": {"name": f"worker {worker} save {i}"}},
                    patch_format="merge_patch",
                    base_revision=current.revision.revision_id, author=f"w{worker}",
                )
            except RevisionConflictError as exc:
                assert exc.current_revision_id and exc.current_number >= 1
                out["conflicts"] += 1
                continue
            assert r.saved and r.revision is not None
            out["revisions"].append(r.revision.revision_id)
            break
elif mode == "create":
    text = Path(sys.argv[6]).read_text()
    for i in range(count):
        try:
            save_document(
                root, "atmosphere", f"doc{i}", text.replace("name: ", f"name: w{worker} ", 1),
                author=f"w{worker}",
            )
            out["won"] += 1
        except RevisionConflictError as exc:
            out["lost"] += 1
            assert exc.current_revision_id
elif mode == "create_project":
    try:
        create_project(root, f"worker {worker}")
        out["won"] += 1
    except ProjectExistsError:
        out["lost"] += 1
elif mode == "read":
    for i in range(count):
        d = describe_project(root)
        open_project(root)
        for doc in d.documents:
            get_document(root, doc.kind, doc.name)
    out["won"] = count
print(json.dumps(out))
"""


def _spawn(
    mode: str, root: Path, worker: int, count: int, go: Path, env: dict[str, str], extra: str = ""
) -> subprocess.Popen[str]:
    args = [sys.executable, "-I", "-c", WORKER, mode, str(root), str(worker), str(count), str(go)]
    if extra:
        args.append(extra)
    return subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )


def _run_workers(procs: list[subprocess.Popen[str]], go: Path) -> list[dict[str, object]]:
    time.sleep(1.5)  # let every interpreter reach the start gate
    go.write_text("go")
    results = []
    for proc in procs:
        out, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err
        results.append(json.loads(out))
    return results


@pytest.mark.parametrize("round_number", range(4))
def test_concurrent_saves_of_one_document_lose_nothing(
    tmp_path: Path, atmosphere_text: str, clean_subprocess_env: dict[str, str], round_number: int
) -> None:
    root = tmp_path / "p"
    create_project(root, "Concurrent")
    save_document(root, "atmosphere", "a", atmosphere_text)
    workers, saves = 4, 6
    go = tmp_path / "go"
    results = _run_workers(
        [_spawn("patch", root, w, saves, go, clean_subprocess_env) for w in range(workers)], go
    )
    history = document_history(root, "atmosphere", "a")
    assert history.total == 1 + workers * saves  # no lost revision
    reported = {rev for r in results for rev in r["revisions"]}  # type: ignore[attr-defined]
    assert len(reported) == workers * saves
    assert reported == {
        r.revision_id for r in history.revisions[:-1]
    }  # each reported one is stored
    chain = list(reversed(history.revisions))
    assert [r.number for r in chain] == list(range(1, len(chain) + 1))
    assert all(chain[i].parent_id == chain[i - 1].revision_id for i in range(1, len(chain)))
    names = {get_document(root, "atmosphere", "a", r.number).text for r in chain}
    assert len(names) == len(chain)  # every revision holds distinct content
    assert verify_project(root).ok  # records, hashes and the documents/ view all agree
    assert (root / "documents" / "atmospheres" / "a.yaml").read_text("utf-8") == get_document(
        root, "atmosphere", "a"
    ).text
    leftovers = [p for p in root.rglob("*") if p.name.endswith(".tmp")]
    assert leftovers == []
    if round_number == 0:  # with four writers on six saves each, contention is certain
        assert sum(r["conflicts"] for r in results) > 0  # type: ignore[misc]


def test_two_processes_creating_the_same_documents_exactly_one_wins_each(
    tmp_path: Path, atmosphere_text: str, clean_subprocess_env: dict[str, str]
) -> None:
    root = tmp_path / "p"
    create_project(root, "Race")
    source = tmp_path / "atmosphere.yaml"
    source.write_text(atmosphere_text)
    go = tmp_path / "go"
    count = 15
    results = _run_workers(
        [_spawn("create", root, w, count, go, clean_subprocess_env, str(source)) for w in range(3)],
        go,
    )
    assert sum(r["won"] for r in results) == count  # type: ignore[misc]
    assert sum(r["lost"] for r in results) == 2 * count  # type: ignore[misc]
    description = describe_project(root)
    assert len(description.documents) == count
    assert all(d.revision_count == 1 for d in description.documents)
    assert verify_project(root).ok


def test_two_processes_creating_the_same_project_exactly_one_wins(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    root = tmp_path / "p"
    go = tmp_path / "go"
    results = _run_workers(
        [_spawn("create_project", root, w, 1, go, clean_subprocess_env) for w in range(4)], go
    )
    assert sum(r["won"] for r in results) == 1  # type: ignore[misc]
    assert sum(r["lost"] for r in results) == 3  # type: ignore[misc]
    assert open_project(root).root == str(root.resolve())
    assert verify_project(root).ok
    with pytest.raises(ProjectExistsError):
        create_project(root, "again")


def test_a_project_opened_by_two_processes_while_a_third_saves(
    tmp_path: Path, atmosphere_text: str, clean_subprocess_env: dict[str, str]
) -> None:
    root = tmp_path / "p"
    create_project(root, "Shared")
    save_document(root, "atmosphere", "a", atmosphere_text)
    go = tmp_path / "go"
    procs = [
        _spawn("read", root, 0, 15, go, clean_subprocess_env),
        _spawn("read", root, 1, 15, go, clean_subprocess_env),
        _spawn("patch", root, 2, 8, go, clean_subprocess_env),
    ]
    results = _run_workers(procs, go)
    assert results[0]["won"] == results[1]["won"] == 15
    assert document_history(root, "atmosphere", "a").total == 9
    assert verify_project(root).ok
