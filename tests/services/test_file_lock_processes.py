"""WP-2.14e: ``held`` excludes across processes, also while each holder removes the file."""

import subprocess
import sys
from pathlib import Path

_CONTEND = """
import os, sys, time
from pathlib import Path
from orss.services import file_lock

file_lock._PAUSE_S = 0.0005  # contend hard
folder = Path(sys.argv[1])
inside = folder / "inside"
while not (folder / "go").exists():
    time.sleep(0.01)
twice = 0
for _ in range(300):
    with file_lock.held(folder / "lock", lambda owner: None, remove=True):
        try:
            os.close(os.open(inside, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
        except OSError:
            twice += 1
        else:
            time.sleep(0.0001)
            inside.unlink(missing_ok=True)
print(twice)
"""


def test_no_two_processes_hold_a_lock_that_is_removed_on_release(tmp_path: Path) -> None:
    command = [sys.executable, "-c", _CONTEND, str(tmp_path)]
    others = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for _ in range(6)]
    try:
        (tmp_path / "go").touch()
        said = [other.communicate(timeout=180)[0].strip() for other in others]
    finally:
        for other in others:
            other.kill()
            other.wait()
    assert said == ["0"] * len(others)
    assert not (tmp_path / "lock").exists()
