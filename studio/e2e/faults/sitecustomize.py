"""Faults for the journeys of the Datasets page (datasets-running.spec.ts), in the server and
its workers: files in the folder ``ORSS_E2E_FAULTS`` turn them on.

``disk``: no disk is free. ``render``: every image fails to be made. ``hold``: holds a number
n; a process makes n images and then waits until the file is gone.
"""

import os
import shutil
import tempfile
import time
from pathlib import Path

_flags = os.environ.get("ORSS_E2E_FAULTS")

if _flags:
    _folder = Path(_flags)
    _disk_usage = shutil.disk_usage
    _mkdtemp = tempfile.mkdtemp
    _images = 0

    def disk_usage(path):
        found = _disk_usage(path)
        return found._replace(free=1000) if (_folder / "disk").exists() else found

    def mkdtemp(suffix=None, prefix=None, dir=None):
        global _images
        # the work folder of one image
        if prefix and prefix.startswith(".work-"):
            hold = _folder / "hold"
            while hold.exists() and _images >= int(hold.read_text() or 0):
                time.sleep(0.1)
            _images += 1
            if (_folder / "render").exists():
                raise RuntimeError("the renderer stopped")
        return _mkdtemp(suffix, prefix, dir)

    shutil.disk_usage = disk_usage
    tempfile.mkdtemp = mkdtemp
