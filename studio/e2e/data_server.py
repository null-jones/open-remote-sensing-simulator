"""`orss serve` as an installed ORSS on an empty computer, with a catalogue of a test's own.

The catalogue names a server on the loopback interface. It is put in place as the backend's
own tests do it (tests/api/test_data.py): no setting of the shipped application can name a host.

    python studio/e2e/data_server.py CATALOGUE.json serve --workspace ...
    python studio/e2e/data_server.py shipped@http://127.0.0.1:PORT/data-v1 serve ...

`shipped@` takes the shipped catalogue with every address moved there. With
ORSS_TEST_INCLUDED=FOLDER the application "came with" the data-v1 files of that folder.
ORSS_TEST_MODELS_DIR=FOLDER takes the published models from the made-up release in that folder
(e2e/models_files.py), downloaded from ORSS_TEST_MODELS_URL.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

from orss import _folders
from orss._folders import data_dir
from orss.cli.main import app
from orss.services import data, data_jobs, data_setup, find_data, model_jobs
from orss.services.data import Catalogue
from orss.services.jobs.models import OperationSpec


def shipped(base: str) -> Catalogue:
    """The shipped catalogue, its files served from ``base``."""
    document = data.load_catalogue().model_dump(mode="json")
    sets = [s["files"] for s in document["datasets"]]
    sets += [[s[k] for k in ("ready", "ready_notice") if s.get(k)] for s in document["built"]]
    for file in (f for files in sets for f in files):
        file["url"] = f"{base}/{file['file']}"
        file["fallback"] = []
    document.update(hosts=["127.0.0.1"], schemes=["http"])
    return Catalogue.model_validate(document)


named = sys.argv[1]
catalogue = (
    shipped(named.removeprefix("shipped@"))
    if named.startswith("shipped@")
    else Catalogue.model_validate_json(Path(named).read_text(encoding="utf-8"))
)
if source := os.environ.get("ORSS_TEST_INCLUDED"):
    included = Path(tempfile.mkdtemp(dir=Path.home()))
    sets = [(d.folder, d.files) for d in catalogue.datasets]
    sets += [
        (b.ready_folder or b.folder, [f for f in (b.ready, b.ready_notice) if f])
        for b in catalogue.built
    ]
    for folder, files in sets:
        if folder.startswith("data-v1/"):
            (included / folder).mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copyfile(Path(source) / file.file, included / folder / file.file)
    for module in (_folders, data, find_data):
        module.included_dir = lambda: included  # type: ignore[attr-defined]
data.load_catalogue = data_setup.load_catalogue = lambda: catalogue  # type: ignore[assignment]
# no checkout: what lies beside the sources is not this computer's data
find_data._checkout = lambda _: None
os.environ["ORSS_TEST_CATALOGUE"] = catalogue.model_dump_json()
os.environ["ORSS_TEST_DATA_DIR"] = str(data_dir())  # under the test's HOME
data_jobs._SPEC = OperationSpec(
    name="data.fetch",
    function="tests.services.data_job:fetch_job",
    parameters="orss.services.data_jobs:FetchParameters",
    result="orss.services.data_jobs:FetchResult",
    description="Fetch and build the data ORSS uses.",
)
if release := os.environ.get("ORSS_TEST_MODELS_DIR"):
    from tests.services.models_job import wire

    os.environ["ORSS_TEST_MODELS_INDEX"] = f"{release}/models-index.json"
    os.environ["ORSS_TEST_MODELS_CACHE"] = str(data_dir() / "models")
    wire()
    model_jobs._SPEC = OperationSpec(
        name="models.fetch",
        function="tests.services.models_job:fetch_job",
        parameters="orss.services.model_jobs:ModelFetchParameters",
        result="orss.services.model_jobs:ModelFetchResult",
        description="Fetch published 3D models a scene needs.",
    )
sys.argv = ["orss", *sys.argv[2:]]
app()
