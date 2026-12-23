"""`orss serve` as an installed ORSS on an empty computer, with a catalogue of a test's own.

The catalogue (JSON) names a server on the loopback interface. It is put in place as the backend's
own tests do it (tests/api/test_data.py): no setting of the shipped application can name a host.

    python studio/e2e/data_server.py CATALOGUE.json serve --workspace ...
"""

import os
import sys
from pathlib import Path

from orss._folders import data_dir
from orss.cli.main import app
from orss.services import data, data_jobs, data_setup, find_data
from orss.services.data import Catalogue
from orss.services.jobs.models import OperationSpec

catalogue = Catalogue.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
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
sys.argv = ["orss", *sys.argv[2:]]
app()
