"""``dataset.get_data`` for a job process of a test: the real job, with the catalogue and data
folder the test names in the environment (only the test server's addresses)."""

import os
import time
from pathlib import Path

from orss.services import data, data_setup, dataset_data, find_data
from orss.services.data import Catalogue
from orss.services.jobs.context import JobContext


def get_data(
    parameters: dataset_data.GetDataParameters, context: JobContext
) -> dataset_data.GetDataResult:
    catalogue = Catalogue.model_validate_json(os.environ["ORSS_TEST_CATALOGUE"])
    root = Path(os.environ["ORSS_TEST_DATA_DIR"])
    data_setup.load_catalogue = data.load_catalogue = lambda: catalogue  # type: ignore[assignment]
    for module in (data, find_data):
        module.data_dir = lambda: root  # type: ignore[attr-defined]
    find_data._checkout = lambda _: None
    hold = os.environ.get("ORSS_TEST_HOLD")
    deadline = time.monotonic() + 120
    while hold and not Path(hold).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    return dataset_data.get_data_job(parameters, context)
