"""``data.fetch`` for a job process of a test: the real job, with the catalogue and data folder
the test names in the environment (only the test server's addresses)."""

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from orss.services import data, data_jobs, data_setup, find_data
from orss.services.data import Catalogue
from orss.services.jobs.context import JobContext


def fetch_job(parameters: data_jobs.FetchParameters, context: JobContext) -> data_jobs.FetchResult:
    catalogue = Catalogue.model_validate_json(os.environ["ORSS_TEST_CATALOGUE"])
    root = Path(os.environ["ORSS_TEST_DATA_DIR"])
    data_setup.load_catalogue = data.load_catalogue = lambda: catalogue  # type: ignore[assignment]
    for module in (data, find_data):
        module.data_dir = lambda: root  # type: ignore[attr-defined]
    find_data._checkout = lambda _: None
    return data_jobs.fetch_job(parameters, context)


class Nothing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Mark(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mark: str


def mark_job(parameters: Nothing, context: JobContext) -> Mark:
    """What the job's process last saw of the data folder's change mark."""
    return Mark(mark=os.environ.get("ORSS_FOUND_MARK", ""))
