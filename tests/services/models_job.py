"""``models.fetch`` for a job process of a test: the real job, with the index, cache and server
the test names in the environment."""

import os
from collections.abc import Callable
from pathlib import Path

from orss.scene.recipes.model_index import ModelIndex
from orss.services import model_jobs, models
from orss.services.data import Catalogue
from orss.services.jobs.context import JobContext
from orss.services.run import job


def wire(put: Callable[[object, str, object], None] = setattr) -> None:
    index = ModelIndex.model_validate_json(Path(os.environ["ORSS_TEST_MODELS_INDEX"]).read_bytes())
    cache = Path(os.environ["ORSS_TEST_MODELS_CACHE"]) / "models-v1"
    catalogue = Catalogue.model_validate(
        {"schema_version": "1.0.0", "hosts": ["127.0.0.1"], "datasets": [], "schemes": ["http"]}
    )
    put(models, "shipped_index", lambda: index)
    put(models, "models_cache", lambda: cache)
    put(models, "load_catalogue", lambda: catalogue)
    put(models, "BASE_URL", os.environ["ORSS_TEST_MODELS_URL"])


def fetch_job(
    parameters: model_jobs.ModelFetchParameters, context: JobContext
) -> model_jobs.ModelFetchResult:
    wire()
    return model_jobs.model_fetch_job(parameters, context)


def render_job(parameters: job.RenderRunParameters, context: JobContext) -> job.RenderRunResult:
    """The real ``render.run``, seeing the test's published models."""
    wire()
    return job.render_run(parameters, context)
