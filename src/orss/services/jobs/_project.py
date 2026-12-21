"""The one place where the job runner asks the project store who owns a directory.

A job records the ``project_id`` of the project it was submitted for. A project that is deleted
and created again under the same slug is another project with another id; the worker and the
partial-output marker call :func:`current_project_id` and refuse when it differs.
"""

from pathlib import Path

__all__ = ["current_project_id"]


def current_project_id(project_root: str) -> str:
    """The ``project_id`` in the manifest of the project at ``project_root`` (read now).

    Raises:
        orss.errors.ProjectError: there is no valid project there.
    """
    # The manifest reader loads pydantic and YAML only: the worker must not import the
    # document store. It is a private name of the project package (the project-store branch
    # may expose a public one; swap the import here, nowhere else).
    from orss.services.projects._store import read_manifest

    return read_manifest(Path(project_root)).project_id
