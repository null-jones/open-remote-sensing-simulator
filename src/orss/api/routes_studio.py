"""The routes only ``orss studio`` has: proving itself to a second start, and quitting.

Under ``orss serve`` they answer 404. Quitting is a POST with a JSON body, so it falls under
the same token, Host and Origin rules as every other write (:mod:`orss.api.security`).
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Query

from orss.api.context import Context, ContextDep
from orss.api.errors import ApiError
from orss.api.models import Proof, QuitRequest, QuitResult
from orss.services.studio import StudioSession, running_jobs, stop_jobs

__all__ = ["router"]

router = APIRouter()


def _session(context: Context) -> StudioSession:
    if context.studio is None:
        raise ApiError(404, "not_found", "This server was not started by `orss studio`.")
    return context.studio


@router.get("/studio/hello", operation_id="helloStudio")
def hello(context: ContextDep, nonce: Annotated[str, Query(pattern=r"^[0-9a-f]{32}$")]) -> Proof:
    """Proof, without a token, that this server holds the token of the running Studio."""
    return Proof(proof=_session(context).proof(nonce))


@router.post("/studio/quit", operation_id="quitStudio")
def quit_studio(context: ContextDep, request: QuitRequest) -> QuitResult:
    """End the server. With jobs that have not ended, or that cannot be read, and no choice of
    what becomes of them, nothing is done and their number is returned."""
    session = _session(context)
    jobs: Literal["stop", "keep"] | None = request.jobs
    count = running_jobs(context.runner)
    if count != 0 and jobs is None:
        return QuitResult(quit=False, running_jobs=count)
    if jobs == "stop":
        stop_jobs(context.runner)
    session.on_quit()
    return QuitResult(quit=True, running_jobs=count)
