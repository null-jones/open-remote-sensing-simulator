"""A stand-in for ``render.run`` that publishes pictures when told to, for the HTTP tests."""

import io
import os
import signal
import time
from datetime import UTC, datetime

from PIL import Image
from pydantic import BaseModel, ConfigDict

from orss.services.jobs.context import JobContext
from orss.services.run.preview import LiveState


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pictures: int = 1
    #: what to do after the pictures: "wait" (until cancelled), "fail", "die" or "succeed"
    then: str = "wait"


class Result(BaseModel):
    model_config = ConfigDict(frozen=True)

    done: bool = True


def png(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), (shade, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


def state(version: int) -> str:
    return LiveState(
        version=version,
        stage="rendering",
        width=8,
        height=6,
        image_width=8,
        image_height=6,
        tile_px=8,
        tile_columns=1,
        tile_rows=1,
        tiles=("coarse",),
        tiles_done=0,
        tiles_total=1,
        samples_per_pixel=4,
        samples_done=0,
        samples_total=192,
        preview_samples=192,
        white=0.4,
        updated_utc=datetime.now(UTC),
    ).model_dump_json()


def publish(parameters: Parameters, context: JobContext) -> Result:
    context.progress.report(0.1, "rendering tile 1 of 1")
    for number in range(1, parameters.pictures + 1):
        context.progress.publish_preview(png(number), state(number))
    # never for hours: a job a test failed to cancel must not stay
    deadline = time.monotonic() + 600.0
    if parameters.then == "wait":
        while time.monotonic() < deadline:
            context.cancel.raise_if_cancelled()
            time.sleep(0.05)
    # give the test time to see the picture
    while not (context.output_dir / "go").exists():  # type: ignore[operator]
        if time.monotonic() > deadline:
            raise TimeoutError("nobody said go")
        time.sleep(0.05)
    (context.output_dir / "go").unlink()  # type: ignore[operator]
    if parameters.then == "fail":
        raise ValueError("boom")
    if parameters.then == "die":
        os.kill(os.getpid(), signal.SIGKILL)
    context.output_path("quicklook.png").write_bytes(png(200))
    return Result()
