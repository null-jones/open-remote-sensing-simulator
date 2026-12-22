"""The queue in front of heavy image work admits exactly ``slots + max_waiting`` requests."""

import asyncio
import threading
from typing import Any, cast

import pytest
from starlette.requests import Request

from orss.api.errors import ApiError
from orss.api.gate import Gate


class _Connected:
    """A request whose client stays; ``ticks`` event-loop turns pass in each check."""

    def __init__(self, ticks: int) -> None:
        self.ticks = ticks

    async def is_disconnected(self) -> bool:
        for _ in range(self.ticks):
            await asyncio.sleep(0)
        return False


@pytest.mark.parametrize("ticks", [0, 1, 5])
@pytest.mark.parametrize("spread", [0, 1, 3])
def test_a_burst_fills_the_queue_exactly(ticks: int, spread: int) -> None:
    """However the arrivals interleave with slots being granted, a burst of three more than fit
    has exactly three refused: none early (a granted request is not waiting), none let past."""
    release = threading.Event()

    async def burst() -> list[Any]:
        gate = Gate(slots=2, max_waiting=4)
        calls = []
        for _ in range(2 + 4 + 3):
            request = cast(Request, _Connected(ticks))
            calls.append(asyncio.ensure_future(gate.run(request, lambda: release.wait(30))))
            for _ in range(spread):
                await asyncio.sleep(0)
        # The refusals need no slot, so they finish while everything else is held.
        while sum(call.done() for call in calls) < 3:
            await asyncio.sleep(0.001)
        release.set()
        results = await asyncio.gather(*calls, return_exceptions=True)
        assert gate.waiting == 0
        return results

    results = asyncio.run(asyncio.wait_for(burst(), 20))
    refused = [r for r in results if isinstance(r, ApiError)]
    assert [r.info.code for r in refused] == ["busy"] * 3
    assert results.count(True) == 6
