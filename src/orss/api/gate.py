"""Admission of heavy work (whole-layer reads) without tying up the thread pool.

Waiting happens on the event loop, so a queued request costs no thread; one whose client has
gone is dropped before it starts; the queue is bounded.
"""

import asyncio
import contextlib
from collections.abc import Callable

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request

from orss.api.errors import ApiError

__all__ = ["Gate"]

_DISCONNECT_POLL_S = 0.05


class Gate:
    def __init__(self, slots: int = 2, max_waiting: int = 16) -> None:
        self.max_waiting = max_waiting
        self.waiting = 0
        self._capacity = slots + max_waiting
        self._admitted = 0
        self._slots = asyncio.Semaphore(slots)

    async def run[T](self, request: Request, work: Callable[[], T]) -> T:
        """``work()`` in the thread pool once a slot is free.

        Raises:
            ApiError: 503 ``busy`` with a full queue; 503 ``client_gone`` (which nobody
                receives) when the client disconnected while waiting.
        """
        # Admitted requests are counted, not the semaphore's state: a slot is granted a few
        # event-loop turns after it is asked for, so a burst would be refused early or let past.
        if self._admitted >= self._capacity:
            raise ApiError(
                503, "busy", "Too many image requests are waiting; try again in a moment."
            )
        self._admitted += 1
        try:
            self.waiting += 1
            try:
                await self._acquire(request)
            finally:
                self.waiting -= 1
            try:
                return await run_in_threadpool(work)
            finally:
                self._slots.release()
        finally:
            self._admitted -= 1

    async def _acquire(self, request: Request) -> None:
        turn = asyncio.ensure_future(self._slots.acquire())
        acquired = False
        try:
            while True:
                # The first call takes the request's (empty) body; later ones see a disconnect.
                await request.is_disconnected()
                done, _ = await asyncio.wait({turn}, timeout=_DISCONNECT_POLL_S)
                if await request.is_disconnected():
                    raise ApiError(503, "client_gone", "The client closed the connection.")
                if done:
                    acquired = True
                    return
        finally:
            if not acquired:
                if turn.done() and not turn.cancelled():
                    self._slots.release()
                else:
                    turn.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await turn
