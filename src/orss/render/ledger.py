"""The memory the path histories of the tiles in flight may take together.

Every tile counts what its histories take and asks before they grow. The tile that has been in
work longest may always have its own limit, ``L``; any other may grow only while the sum stays at
or below ``B - L`` (``B`` the budget), and waits otherwise. So the sum never passes ``B`` (or
``L``, where ``B`` is smaller), and one tile can always go on: when it ends, the next is the
oldest. Waiting changes no result, only time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

__all__ = ["LEDGER", "Ledger", "Share"]

#: how often a waiting tile looks whether it has been cancelled, seconds
_LOOK_S = 0.05


class Share:
    """One tile's part of a :class:`Ledger`."""

    def __init__(
        self,
        ledger: Ledger,
        budget_bytes: int,
        limit_bytes: int,
        check: Callable[[], None] | None,
    ) -> None:
        self.ledger, self.budget_bytes, self.limit_bytes = ledger, budget_bytes, limit_bytes
        self.check = check
        self.held_bytes = 0

    def hold(self, n_bytes: int) -> None:
        """Count ``n_bytes`` for this tile instead of what it counted before, once it may.

        Less is always granted. ``check`` is called while waiting, and what it raises ends the
        wait.
        """
        self.ledger._hold(self, n_bytes)


class Ledger:
    """One counter of the bytes held by the tiles in flight."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        #: in the order in which the tiles began, so the first is the oldest
        self._shares: dict[Share, None] = {}
        self.total_bytes = 0
        self.peak_bytes = 0
        self.waiting = 0
        self.waited = 0  # holds that had to wait, in all

    @contextmanager
    def share(
        self, budget_bytes: int, limit_bytes: int, check: Callable[[], None] | None = None
    ) -> Iterator[Share]:
        """A tile's share, given back however the tile ends."""
        share = Share(self, budget_bytes, limit_bytes, check)
        with self._changed:
            self._shares[share] = None
        try:
            yield share
        finally:
            with self._changed:
                self.total_bytes -= share.held_bytes
                del self._shares[share]
                self._changed.notify_all()

    def _may(self, share: Share, n_bytes: int) -> bool:
        more = n_bytes - share.held_bytes
        if more <= 0 or next(iter(self._shares)) is share:
            return True
        return self.total_bytes + more <= share.budget_bytes - share.limit_bytes

    def _hold(self, share: Share, n_bytes: int) -> None:
        with self._changed:
            if not self._may(share, n_bytes):
                self.waiting += 1
                self.waited += 1
                try:
                    while not self._may(share, n_bytes):
                        self._changed.wait(_LOOK_S)
                        if share.check is not None:
                            share.check()
                finally:
                    self.waiting -= 1
            less = n_bytes < share.held_bytes
            self.total_bytes += n_bytes - share.held_bytes
            share.held_bytes = n_bytes
            self.peak_bytes = max(self.peak_bytes, self.total_bytes)
            if less:
                self._changed.notify_all()


#: every tile of the process shares it, whatever renderer traces it
LEDGER = Ledger()
