"""WP-1.16h: the histories of the tiles in flight share one budget."""

from __future__ import annotations

import threading
import time

import pytest

from orss.render.ledger import Ledger, Share

#: far longer than anything here takes unless it waits forever
_HANG_S = 60.0


class _Tile(threading.Thread):
    """A tile of ``ledger`` in a thread of its own that does what it is told."""

    def __init__(self, ledger: Ledger, budget: int, limit: int) -> None:
        super().__init__(daemon=True)
        self.ledger, self.budget, self.limit = ledger, budget, limit
        self.share: Share | None = None
        self.stop = False
        self.failed: BaseException | None = None
        self._asked: int | None = None
        self._go = threading.Event()
        self._began = threading.Event()
        self.start()
        assert self._began.wait(_HANG_S)

    def check(self) -> None:
        if self.stop:
            raise KeyboardInterrupt

    def run(self) -> None:
        try:
            with self.ledger.share(self.budget, self.limit, self.check) as self.share:
                self._began.set()
                while True:
                    self._go.wait()
                    self._go.clear()
                    if self._asked is None:
                        return
                    if self._asked < 0:
                        raise ValueError("a tile that fails")
                    self.share.hold(self._asked)
                    self._asked = 0
        except BaseException as error:
            self.failed = error

    def ask(self, n_bytes: int | None) -> None:
        self._asked = n_bytes
        self._go.set()

    def granted(self) -> None:
        assert self.share is not None
        stop = time.monotonic() + _HANG_S
        while self._asked != 0:
            assert time.monotonic() < stop
            time.sleep(0.001)

    def end(self, how: int | None = None) -> None:
        self.ask(how)
        self.join(_HANG_S)
        assert not self.is_alive()


def _waits(ledger: Ledger, n: int = 1) -> None:
    stop = time.monotonic() + _HANG_S
    while ledger.waiting != n:
        assert time.monotonic() < stop
        time.sleep(0.001)


def test_c1_the_oldest_grows_to_its_limit_and_the_others_within_what_is_left() -> None:
    ledger = Ledger()
    oldest, second, third = (_Tile(ledger, 1000, 600) for _ in range(3))
    second.ask(300)
    second.granted()
    third.ask(100)
    third.granted()  # together 400, the budget less the oldest's limit
    third.ask(101)
    _waits(ledger)
    oldest.ask(600)
    oldest.granted()
    assert ledger.total_bytes == 1000
    oldest.end()
    # the second is the oldest now; the third still waits: 401 is more than 400
    assert ledger.total_bytes == 400
    _waits(ledger)
    second.ask(299)
    second.granted()
    third.granted()
    assert ledger.total_bytes == 400
    assert ledger.peak_bytes == 1000
    second.end()
    third.end()
    assert ledger.total_bytes == 0


def test_c4_the_oldest_finishing_last_leaves_nobody_waiting() -> None:
    ledger = Ledger()
    oldest, second, third = (_Tile(ledger, 500, 500) for _ in range(3))
    second.ask(200)
    third.ask(300)
    _waits(ledger, 2)
    oldest.ask(500)
    oldest.granted()
    oldest.end()
    second.granted()  # now the oldest
    _waits(ledger)
    second.end()
    third.granted()
    third.end()
    assert ledger.total_bytes == 0
    assert ledger.peak_bytes == 500


@pytest.mark.parametrize("cancelled", [False, True])
def test_c4_a_tile_that_fails_or_is_cancelled_gives_its_bytes_back(cancelled: bool) -> None:
    ledger = Ledger()
    oldest, second = (_Tile(ledger, 800, 500) for _ in range(2))
    second.ask(300)
    second.granted()
    third = _Tile(ledger, 800, 500)
    third.ask(200)
    _waits(ledger)
    if cancelled:
        second.ask(400)
        _waits(ledger, 2)
        third.stop = True
        third.join(_HANG_S)
        assert isinstance(third.failed, KeyboardInterrupt)
        second.stop = True
        second.join(_HANG_S)
        assert isinstance(second.failed, KeyboardInterrupt)
    else:
        second.end(-1)
        assert isinstance(second.failed, ValueError)
        third.granted()
        third.end()
    oldest.end()
    assert ledger.total_bytes == 0
    assert ledger.waiting == 0


def test_c1_asking_again_for_what_a_tile_holds_never_waits() -> None:
    ledger = Ledger()
    oldest, second = (_Tile(ledger, 1000, 600) for _ in range(2))
    second.ask(300)
    second.granted()
    oldest.ask(600)
    oldest.granted()  # together 900, past the budget less a limit
    second.ask(300)
    second.granted()
    oldest.end()
    second.end()
