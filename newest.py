"""The newest picture, handed from the thread that captures it to the one that uses it."""

from __future__ import annotations

import threading

import numpy as np


class Newest:
    def __init__(self, fps: float = 60.0) -> None:
        """``fps``: more pictures per second than that are left out before any work is done on them."""
        self.fps = fps
        self._changed = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._used_t = float("-inf")
        self._woken = False

    def due(self, arrived: float) -> bool:
        """Should the picture that arrives now be used? With some tolerance: pictures never come evenly."""
        if arrived - self._used_t < 0.75 / self.fps:
            return False
        self._used_t = arrived
        return True

    def put(self, frame: np.ndarray, arrived: float) -> None:
        with self._changed:
            self._frame, self._t = frame, arrived
            self._changed.notify_all()

    def get(self) -> tuple[np.ndarray | None, float]:
        """-> (picture, when it arrived)"""
        with self._changed:
            return self._frame, self._t

    def wait(self, seen_t: float, timeout: float) -> bool:
        """Sleeps until there is another picture than the one from ``seen_t``, or ``wake``; False: neither came
        in time."""
        with self._changed:
            got = self._changed.wait_for(lambda: self._t != seen_t or self._woken, timeout)
            self._woken = False
            return got

    def wake(self) -> None:
        """Something else is ready that the waiting thread should look at."""
        with self._changed:
            self._woken = True
            self._changed.notify_all()
