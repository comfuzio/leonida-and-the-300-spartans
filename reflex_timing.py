"""Where the time goes between a picture and the controller, measured in the running loop."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

import numpy as np

NAMES = {
    "age": "picture age when it is used",
    "work": "calculating",
    "pad": "picture to pad command",
    "road": "picture to brake",  # ... or to the decision that no brake is needed: the way there is the same
}


class ReflexTiming:
    """Median and 95th percentile over the last seconds, worked out once per second. A picture counts from
    the moment it reaches this program: what the console, the stream and the capture card took before that
    cannot be seen from here."""

    WINDOW_S = 5.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._seen: dict[str, deque[tuple[float, float]]] = {n: deque() for n in NAMES}
        self._next = clock() + 1.0
        self.latest: dict[str, tuple[float, float]] = {}  # name -> (median, p95) in seconds

    def add(self, name: str, seconds: float) -> None:
        self._seen[name].append((self._clock(), max(0.0, seconds)))

    def report(self) -> str | None:
        """Once per second a line for the log; ``latest`` holds the same numbers."""
        now = self._clock()
        if now < self._next:
            return None
        self._next = now + 1.0
        self.latest = {}
        for name, seen in self._seen.items():
            while seen and now - seen[0][0] > self.WINDOW_S:
                seen.popleft()
            if seen:
                self.latest[name] = summary([s for _, s in seen])
        if not self.latest:
            return None
        return "Reflexes: " + ", ".join(f"{NAMES[n]} {m * 1000:.0f} ms (p95 {p * 1000:.0f})"
                                        for n, (m, p) in self.latest.items())


def summary(seconds: list[float]) -> tuple[float, float]:
    """(median, 95th percentile)"""
    return float(np.median(seconds)), float(np.percentile(seconds, 95))
