"""Notices anything the vehicle is about to run into, whatever it is: a thing that comes closer grows in the picture.

traffic.py only knows cars, bikes and people. This looks at a small window just above the vehicle's roof. There the
road itself is still some 40 m away, and what reaches above the horizon there stands in the way: a truck with an odd
load, a trailer, a wall. Points are followed from one picture to the next; how fast a group of them spreads out gives
the time until the camera would be there, without knowing what it is, how big it is or how far away.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

WIDTH = 960  # pixels the picture is shrunk to
TOP, HORIZON = 0.36, 0.43  # parts of the height; sign gantries are above TOP when they come near
HALF = 0.11  # width of the window to each side of the vehicle's middle
POINTS = 8  # a group needs this many
EVERY_S = 0.115  # between two pictures: closer together, too little has grown to be measured
MAX_GAP_S = 0.5  # older pictures differ too much


def _group(p: np.ndarray, q: np.ndarray, dt: float, horizon: float) -> tuple[float, np.ndarray] | None:
    """The largest group of points that moves and grows as one: (growth per second, its members)."""
    matrix, inside = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=0.8)
    if matrix is None:
        return None
    inside = inside.ravel() > 0
    if inside.sum() < POINTS:
        return None
    return float(np.log(np.hypot(matrix[0, 0], matrix[1, 0]))) / dt, inside


class Looming:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last: tuple[float, np.ndarray] | None = None
        self._rates: deque[tuple[float, float]] = deque(maxlen=4)

    def see(self, frame: np.ndarray, middle: float, roof: float, now: float) -> float:
        """``middle`` and ``roof``: where the own vehicle is in the picture (0..1). Returns how fast the thing in
        front grows, per second; 1 / that is the time until the camera reaches it. 0.0 = nothing."""
        h, w = frame.shape[:2]
        high = round(h * WIDTH / w)
        grey = cv2.cvtColor(cv2.resize(frame, (WIDTH, high), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        last, self._last = self._last, (now, grey)
        if last is None or last[1].shape != grey.shape or not 0.0 < now - last[0] <= MAX_GAP_S:
            self._rates.clear()
            return 0.0
        self._rates.append((now, self._growth(last[1], grey, now - last[0], middle, min(roof, HORIZON + 0.1))))
        if len(self._rates) < 3:
            return 0.0
        return max(0.0, float(np.median([r for _, r in list(self._rates)[-3:]])))

    def _growth(self, before: np.ndarray, after: np.ndarray, dt: float, middle: float, roof: float) -> float:
        h, w = before.shape
        mask = np.zeros_like(before)
        mask[round(TOP * h):round(roof * h), max(0, round((middle - HALF) * w)):round((middle + HALF) * w)] = 255
        p = cv2.goodFeaturesToTrack(before, 150, 0.01, 4, mask=mask)
        if p is None or len(p) < POINTS:
            return 0.0
        how = dict(winSize=(17, 17), maxLevel=3)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, p, None, **how)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(after, before, q, None, **how)
        p, q, back = (x.reshape(-1, 2) for x in (p, q, back))
        good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(p - back).max(1) < 0.7)
        p, q = p[good], q[good]
        fastest = 0.0
        for _ in range(3):  # the thing in front, what is behind it, the road
            if len(p) < POINTS:
                break
            found = _group(p, q, dt, HORIZON * h)
            if found is None:
                break
            rate, inside = found
            x, y = p[inside, 0] / w, p[inside, 1] / h
            # The road grows too, but never above the horizon, and what is beside the way is not in the middle.
            stands = np.ptp(y) > 0.04 and np.ptp(x) > 0.05
            across = ((y < HORIZON - 0.01) & (np.abs(x - middle) < 0.04)).sum() >= 3
            if stands and across:
                fastest = max(fastest, rate)
            p, q = p[~inside], q[~inside]
        return fastest
