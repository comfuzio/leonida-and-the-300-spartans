"""Shooting range, fifth part: does the character still stand where it stood when the groups were learned? Groundwork: the app does
not use it yet.

The character creeps forward from round to round, so the targets come up somewhere else than the book says. ``compare`` looks for the
same corners and edges in the start picture and in the one from now: they lie further apart the closer one has come. ``Keeper`` gives
the steps back before a round, one at a time, looks again after each one, and refuses to start when it does not fit in the end.

``moved`` tells how far the view turned from one picture to the next. range_aim.py takes that for the truth about the stick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from traffic import FOCAL

W = 640
LEAST, SHARE = 25, 0.35  # so many landmarks have to be found again, and such a part of all that look alike
MOVED_W, CLEAR = 512, 0.12  # the picture is made so small for ``moved``; how clear the answer has to be
HUD = ((0.0, 0.72, 0.30, 1.0), (0.70, 0.0, 1.0, 0.22), (0.0, 0.0, 0.30, 0.22), (0.38, 0.55, 1.0, 1.0))  # minimap, displays, weapon


@dataclass(frozen=True)
class Fit:
    """How this picture differs from the start picture."""

    sure: bool
    turn: float = 0.0  # degrees to the right of it
    tilt: float = 0.0
    closer: float = 0.0  # 0.1: a tenth of the way to the landmarks closer; negative: further away
    landmarks: int = 0


@dataclass(frozen=True)
class Move:
    turn: float = 0.0  # degrees to turn
    tilt: float = 0.0
    walk: float = 0.0  # seconds forward; negative: back
    ready: bool = False
    refused: str = ""


def _grey(frame: np.ndarray, width: int) -> np.ndarray:
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (width, round(width * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)


def _corners(frame: np.ndarray):
    g = cv2.createCLAHE(3.0, (8, 8)).apply(_grey(frame, W))  # evening and noon look more alike
    mask = np.full(g.shape, 255, np.uint8)
    for x0, y0, x1, y1 in HUD:
        mask[round(y0 * g.shape[0]):round(y1 * g.shape[0]), round(x0 * W):round(x1 * W)] = 0
    points, what = cv2.ORB_create(1500, fastThreshold=10).detectAndCompute(g, mask)
    return np.array([p.pt for p in points], np.float32).reshape(-1, 2), what, g.shape[0]


def compare(start: np.ndarray, now: np.ndarray, focal: float = FOCAL) -> Fit:
    """``focal``: of the camera, in picture widths; another one while aiming."""
    (a, da, h), (b, db, _) = _corners(start), _corners(now)
    if da is None or db is None or len(a) < LEAST or len(b) < LEAST:
        return Fit(False)
    pairs = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(pairs) < LEAST:
        return Fit(False, landmarks=len(pairs))
    # Seen from the middle of the picture, so that the way there is the turning and the size is the way forward.
    middle = np.array([W / 2, h / 2], np.float32)
    pa, pb = np.array([a[m.queryIdx] for m in pairs]) - middle, np.array([b[m.trainIdx] for m in pairs]) - middle
    m, inside = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000, confidence=0.999)
    if m is None:
        return Fit(False, landmarks=len(pairs))
    n = int(inside.sum())
    size, lean = math.hypot(m[0, 0], m[1, 0]), math.degrees(math.atan2(m[1, 0], m[0, 0]))
    return Fit(n >= LEAST and n >= SHARE * len(pairs) and 0.6 < size < 1.7 and abs(lean) < 5.0,
               -math.degrees(math.atan(m[0, 2] / (focal * W))), math.degrees(math.atan(m[1, 2] / (focal * W))), 1 - 1 / size, n)


def moved(before: np.ndarray, now: np.ndarray, focal: float = FOCAL) -> tuple[float, float] | None:
    """Degrees that the view turned to the right and up between two pictures. None: cannot tell."""
    a, b = (_grey(f, MOVED_W).astype(np.float32) for f in (before, now))
    if a.shape != b.shape:
        return None
    top = slice(round(0.05 * a.shape[0]), round(0.60 * a.shape[0]))  # without the weapon, which turns along
    a, b = a[top], b[top]
    (x, y), clear = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F))
    if clear < CLEAR or abs(x) > 0.3 * a.shape[1] or abs(y) > 0.3 * a.shape[0]:
        return None
    return tuple(math.degrees(math.atan(v / (focal * MOVED_W))) for v in (-x, y))


class Keeper:
    """Back to the place of the start picture. Ask ``next`` with a picture that was taken after the last move had ended."""

    TURN, CLOSER = 1.0, 0.015  # degrees and part of the way that do not matter
    FAR = 0.35  # further away than that is not creeping, that is somewhere else
    TRIES = 14
    FIRST_S, MOST_S = 0.15, 0.6  # s of walking: the first step, to learn from; and at most

    def __init__(self, start: np.ndarray, focal: float = FOCAL) -> None:
        self.start, self.focal = start, focal
        self.tries = self._unsure = self._wrong = 0
        self._last: tuple[float, float] | None = None  # how close it was before the last step, and how long that was
        self._per_s = 0.0
        self.fit = Fit(False)

    def next(self, frame: np.ndarray) -> Move:
        fit = self.fit = compare(self.start, frame, self.focal)
        self.tries += 1
        if not fit.sure:
            self._unsure += 1
            return Move(refused="the place cannot be recognised") if self._unsure >= 3 else Move()
        self._unsure = 0
        if abs(fit.closer) > self.FAR:
            return Move(refused="this is another place")
        good = abs(fit.turn) <= self.TURN and abs(fit.tilt) <= self.TURN
        if good and abs(fit.closer) <= self.CLOSER:
            return Move(ready=True)
        if self.tries >= self.TRIES:
            return Move(refused="it does not fit after many tries")
        if not good:  # first look the same way: "back" means away from where one looks
            return Move(turn=-fit.turn, tilt=-fit.tilt)
        if self._last is not None:
            before, walked = self._last
            did = (fit.closer - before) / walked
            if did < 0.01:  # it did not get there: something is in the way, or the character cannot walk now
                self._wrong += 1
                if self._wrong >= 2:
                    return Move(refused="walking does not change anything")
            else:
                self._per_s, self._wrong = did, 0
        s = 0.8 * abs(fit.closer) / self._per_s if self._per_s else self.FIRST_S
        walk = -math.copysign(min(self.MOST_S, max(0.05, s)), fit.closer)
        self._last = fit.closer, walk
        return Move(walk=walk)
