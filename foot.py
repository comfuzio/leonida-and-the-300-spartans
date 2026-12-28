"""On-foot precision: the last few metres to a collectible.

Sprinting toward the compass pin gets the character near a target, but it overshoots and cannot aim
at something only the screen shows (a glowing item, a pickup prompt). Here the AI points at the
item in the frame once; a local tracker then follows that spot every frame (template matching),
turns the camera to keep it centred and walks up to it, stopping when it is close (low in the
view) or lost. Then the AI looks again and presses the prompt.

Pure OpenCV/numpy so it can be tested on synthetic frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


MIN_WALK = 0.35  # games ignore a stick pushed less than about a quarter: the character would stand still


@dataclass
class TrackResult:
    found: bool
    x: float  # frame fractions, 0..1
    y: float
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels


class TargetTracker:
    """Follows the image patch around a point between frames.

    ``size`` is the patch side as a fraction of the frame height. The search window is limited to
    ``search`` (fraction of the frame) around the last position, so a similar object elsewhere
    cannot steal the track. The template is refreshed while the match is strong, which follows the
    slow growth of an object you walk toward. ``max_misses``: it is lost after so many misses in a row at 24
    pictures a second; at other rates after the same time.
    """

    RATE = 24.0
    REFRESH_S = 0.15

    def __init__(self, frame: np.ndarray, x: float, y: float, size: float = 0.09, search: float = 0.22,
                 min_score: float = 0.5, max_misses: int = 4) -> None:
        self.size, self.search, self.min_score, self.max_misses = size, search, min_score, max_misses
        self.x, self.y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        self.misses = 0
        self.hits = 0
        self._now = self._hit_t = self._tmpl_t = float("nan")  # set by the first picture
        self.score = 1.0
        self._tmpl = self._patch(self._gray(frame), self.x, self.y)

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    def _half(self, h: int) -> int:
        return max(6, int(self.size * h / 2))

    def _patch(self, gray: np.ndarray, x: float, y: float) -> np.ndarray:
        h, w = gray.shape[:2]
        half = self._half(h)
        cx = min(max(int(x * w), half), w - half - 1)
        cy = min(max(int(y * h), half), h - half - 1)
        return gray[cy - half: cy + half, cx - half: cx + half].copy()

    @property
    def lost(self) -> bool:
        gone = self._now - self._hit_t
        return self.misses >= min(2, self.max_misses) and gone >= (self.max_misses - 0.5) / self.RATE

    def update(self, frame: np.ndarray, now: float | None = None) -> TrackResult:
        self._now = now = time.monotonic() if now is None else now
        if self._hit_t != self._hit_t:  # nan: the first picture
            self._hit_t, self._tmpl_t = now - 1.0 / self.RATE, now - 1.0 / self.RATE
        gray = self._gray(frame)
        h, w = gray.shape[:2]
        half = self._half(h)
        sx, sy = int(self.search * w), int(self.search * h)
        cx, cy = int(self.x * w), int(self.y * h)
        x0, y0 = max(0, cx - sx - half), max(0, cy - sy - half)
        x1, y1 = min(w, cx + sx + half), min(h, cy + sy + half)
        region = gray[y0:y1, x0:x1]
        th, tw = self._tmpl.shape[:2]
        box = (cx - half, cy - half, cx + half, cy + half)
        if region.shape[0] < th or region.shape[1] < tw or float(self._tmpl.std()) < 1.0:
            self.misses += 1  # flat template (nothing to follow) or window off the frame
            return TrackResult(False, self.x, self.y, 0.0, box)
        res = cv2.matchTemplate(region, self._tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        self.score = float(score)
        if score < self.min_score:
            self.misses += 1
            return TrackResult(False, self.x, self.y, self.score, box)
        self.misses, self._hit_t = 0, now
        self.hits += 1
        mx, my = x0 + loc[0] + tw // 2, y0 + loc[1] + th // 2
        self.x, self.y = mx / w, my / h
        if score > 0.8 and now - self._tmpl_t >= self.REFRESH_S:
            self._tmpl, self._tmpl_t = self._patch(gray, self.x, self.y), now  # follow slow changes in size and light
        return TrackResult(True, self.x, self.y, self.score, (mx - tw // 2, my - th // 2, mx + tw // 2, my + th // 2))


@dataclass
class FootOutput:
    lx: float
    ly: float
    rx: float
    ry: float
    arrived: bool


class ApproachController:
    """Camera on the target, then walk to it.

    Turn first (no walking while the target is far off-centre, so the character does not curve
    past it), walk slowly once it is roughly ahead, and report ``arrived`` when it has moved low in
    the view - for a third-person camera that means it is at the character's feet.
    """

    def __init__(self, turn_gain: float = 1.6, max_turn: float = 0.55, aligned: float = 0.1,
                 walk: float = 0.6, arrive_y: float = 0.8) -> None:
        self.turn_gain, self.max_turn, self.aligned = turn_gain, max_turn, aligned
        self.walk, self.arrive_y = walk, arrive_y

    def update(self, track: TrackResult, speed: float = 1.0) -> FootOutput:
        if not track.found:
            return FootOutput(0.0, 0.0, 0.0, 0.0, False)
        if track.y >= self.arrive_y:
            return FootOutput(0.0, 0.0, 0.0, 0.0, True)
        dx = track.x - 0.5
        rx = max(-self.max_turn, min(self.max_turn, self.turn_gain * dx))
        if abs(dx) > self.aligned * 2:
            return FootOutput(0.0, 0.0, rx, 0.0, False)  # turn in place
        # closer to the bottom = closer to the target: ease off so it does not overshoot
        closeness = max(0.0, min(1.0, (track.y - 0.5) / max(0.05, self.arrive_y - 0.5)))
        ly = self.walk * max(0.2, min(1.0, speed)) * (1.0 - 0.5 * closeness)
        if abs(dx) > self.aligned:
            ly *= 0.5
        ly = max(MIN_WALK, ly)
        return FootOutput(0.0, round(ly, 3), rx, 0.0, False)


def draw_target(frame: np.ndarray, track: TrackResult | None) -> np.ndarray:
    """Marks the tracked target on the GUI video (in place)."""
    if track is None:
        return frame
    x0, y0, x1, y1 = track.box
    col = (100, 230, 255) if track.found else (68, 68, 239)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 0), 3, cv2.LINE_AA)
    cv2.rectangle(frame, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cv2.drawMarker(frame, (cx, cy), col, cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)
    return frame
