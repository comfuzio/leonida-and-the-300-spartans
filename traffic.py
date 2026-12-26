"""Cars and people in front: seen on this PC by a small recognition model, without AI calls.

The model is YOLOX-Nano (Megvii, Apache 2.0, see assets/yolox_LICENSE.txt), run by OpenCV in about 13 ms. From
the size of a car in the picture follows roughly how far away it is, and from how it grows, how fast it comes
nearer. The game's camera hangs behind the player's own vehicle, which is always in the picture too.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / "assets" / "yolox_nano.onnx"
SIZE = 416  # the model looks at a square of this many pixels
KINDS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO class -> name
RIDER = {"person", "bicycle", "motorcycle"}
# Real width and height in metres. A van is often called a truck, so that is not a lorry's size.
METRES = {"person": (0.6, 1.75), "bicycle": (0.6, 1.6), "motorcycle": (0.8, 1.6), "car": (1.9, 1.5),
          "bus": (2.5, 3.0), "truck": (2.2, 2.2)}
FOCAL = 1.03  # of the game's camera, in picture widths (own pickup: 1.9 m, 7 m away, 0.28 of the width)
OWN_M = 7.0  # camera to the player's vehicle
OWN_FRONT_M = 9.5  # camera to its front bumper


class Box(NamedTuple):
    """Something in the picture; the corners are fractions of its width and height."""
    kind: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


def _overlap(a: Box, b: Box) -> float:
    """Common area."""
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def _area(a: Box) -> float:
    return max(1e-6, (a.x1 - a.x0) * (a.y1 - a.y0))


def _part_of(b: Box, own: Box) -> bool:
    """Is that the own vehicle again, half of it, or its driver? A car close in front is largely behind the own
    vehicle too, but it reaches higher up in the picture and ends higher."""
    if _overlap(b, own) < 0.5 * _area(b):
        return False
    return b.y0 > own.y0 - 0.015 or b.y1 > own.y1 - 0.2 * (own.y1 - own.y0)


class Detector:
    def __init__(self, path: Path = MODEL_FILE) -> None:
        self.net = cv2.dnn.readNet(str(path))
        grid = []
        for stride in (8, 16, 32):
            n = SIZE // stride
            y, x = np.mgrid[:n, :n]
            grid.append(np.stack([x.ravel(), y.ravel(), np.full(n * n, stride)], 1))
        self._grid = np.concatenate(grid).astype(np.float32)
        self._kinds = list(KINDS)

    def __call__(self, frame: np.ndarray, hide: tuple[int, int, int, int] | None = None,
                 threshold: float = 0.35) -> list[Box]:
        """``hide``: pixels of the minimap, which the model may take for a car."""
        h, w = frame.shape[:2]
        r = SIZE / max(w, h)
        small = cv2.resize(frame, (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)
        if hide is not None:
            x0, y0, x1, y1 = (int(v * r) for v in hide)
            small[y0:y1, x0:x1] = 114
        square = np.full((SIZE, SIZE, 3), 114, np.uint8)
        square[:small.shape[0], :small.shape[1]] = small
        self.net.setInput(square.astype(np.float32).transpose(2, 0, 1)[None])
        out = self.net.forward().reshape(-1, 85)
        scores = out[:, 4:5] * out[:, 5:][:, self._kinds]
        best = scores.max(1)
        found = best > threshold
        if not found.any():
            return []
        out, grid, kind, best = out[found], self._grid[found], scores[found].argmax(1), best[found]
        middle = (out[:, :2] + grid[:, :2]) * grid[:, 2:]
        size = np.exp(out[:, 2:4]) * grid[:, 2:]
        boxes = np.concatenate([middle - size / 2, size], 1)
        sw, sh = w * r, h * r
        result = []
        for i in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), best.tolist(), threshold, 0.5)).ravel():
            x, y, bw, bh = boxes[i]
            result.append(Box(KINDS[self._kinds[kind[i]]], float(best[i]), max(0.0, x / sw), max(0.0, y / sh),
                              min(1.0, (x + bw) / sw), min(1.0, (y + bh) / sh)))
        return result


def own_vehicle(boxes: list[Box], last: Box | None = None) -> Box | None:
    """The player's vehicle: low in the middle, or where it was a moment ago."""
    if last is not None:
        same = [b for b in boxes if _overlap(b, last) > 0.5 * max(_area(b), _area(last))]
        if same:
            return max(same, key=lambda b: _overlap(b, last))
    low = [b for b in boxes if b.y1 > 0.74 and 0.33 < b.cx < 0.67 and b.x1 - b.x0 < 0.75]
    return max(low, key=lambda b: (b.y1, _area(b)), default=None)


def distance(box: Box, own: Box | None, aspect: float = 16 / 9) -> float:
    """Metres from the camera. The width of a car seen from the side says too near, the height of one that is
    half hidden says too far, so both are asked."""
    width, height = METRES[box.kind]
    by_height = height * FOCAL * aspect / max(1e-3, box.y1 - box.y0)
    by_width = width * FOCAL / max(1e-3, box.x1 - box.x0)
    if box.kind in RIDER:  # arms and poses change the width
        return by_height
    hidden = 0.0 if own is None else min(box.x1, own.x1) - max(box.x0, own.x0)
    if own is not None and own.kind not in RIDER and hidden > 0.6 * (box.x1 - box.x0) and own.y0 - 0.02 < box.y1 < own.y1:  # its wheels are behind the own vehicle
        return min(by_height, by_width)
    return max(by_height, by_width)


class Ahead(NamedTuple):
    box: Box
    gap: float  # metres between the bumpers


def in_the_way(boxes: list[Box], own: Box | None, steer: float = 0.0) -> Ahead | None:
    """The nearest one the vehicle would run into; None as long as the own vehicle is not known, because then the
    big car in the middle is probably itself. ``steer``: -1 left .. 1 right, bends the way."""
    if own is None:
        return None
    left = (own.cx - 0.5) * OWN_M / FOCAL  # metres beside the camera
    found = []
    for b in boxes:
        again = _overlap(b, own) > 0.55 * _area(own) and (own.kind in RIDER) == (b.kind in RIDER)
        if b == own or again or _part_of(b, own) or b.y1 > own.y1 + 0.05:
            continue  # itself, its driver, or beside and behind it
        if b.kind in RIDER and own.kind in RIDER and abs(b.cx - own.cx) < 0.06 and b.y1 > own.y1 - 0.2:
            continue  # the rider and the bike are two boxes
        far = distance(b, own)
        gap = far - OWN_FRONT_M
        if gap > 45.0:
            continue
        beside = (b.cx - 0.5) * far / FOCAL - left
        half = min(3.0, (b.x1 - b.x0) / 2 * far / FOCAL) + 0.9  # a car across the road is wider
        bend = steer * max(0.0, gap) ** 2 / 40.0  # the way the vehicle is about to take
        if abs(beside - bend) < half + 0.01 * max(0.0, gap):
            found.append(Ahead(b, max(0.0, gap)))
    return min(found, key=lambda a: a.gap, default=None)


STOP_GAP = 4.0  # metres: stand still behind it
EASE_S, BRAKE_S = 5.0, 3.0  # seconds until they would touch: gas off, brake
OWN_KEEP_S = 8.0  # its own place in the picture hardly changes
KEEP_S = 0.7  # the model misses a car now and then
ASK_S = 12.0  # standing behind the same thing: the AI looks
WAIT_S = 35.0  # longer than a red light


class Traffic:
    """What to do about the vehicle or person in front."""

    def __init__(self) -> None:
        self.own: Box | None = None
        self._own_t = float("-inf")
        self.reset()

    def reset(self) -> None:
        self.ahead: Ahead | None = None
        self._seen: deque[tuple[float, float]] = deque()  # (time, gap)
        self._waiting: float | None = None
        self._asked = False
        self._ignore_until = float("-inf")

    def see(self, boxes: list[Box], steer: float, now: float) -> None:
        own = own_vehicle(boxes, self.own if now - self._own_t < OWN_KEEP_S else None)
        if own is not None:
            if self.own is not None and _overlap(own, self.own) > 0.3 * _area(own):  # now and then the model sees only half of it, and the cab as another car
                boxes = [b for b in boxes if b != own and not _part_of(b, self.own)]
                own = Box(own.kind, own.score, *(0.95 * a + 0.05 * b for a, b in zip(self.own[2:], own[2:])))
            self.own, self._own_t = own, now
        elif now - self._own_t > OWN_KEEP_S:
            self.own = None
        ahead = in_the_way(boxes, self.own, steer)
        if ahead is None:
            if self._seen and now - self._seen[-1][0] > KEEP_S:
                self._seen.clear()
                self.ahead = None
            return
        if self._seen and abs(ahead.gap - self._seen[-1][1]) > 3.0 + 0.4 * self._seen[-1][1]:
            self._seen.clear()  # another one
        self._seen.append((now, ahead.gap))
        while now - self._seen[0][0] > 0.9:
            self._seen.popleft()
        self.ahead = ahead

    def closing(self) -> float:
        """Metres per second it comes nearer (below 0: it drives away)."""
        if len(self._seen) < 4 or self._seen[-1][0] - self._seen[0][0] < 0.35:
            return 0.0
        t, gap = np.array(self._seen).T
        return -float(np.polyfit(t - t[0], gap, 1)[0])

    def limit(self, throttle: float, brake: float, now: float) -> tuple[float, float]:
        """Gas and brake with regard to the traffic."""
        if self.ahead is None or now < self._ignore_until or len(self._seen) < 2 or now - self._seen[-1][0] > KEEP_S:
            self._waiting = None
            self._asked = False
            return throttle, brake
        gap, closing = float(np.median([g for _, g in list(self._seen)[-3:]])), self.closing()
        left = (gap - STOP_GAP / 2) / closing if closing > 0.5 else math.inf  # seconds
        if gap < STOP_GAP:
            self._waiting = self._waiting if self._waiting is not None else now
            # A brake that is held turns into reverse gear: press it only while it still comes nearer.
            return 0.0, max(brake, 0.8 if closing > 0.5 else 0.0)
        self._waiting = None
        self._asked = False
        if left < BRAKE_S:
            return 0.0, max(brake, min(1.0, 0.35 + 0.5 * (BRAKE_S - left)))
        if left < EASE_S:
            return 0.0, brake
        if gap < 2.5 * STOP_GAP and closing > -0.5:  # rolls slowly in a queue
            return min(throttle, 0.3), brake
        return throttle, brake

    @property
    def waiting(self) -> bool:
        return self._waiting is not None

    def event(self, now: float) -> str | None:
        """"ask" after standing for a while, "go" once when it has lasted too long."""
        if self._waiting is None:
            return None
        if now - self._waiting > WAIT_S:
            self._ignore_until = now + 10.0
            self._waiting = None
            self._asked = False
            return "go"
        if now - self._waiting > ASK_S and not self._asked:
            self._asked = True
            return "ask"
        return None
