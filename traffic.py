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
KINDS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 8: "boat"}  # COCO class -> name
RIDER = {"person", "bicycle", "motorcycle"}
# Real width and height in metres. A van is often called a truck, so that is not a lorry's size.
METRES = {"person": (0.6, 1.75), "bicycle": (0.6, 1.6), "motorcycle": (0.8, 1.6), "car": (1.9, 1.5),
          "bus": (2.5, 3.0), "truck": (2.2, 2.2), "boat": (2.2, 2.2)}  # a boat on its trailer beside the road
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
        # From memory: OpenCV cannot open a path with, say, Greek letters in it on Windows.
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), np.uint8))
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
            box = Box(KINDS[self._kinds[kind[i]]], float(best[i]), max(0.0, x / sw), max(0.0, y / sh),
                      min(1.0, (x + bw) / sw), min(1.0, (y + bh) / sh))
            if box.x0 < box.x1 and box.y0 < box.y1:  # else it lies wholly in the grey border
                result.append(box)
        return result


def own_vehicle(boxes: list[Box], last: Box | None = None) -> Box | None:
    """The player's vehicle: low in the middle, or where it was a moment ago."""
    if last is not None:
        same = [b for b in boxes if _overlap(b, last) > 0.5 * max(_area(b), _area(last))]
        if same:
            return max(same, key=lambda b: _overlap(b, last))
        boxes = [b for b in boxes if _overlap(b, last) > 0.4 * min(_area(b), _area(last))
                 and (b.kind in RIDER or last.kind not in RIDER) and (b.kind not in RIDER or last.kind in RIDER)]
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


def in_the_way(boxes: list[Box], own: Box | None, steer: float = 0.0, slow: bool = False) -> Ahead | None:
    """The nearest one the vehicle would run into; None as long as the own vehicle is not known, because then the
    big car in the middle is probably itself. ``steer``: -1 left .. 1 right, bends the way; ``slow``: so slow that the
    wheels alone decide how tight the turn gets."""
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
        common = min(b.x1, own.x1) - max(b.x0, own.x0)
        level = own.kind not in RIDER and b.y1 > own.y1 - 0.2 * (own.y1 - own.y0)  # its wheels are as near as the own ones
        if gap < 1.0 and (level or common < 0.3 * (own.x1 - own.x0)):
            continue  # it is in the next lane or parked beside the vehicle
        beside = (b.cx - 0.5) * far / FOCAL - left
        half = min(3.0, (b.x1 - b.x0) / 2 * far / FOCAL) + 0.9  # a car across the road is wider
        bend = steer * max(0.0, gap) ** 2 / 40.0  # the way the vehicle is about to take
        if slow and abs(steer) > TURN_STEER:
            bend = steer * (gap + 2.0) ** 2 / (2 * TURN_RADIUS_M)
        if abs(beside - bend) < half + 0.01 * max(0.0, gap):
            found.append(Ahead(b, max(0.0, gap)))
    return min(found, key=lambda a: a.gap, default=None)


WALK_S, WALK_LOOKS = 0.3, 5  # a person has to be followed for so long, and so often, before its way is known
WALK_KEEP_S = 0.9  # so far back its way is measured
WALKS = 0.5  # m/s towards the way of the vehicle; slower is standing
HALF_M = 1.3  # metres: half of the own vehicle and of a person, and a little
TURN_RADIUS_M = 8.0  # the tightest turn of a street corner
TURN_STEER = 0.3  # from here on the vehicle is taking a turn
STOP_MS2 = 5.0  # m/s2: in a turn with people near its way it is never faster than it can stop with this
SLOW = 4.0  # m/s
CLEAR_S = 0.3
CREEP = 2.5  # m/s; as slow as this it goes past somebody who only stands there
SPARE_S = 0.5  # seconds between the person and the vehicle at the same place; twice as much once it brakes


class Walker:
    """A person near the road, followed from look to look, to know whether its way crosses that of the vehicle."""

    def __init__(self) -> None:
        self.box: Box | None = None
        self.crosses = False
        # Time, metres to the right, ahead, heading (None: the camera turned too fast to measure it).
        self.seen: deque[tuple[float, float, float, float | None]] = deque()

    def add(self, box: Box, own: Box, heading: float | None, now: float) -> None:
        far = distance(box, own)
        self.box = box
        self.seen.append((now, ((box.cx - 0.5) * far - (own.cx - 0.5) * OWN_M) / FOCAL, far - OWN_M, heading))
        while now - self.seen[0][0] > WALK_KEEP_S:
            self.seen.popleft()

    def fits(self, box: Box, now: float) -> bool:
        dt, high = now - self.seen[-1][0], self.box.y1 - self.box.y0
        return (abs(box.cx - self.box.cx) < 0.03 + 0.4 * dt and abs(math.log(max(box.y1 - box.y0, 1e-3) / max(high, 1e-3))) < 0.25 + dt)

    def gaps(self) -> list[tuple[float, float]]:
        return [(t, max(0.0, ahead - (OWN_FRONT_M - OWN_M))) for t, _, ahead, _ in self.seen]

    def comes(self) -> float:
        """Metres per second the vehicle gets nearer to it, 0 when it has not been followed for long enough."""
        t, _, ahead, _ = zip(*self.seen)
        return -float(np.polyfit(np.array(t) - t[-1], ahead, 1)[0]) if len(t) >= WALK_LOOKS and t[-1] - t[0] > 0.25 else 0.0

    def look(self) -> bool:
        """Will it be in front of the vehicle when the vehicle gets there? Both are taken to go on as they do now."""
        known = []
        for s in reversed(self.seen):  # after a gap the heading counts from another direction
            if s[3] is None:
                break
            known.append(s)
        self.crosses = self.crosses and bool(known)
        if not known:
            return False
        t, side, ahead, heading = np.array(known[::-1]).T
        t, turn = t - t[-1], heading - heading[-1]
        if len(t) < WALK_LOOKS or -t[0] < WALK_S:
            return False
        # As if the camera had looked the same way all the time: a turn of 1 degree moves somebody 30 m away by 0.5 m.
        side, ahead = side * np.cos(turn) + ahead * np.sin(turn), ahead * np.cos(turn) - side * np.sin(turn)
        nearer, far = np.polyfit(t, ahead, 1)
        # In a bend the vehicle itself moves sideways, and people on the pavement would seem to walk towards it.
        # Whether the vehicle turned or only the camera is not known, so they have to cross either way.
        own = max(0.0, -nearer) * np.sin(turn)
        way = np.diff(t) * (own[1:] + own[:-1]) / 2
        bend = np.append(np.cumsum(way[::-1])[::-1], 0.0)
        gap, comes = far - (OWN_FRONT_M - OWN_M), max(3.0, -nearer)
        self.crosses = all([self._walks_in(t, side, gap, comes), self._walks_in(t, side - bend, gap, comes)])
        return self.crosses

    def in_turn(self, steer: float, speed: float) -> bool:
        """Is it near the way of a vehicle that is taking a turn? Between straight on and the tightest turn at this speed,
        and as far beside it as somebody walks until the vehicle is there."""
        _, side, ahead, _ = self.seen[-1]
        gap = max(0.0, ahead - (OWN_FRONT_M - OWN_M))
        radius = max(TURN_RADIUS_M, speed ** 2 / 7.0)  # 7 m/s2: more grip no car has
        bend = 0.0 if abs(steer) <= TURN_STEER else math.copysign(radius - math.sqrt(max(0.0, radius ** 2 - min(ahead, radius) ** 2)), steer)
        room = HALF_M + 1.4 * min(2.0, gap / max(3.0, speed))
        return gap < 25.0 and min(0.0, bend) - room < side < max(0.0, bend) + room

    def _walks_in(self, t: np.ndarray, side: np.ndarray, gap: float, comes: float) -> bool:
        speed, at = np.polyfit(t, side, 1)
        unsure = math.sqrt(np.sum((side - at - speed * t) ** 2) / (len(t) - 2) / np.sum((t - t.mean()) ** 2))
        towards = -math.copysign(speed, at * speed) if at * speed > 0 else abs(speed)
        return self._crosses(abs(at), towards, unsure, gap, comes)

    def _crosses(self, side: float, towards: float, unsure: float, gap: float, speed: float) -> bool:
        if towards < max(WALKS, 2.5 * unsure) or not 0.0 < gap < 45.0:
            return False
        spare = 2 * SPARE_S if self.crosses else SPARE_S
        return ((side - HALF_M) / towards < (gap + 2 * (OWN_FRONT_M - OWN_M)) / speed + spare  # there before it has passed
                and (side + HALF_M) / towards > gap / speed - spare)  # and not gone yet


GLIMPSE_S = 1.2  # so long something counts that was seen only now and then
PER_GAS = 24.0  # m/s with full gas, guessed
WALKS_ON = 1.5  # m/s that somebody may walk towards the vehicle
POOR, SLOWER = 0.3, 0.45  # from here on it sees badly; so much less gas when it sees very badly
MISS_NEW, HOLE_S = 0.02, 0.2  # so much counts one look; no new picture for so long is a hole
LOOK_S = 0.045  # looks at the road are at least this far apart: about 20 a second ...
LOOK_STANDING_S = 0.12  # ... and 8 while the vehicle stands
ENOUGH = 11  # so many looks tell the closing speed as well as 0.9 s of fewer looks, and sooner:
SPEED_S = 0.75  # with 0.55 it braked for the noise when it followed a car closely
GAP_S = 0.15  # the distance is the middle one of so many seconds
SURE_S = 0.08  # something has to be seen for so long, and at least twice, before it counts
STOP_GAP = 4.0  # metres: stand still behind it
NEW_M = 15.0  # metres: something this near that has only just appeared is taken for standing, until it is measured
EASE_S, BRAKE_S = 5.0, 3.0  # seconds until they would touch: gas off, brake
OWN_KEEP_S = 8.0  # its own place in the picture hardly changes
KEEP_S = 0.7  # the model misses a car now and then
GROW_EASE_S, GROW_BRAKE_S = 2.4, 1.6  # the same for something the model does not know
DODGE_S = 1.5  # standing behind something that leaves room on one side
KEEP_NEAR_S = 2.0
ROCK_S = 2.5
ASK_S = 12.0  # standing behind the same thing: the AI looks
WAIT_S = 35.0  # longer than a red light


class Sight:
    """How badly Leonida sees at the moment, from 0 (well) to 1: from the pictures alone, as nobody tells it about rain, night or
    a bad connection. ``Traffic`` then drives more slowly, brakes earlier and passes people at a crawl; it never does more than usual."""

    def __init__(self) -> None:
        self._missed = 0.1  # how often something that is certainly there was not recognised
        self._light = 200.0
        self._holes: deque[tuple[float, float]] = deque(maxlen=40)  # when, how long no new picture had come
        self._last: float | None = None

    def looked(self, there: int, seen: int) -> None:
        for i in range(there):
            self._missed += MISS_NEW * ((i >= seen) - self._missed)

    def light(self, grey: float) -> None:
        """How bright the road is, 0-255."""
        self._light += 0.2 * (grey - self._light)

    def picture(self, now: float) -> None:
        """A new picture has come."""
        if self._last is not None and HOLE_S < now - self._last < 5.0:
            self._holes.append((now, now - self._last))
        self._last = now

    def poor(self, now: float) -> float:
        holes = sum(length for t, length in self._holes if now - t < 30.0)
        parts = ((self._missed - 0.2) / 0.2, (55.0 - self._light) / 25.0, holes / 0.8)
        return min(1.0, sum(max(0.0, min(1.0, p)) for p in parts))


class Traffic:
    """What to do about the vehicle or person in front."""

    def __init__(self) -> None:
        self.delay = 0.0  # seconds from the game to the brake: so much nearer is the car in front by then
        self.own: Box | None = None
        self._own_t = float("-inf")
        self._speed = 0.0  # its own, m/s, guessed from the gas
        self._limit_t: float | None = None
        self.sight, self.poor = Sight(), 0.0  # how badly it sees, 0-1
        self._steer = 0.0
        self._fast = 0.0  # its own speed at the most: the car may be quick, and a wet road brakes badly
        self.reset()

    def reset(self) -> None:
        self.ahead: Ahead | None = None
        self._seen: deque[tuple[float, float]] = deque()  # (time, gap)
        self._growth = (float("-inf"), 0.0)  # when, how fast something in front grows (looming.py)
        self._boxes: list[Box] = []
        self._walkers: list[Walker] = []
        self._person: Walker | None = None  # who is or walks in the way ...
        self._person_t = float("-inf")  # ... and when that was last so
        self._turn_gap: tuple[float, float, float] | None = None  # in a turn: when, metres to somebody near the way, m/s
        self._glimpses: deque[tuple[float, float]] = deque(maxlen=8)  # when something was in the way, and how far off
        self._still_t: float | None = None  # since when it should be standing
        self._twice = False
        self._waiting: float | None = None
        self._asked = False
        self._waited = (float("-inf"), float("-inf"), False)  # the last wait: since when, until when, was the AI asked
        self._ignore_until = float("-inf")

    def _crossing(self, boxes: list[Box], steer: float, heading: float | None, now: float) -> Walker | None:
        """The nearest person who is walking into the way of the vehicle."""
        own = self.own
        if own is None:
            self._walkers = []
            return None
        # Nearer than the bumper it may be the own driver, unless it is the person who was in the way just now.
        last = self._person if now - self._person_t < KEEP_S else None
        people = [b for b in boxes if b.kind == "person" and (distance(b, own) > OWN_FRONT_M or last is not None and last.fits(b, now))
                  and not (own.kind in RIDER and _overlap(b, own) > 0)]
        self._walkers = [w for w in self._walkers if now - w.seen[-1][0] < 0.35 + 0.4 * self.poor]
        sure = [w for w in self._walkers if len(w.seen) > 3 and 5.0 < w.gaps()[-1][1] < 40.0 and abs(w.box.cx - 0.5) < 0.35]
        free = list(self._walkers)
        for b in people:
            same = min((w for w in free if w.fits(b, now)), key=lambda w: abs(w.box.cx - b.cx), default=None)
            if same is None:
                self._walkers.append(same := Walker())
            else:
                free.remove(same)
            same.add(b, own, heading, now)
        here = [w for w in self._walkers if w.seen[-1][0] == now]
        self.sight.looked(len(sure), sum(w in here for w in sure))
        # Who sees badly cannot measure whether somebody walks: then people near a straight way count as well.
        near = [w for w in here if len(w.seen) > 1 and w.in_turn(steer, self._speed)] if abs(steer) > TURN_STEER or self.poor > POOR else []
        if near:  # the own speed is only guessed from the gas; how fast somebody comes nearer is measured
            self._turn_gap = now, min(w.gaps()[-1][1] for w in near), max(self._speed, *(w.comes() for w in near))
        found = [w for w in here if w.look()]
        first = min(found, key=lambda w: w.seen[-1][2], default=None)
        # Followed apart from the cars: a car between them must not make it forget the person.
        stands = [w for w in here if w not in found and len(w.seen) > 3 and (
            in_the_way([w.box], own, steer, self._speed < SLOW) is not None
            or w is last and w.gaps()[-1][1] < 1.0 and abs(w.seen[-1][1]) < HALF_M)]
        if found or stands:
            self._person, self._person_t = min(found + stands, key=lambda w: w.seen[-1][2]), now
        return first

    def see(self, boxes: list[Box], steer: float, now: float, heading: float | None = None) -> None:
        """``heading``: where the camera looked, in radians to the right of any fixed direction; None = not known."""
        self._boxes = boxes
        if self.own is not None and self.ahead is not None and self.ahead.gap < STOP_GAP + 1.0:
            o = self.own  # right behind a car the model often takes both for one: it is still there
            both = [b for b in boxes if b.kind not in RIDER and _overlap(b, o) > 0.8 * _area(o)
                    and b.y0 < o.y0 - 0.12 * (o.y1 - o.y0) and b.y1 > o.y1 - 0.2 * (o.y1 - o.y0)]
            if both and o.kind not in RIDER:
                self._own_t = now
                self._remember(now, self.ahead.gap)
                return
        own = own_vehicle(boxes, self.own if now - self._own_t < OWN_KEEP_S else None)
        if own is not None:
            if self.own is not None and _overlap(own, self.own) > 0.3 * _area(own):  # now and then the model sees only half of it, and the cab as another car
                boxes = [b for b in boxes if b != own and not _part_of(b, self.own)]
                new = 0.12 if _area(own) > 0.8 * _area(self.own) else 0.05  # slower while half of it is missing
                new = 1 - (1 - new) ** min(1.0, (now - self._own_t) / 0.12)  # so much in 0.12 s
                own = Box(own.kind, own.score, *((1 - new) * a + new * b for a, b in zip(self.own[2:], own[2:])))
            self.own, self._own_t = own, now
        elif now - self._own_t > OWN_KEEP_S:
            self.own = None
        ahead = in_the_way(boxes, self.own, steer, self._speed < SLOW)
        self.poor, self._steer = self.sight.poor(now), steer
        if ahead is not None:
            self._glimpses.append((now, ahead.gap))
        if self.ahead is not None and len(self._seen) > 3 and now - self._seen[-1][0] < 0.35 and 5.0 < self.ahead.gap < 40.0:
            self.sight.looked(1, int(ahead is not None))
        walker = self._crossing(boxes, steer, heading, now)
        if walker is not None and (ahead is None or walker.gaps()[-1][1] < ahead.gap):
            self._seen = deque(walker.gaps())  # it has been followed for a while: how fast it comes nearer is known
            self.ahead = Ahead(walker.box, self._seen[-1][1])
            return
        if ahead is None:
            # What was there for a moment and is gone at the next look was a mistake of the model.
            if self._seen and (now - self._seen[-1][0] > self._keep() or (self._new() and self._waiting is None)):
                self._seen.clear()
                self.ahead = None
            return
        if self._seen and self.ahead is not None:
            dt = max(0.1, now - self._seen[-1][0])
            if (abs(ahead.gap - self._seen[-1][1]) > 2.0 + 35.0 * dt * 0.5 + 0.15 * self._seen[-1][1]
                    or abs(ahead.box.cx - self.ahead.box.cx) > 0.05 + 0.5 * dt):
                self._seen.clear()  # another one
        self._remember(now, ahead.gap)
        self.ahead = ahead

    def _remember(self, now: float, gap: float) -> None:
        self._seen.append((now, gap))
        while now - self._seen[0][0] > 0.9 or (len(self._seen) > ENOUGH and now - self._seen[1][0] > SPEED_S):
            self._seen.popleft()

    def _keep(self) -> float:
        """How long something counts that is no longer seen: longer while standing right behind it."""
        return KEEP_NEAR_S if self._waiting is not None else KEEP_S

    def _new(self) -> bool:
        """Has it only just come into view? The model is wrong now and then, but hardly for so long."""
        return len(self._seen) < 2 or self._seen[-1][0] - self._seen[0][0] < SURE_S

    @property
    def standing(self) -> bool:
        return self.waiting or self._speed < 0.5

    def grows(self, rate: float, now: float) -> None:
        """What looming.py measured: 1 / rate is the time until the camera reaches the thing in front."""
        before = self.touch_in(now)
        self._growth = (now, rate)
        self._twice = before < GROW_BRAKE_S and self.touch_in(now) < GROW_BRAKE_S

    def touch_in(self, now: float) -> float:
        """Seconds until the vehicle runs into whatever grows in front of it; infinite if nothing does."""
        t, rate = self._growth
        if now - t > KEEP_S or rate <= 0.0:
            return math.inf
        return max(0.0, 1.0 / rate - OWN_FRONT_M / max(self._speed, 8.0))

    def closing(self) -> float:
        """Metres per second it comes nearer (below 0: it drives away)."""
        if len(self._seen) < 4 or self._seen[-1][0] - self._seen[0][0] < 0.35:  # it has only just appeared
            return 0.6 * self._speed if self._seen and self._seen[-1][1] < NEW_M else 0.0
        t, gap = np.array(self._seen).T
        return -float(np.polyfit(t - t[0], gap, 1)[0])

    def limit(self, throttle: float, brake: float, now: float) -> tuple[float, float]:
        """Gas and brake with regard to the traffic."""
        gas, stop = self._limit(throttle, brake, now)
        if self.poor > POOR:
            gas, stop = self._by_sight(gas, stop, now)
        for more in (self._for_person(now), self._for_turn(now)):
            if more is not None:  # also after waiting for long: a person is never pushed aside
                gas, stop = 0.0, max(stop, more)
        if self._person is not None and self._waiting is None and self._person.gaps()[-1][1] < STOP_GAP and self._speed < 0.5:
            self._wait_on(now)
        soon = self.touch_in(now)
        if now >= self._ignore_until and soon < GROW_EASE_S:
            gas = 0.0
            if soon < GROW_BRAKE_S and self._twice:  # one look alone can be a tree that swings past in a turn
                stop = 1.0
        if self._stands(now):
            stop = brake
        if self._limit_t is not None:
            dt = min(0.3, max(0.0, now - self._limit_t))
            # Guessed high: it speeds up well, rolls on for long, and a wet road brakes badly.
            self._fast = max(0.0, self._fast + dt * (-5.0 * stop if stop > 0.05 else min(5.0, max(-1.5, (PER_GAS * gas - self._fast) / 0.3))))
            self._speed = max(0.0, self._speed + dt * (5.0 * gas - 8.0 * (1 - 0.4 * self.poor) * stop - 0.2 * self._speed))
            if self.poor > POOR:  # a wet road brakes badly: whoever still comes nearer shows that it has not stopped yet
                came = [w.comes() - WALKS_ON for w in self._walkers if now - w.seen[-1][0] < 0.3]
                self._speed = max(self._speed, min(15.0, max(came, default=0.0)))
                self._fast = max(self._fast, self._speed)
        self._limit_t = now
        return gas, stop

    @property
    def _late(self) -> float:
        """The delay to plan with: a bad connection adds to it."""
        return self.delay + 0.15 * self.poor

    def _by_sight(self, gas: float, stop: float, now: float) -> tuple[float, float]:
        """Who sees badly drives slowly: never faster than it can stop before the place where something was last seen,
        even when it was seen only now and then."""
        gas = min(gas, 1.0 - SLOWER * self.poor)
        most = 15.0 - 5.0 * self.poor
        if abs(self._steer) > 0.45:  # round the corner somebody may stand whom it sees late
            most = 6.0
        lately = [(t, gap) for t, gap in self._glimpses if now - t < GLIMPSE_S]
        if lately and now >= self._ignore_until:
            t, gap = lately[-1]
            if len(lately) > 2 and self._speed < 0.6 and self.ahead is not None and np.median([g for _, g in lately]) < 2 * STOP_GAP:
                self._wait_on(now)  # it stands behind something, further off than usual: then it may steer round it or ask
            gap -= 0.5 * self._fast * (now - t + self._late)  # it may drive away as well
            most = min(most, max(CREEP, math.sqrt(2 * 0.6 * STOP_MS2 * max(0.0, gap - STOP_GAP / 2))))
        gas = min(gas, max(0.26, most / PER_GAS))  # a steady little gas holds that speed; to and fro would lose it
        if self._fast > 1.15 * most:
            gas = 0.0
            if self._fast > 1.3 * most and self._speed > 0.3 and (len(lately) > 1 or abs(self._steer) > 0.45):  # one look alone can be wrong
                stop = max(stop, min(1.0, 0.25 * (self._fast - most)))
        return gas, stop

    def _for_person(self, now: float) -> float | None:
        """How hard to brake for the person in the way; None = nobody there."""
        if self._person is None:
            return None
        seen = self._person.gaps()
        # Not seen for a moment, it still counts; seen beside the way, it does not.
        longer = 1.0 + 1.5 * self.poor
        if now - self._person_t > KEEP_S * longer or seen[-1][0] - self._person_t > CLEAR_S * longer or len(seen) < 2:
            self._person = None
            return None
        t, gap = np.array(seen).T
        closing = -float(np.polyfit(t - t[-1], gap, 1)[0]) if t[-1] - t[0] > 0.2 else self._speed
        left = float(np.median(gap[-3:])) - max(0.0, closing) * (now - t[-1] + self._late)
        if closing < 0.5:
            return 0.0 if left < STOP_GAP else None
        if left < STOP_GAP:
            return 1.0
        soon = (left - STOP_GAP / 2) / closing
        brake_s = BRAKE_S + self.poor
        return min(1.0, 0.35 + 0.5 * (brake_s - soon)) if soon < brake_s else 0.0 if soon < EASE_S + self.poor else None

    def _for_turn(self, now: float) -> float | None:
        """The same for somebody near the way in a turn: slow enough to stop, but it goes on past."""
        if self._turn_gap is None or now - self._turn_gap[0] > 0.3 + 0.4 * self.poor:
            return None
        _, gap, speed = self._turn_gap
        gap -= speed * (now - self._turn_gap[0] + self._late)
        most = max(CREEP, math.sqrt(2 * STOP_MS2 * (1 - 0.35 * self.poor) * max(0.0, gap - STOP_GAP / 2)))
        return None if speed < 0.85 * most else 0.0 if speed < most else min(1.0, 0.4 + 0.3 * (speed - most))

    def _stands(self, now: float) -> bool:
        """Has the brake done its work? One that is held on turns into reverse gear."""
        if self._speed > 0.1:
            self._still_t = None
            return False
        self._still_t = now if self._still_t is None else self._still_t
        if now - self._still_t < 0.4:  # the speed is only guessed
            return False
        # Standing for a while: only the noise of the measurement is left, and every touch of the brake would push it back.
        known, least = False, 1.0 if now - self._still_t > 1.5 else 0.3
        for seen in (self._seen, self._person.gaps() if self._person is not None else ()):
            # The own speed is only guessed, and far too low when the player or the game drove before. While it stands,
            # the looks are further apart, so these reach further back.
            far = np.array([v for v in seen if now - v[0] < 0.9])
            if len(far) >= 3 and far[-1][0] - far[0][0] > 0.2 and -np.polyfit(far[:, 0] - now, far[:, 1], 1)[0] > 1.0:
                return False
            last = [g for t, g in seen if now - t < 0.5]
            if len(last) >= 5:
                known = True
                if np.median(last[:3]) - np.median(last[-3:]) > least:
                    return False  # it still comes nearer
        return known or now - self._still_t > 1.0  # not seen just now: it does not brake for longer than any stop takes

    def _limit(self, throttle: float, brake: float, now: float) -> tuple[float, float]:
        if self.ahead is None or now < self._ignore_until and self.ahead.box.kind != "person" or (self._new() and self._waiting is None) or now - self._seen[-1][0] > self._keep():
            self._waiting = None
            self._asked = False
            return throttle, brake
        last = [g for t, g in self._seen if self._seen[-1][0] - t < GAP_S]
        last = last if len(last) > 2 else [g for _, g in list(self._seen)[-3:]]
        closing = self.closing()
        gap = max(0.0, float(np.median(last)) - max(0.0, closing) * self._late)
        left = (gap - STOP_GAP / 2) / closing if closing > 0.5 else math.inf  # seconds
        if gap < STOP_GAP:
            self._wait_on(now)
            # A brake that is held turns into reverse gear: press it only while it still comes nearer.
            return 0.0, max(brake, 0.8 if closing > 0.5 else 0.0)
        self._waiting = None
        self._asked = False
        brake_s = BRAKE_S + self.poor
        if left < brake_s:
            stop = 0.35 + 0.5 * (brake_s - left)
            if closing < SLOW:  # only as hard as it takes, or it stops too early, and the held brake pushes it back
                stop = min(stop, 0.15 + closing ** 2 / (2 * max(0.5, gap - STOP_GAP / 2)) / (STOP_MS2 * (1 - 0.35 * self.poor)))
            return 0.0, max(brake, min(1.0, stop))
        if left < EASE_S + self.poor:
            return 0.0, brake
        if gap < 2.5 * STOP_GAP and closing > -0.5:  # rolls slowly in a queue
            return min(throttle, 0.3), brake
        return throttle, brake

    def _wait_on(self, now: float) -> None:
        if self._waiting is None:  # rocking to and fro behind the same thing is one long wait
            since, last, asked = self._waited
            self._waiting, self._asked = (since, asked) if now - last < ROCK_S else (now, False)
        self._waited = self._waiting, now, self._asked

    @property
    def blocker(self) -> str:
        """What it waits for."""
        return self.ahead.box.kind if self.ahead is not None else "person" if self._person is not None else "vehicle"

    def dodge(self, now: float) -> float:
        """Which way to steer round something that only reaches into the way from one side, such as a motorhome
        parked at the kerb: -1 left, 1 right, 0 = stay behind it."""
        own, ahead = self.own, self.ahead
        if (self._waiting is None or now - self._waiting < DODGE_S or own is None or ahead is None
                or ahead.box.kind in RIDER or now < self._ignore_until):
            return 0.0
        b, wide = ahead.box, own.x1 - own.x0
        if b.x0 > own.cx + 0.05 * wide:
            side = -1.0
        elif b.x1 < own.cx - 0.05 * wide:
            side = 1.0
        else:
            return 0.0
        edge = own.x0 if side < 0 else own.x1
        for o in self._boxes:  # somebody is driving past there
            near = o.x1 if side < 0 else o.x0
            if (o.cx - own.cx) * side > 0.3 * wide and o.y1 > own.y0 + 0.02 and (near - edge) * side < 0.6 * wide:
                return 0.0
        return side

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
            self._waited = (float("-inf"), float("-inf"), False)
            return "go"
        if now - self._waiting > ASK_S and not self._asked:
            self._asked = True
            return "ask"
        return None
