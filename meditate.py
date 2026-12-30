"""Meditating in GTA VI: breathe with the triggers, hold the two dots with the sticks, stop when it is over.

Four whole meditations were done on a PS5 with a helper script (December 2026); the steps, places and times here come
from it. The prompt says MEDITATE with Triangle, and a short tap is often ignored. Breathing: L2 and R2 stand side by
side, each with a ring. Both are pulled gently until the rings are full and let go; when the rings turn dark pink they
are pulled again until the rings are empty. In between two dots, L and R, drift away from the same two places, and
each stick pushes its own one back. After about 3.5 minutes neither comes back: it is over.

What is not recognised is not pressed. How the rings and the dots look in the picture is assumed, see below.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

import menutext
import signs
from capture import middle_16_9
from couple import _line as words_beside
from signs import Pads, U

SIZE = (1024, 576)
HOME = ((389, 290), (640, 290))  # left and right, measured on the PS5
RADIUS = 20  # of the rings, measured
WORD = "MEDITATE"

# ---- ASSUMPTIONS: not measured in the game ----
LIGHT = 150  # every colour of the filled part of a ring is brighter than this
PINK = 60  # in the dark pink part red is so much stronger than green
RIM = 22  # the filled part is so much brighter than what is just outside it
DOT_W, DOT_H = (9, 34), (9, 34)  # a bright, round spot, perhaps with a dark letter in it
DOT_WHITE = 185
REACH = 105  # pixels a dot can be away from its place
# ---- how sure ----
LIKE = 0.8  # of the word beside Triangle
FULL, EMPTY = 0.92, 0.08  # share of a ring
SEEN, SEEN_S = 3, 0.25  # so many pictures over so long show the prompt
# ---- times, in seconds ----
FIND_S = 3.0
HOLD_S, SETTLE_S = 0.4, 6.0  # hold Triangle, then the character sits down
PRESSES = 3
RAMP_S, PULL_FROM = 0.6, 0.3  # pull gently: from 30 % to all the way
ON_S = 0.3  # so long it still pulls when the ring looks full or empty: the last bit cannot be seen
PULL_MOST_S = 8.0  # then let go in any case
LOOK_S = (0.12, 0.25)  # read the signs so often, while they are away and while they are there; the rings and dots always
TURN_S = 4.0  # after letting go the rings turn pink
REST_S = 1.2
OVER_S = 7.0  # neither rings nor dots for so long
LEAST_S = 60.0  # a shorter one was broken off
MAX_S = 6 * 60.0
STALE_S = 0.4  # without a new picture nothing stays pulled
# ---- the sticks ----
PUSH = 1 / 95  # of the stick, for every pixel the dot is away
LEARN = 1 / 130  # ... and so much more in every second it stays away: finds the push that holds it against the drift
MOST = 0.9
KEEP_S = 0.5  # a dot that is not seen: hold what has been found for so long


def shrink(frame: np.ndarray) -> np.ndarray:
    frame = middle_16_9(frame)
    return frame if (frame.shape[1], frame.shape[0]) == SIZE else cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ the picture
def prompt(f: np.ndarray) -> bool:
    """MEDITATE beside a Triangle sign, in a picture that ``signs.fit`` has made."""
    for name, x, y, _ in signs.look(f).buttons():
        if name == "Y" and any(menutext.fits(text, WORD) >= LIKE and len(menutext.plain(text)) >= len(WORD) - 1
                               for side in ("left", "right") for text, _ in words_beside(f, x, y, side)):
            return True
    return False


def triggers(f: np.ndarray) -> bool:
    """Are L2 and R2 at their two places? ``f``: made by ``shrink``."""
    for (x, y), name in zip(HOME, ("LT", "RT")):  # only these two spots are enlarged, which saves most of the time
        spot = cv2.resize(f[y - 24:y + 24, x - 26:x + 26], (round(52 * U), round(48 * U)), interpolation=cv2.INTER_LINEAR)
        at = signs.look(spot, (0.0, 0.0, spot.shape[1] / signs.SIZE[0], spot.shape[0] / signs.SIZE[1])).at.get(name)
        if at is None or math.hypot(at[0] / U - 26, at[1] / U - 24) > 9:
            return False
    return True


_ANGLES = np.linspace(0, 2 * math.pi, 48, endpoint=False)


def _circle(f: np.ndarray, at: tuple[int, int], radii) -> np.ndarray:
    """Colours on circles round ``at``: radius, angle, colour."""
    r = np.asarray(radii, float)[:, None]
    x, y = np.rint(at[0] + r * np.sin(_ANGLES)).astype(int), np.rint(at[1] - r * np.cos(_ANGLES)).astype(int)
    return f[y, x].astype(np.int16)


def ring(f: np.ndarray, at: tuple[int, int]) -> tuple[float, float]:
    """How much of the ring round a trigger's sign is light, and how much dark pink. ``f``: made by ``shrink``."""
    on = _circle(f, at, range(RADIUS - 3, RADIUS + 4))
    off = _circle(f, at, (RADIUS + 9, RADIUS + 11)).min(2).max(0)
    light = on.min(2).max(0)
    pink = np.sort(on[..., 2] - on[..., 1], 0)[-2]  # two of the seven, not one noisy pixel
    behind = (_circle(f, at, (RADIUS + 9, RADIUS + 11))[..., 2] - _circle(f, at, (RADIUS + 9, RADIUS + 11))[..., 1]).max(0)
    is_pink = (pink > PINK) & (pink > behind + RIM)
    return float(np.mean((light > LIGHT) & (light > off + RIM) & ~is_pink)), float(np.mean(is_pink))


def dot(f: np.ndarray, side: int, near: tuple[float, float] | None) -> tuple[float, float] | None:
    """The middle of the bright dot that belongs to this side. ``near``: where it was a moment ago."""
    hx, hy = HOME[side]
    x0, x1 = max(hx - REACH, 0 if side == 0 else (HOME[0][0] + HOME[1][0]) // 2), min(hx + REACH, SIZE[0] if side else (HOME[0][0] + HOME[1][0]) // 2)
    y0, y1 = hy - REACH, hy + REACH
    white = (f[y0:y1, x0:x1].min(2) >= DOT_WHITE).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # a letter cuts it
    _, _, stats, mids = cv2.connectedComponentsWithStats(white, connectivity=4)
    found = []
    for (_, _, w, h, area), (mx, my) in zip(stats[1:].tolist(), mids[1:].tolist()):
        if DOT_W[0] <= w <= DOT_W[1] and DOT_H[0] <= h <= DOT_H[1] and 0.75 < w / h < 1.34 and 0.62 < area / (w * h) < 0.9:
            found.append((x0 + mx, y0 + my))
    if near is None:
        # Which of several spots it is, is not clear at first; it starts at its place.
        return found[0] if len(found) == 1 else next((p for p in found if math.dist(p, (hx, hy)) < 25), None)
    best = min(found, key=lambda p: math.dist(p, near), default=None)
    return best if best is not None and math.dist(best, near) < 40 else None


# ------------------------------------------------------------------ the sticks
class Hold:
    """Keeps one dot at its place: a push for how far it is away, and a slowly learned one against the drift."""

    def __init__(self, side: int) -> None:
        self.side = side
        self.reset()

    def reset(self) -> None:
        self.at: tuple[float, float] | None = None
        self.t = float("-inf")
        self.first_t: float | None = None
        self.learned = np.zeros(2)
        self.push = np.zeros(2)

    def update(self, at: tuple[float, float] | None, now: float) -> tuple[float, float]:
        """The stick, x to the right and y up."""
        if at is None:
            if now - self.t > KEEP_S:
                self.reset()
            else:
                self.push = self.learned
            return self._stick()
        away = np.subtract(HOME[self.side], at)
        if self.first_t is None:
            self.first_t = now
        elif now > self.t:
            step = min(0.1, now - self.t)
            if np.abs(self.learned + PUSH * away).max() < 1.2:  # not while the stick is at its end
                self.learned = np.clip(self.learned + LEARN * away * step, -MOST, MOST)
        self.at, self.t = at, now
        self.push = np.clip(self.learned + PUSH * away, -1.0, 1.0)
        return self._stick()

    def _stick(self) -> tuple[float, float]:
        return float(self.push[0]), float(-self.push[1])


# ------------------------------------------------------------------ the whole of it
class Meditate:
    """Call ``update`` with every picture; ``done`` tells when it is over, ``ok`` whether it was a whole one, ``why`` what
    happened."""

    name = "Meditate"

    def __init__(self, now: float) -> None:
        self.done = self.ok = False
        self.why = ""
        self.log: list[str] = []
        self.breaths = 0
        self.numbers: dict[str, float] = {}  # for the report
        self._step = self._find
        self._t = self._new_t = now
        self._times: list[float] = []  # when the prompt was seen
        self._look_t = float("-inf")
        self._presses = 0
        self._began: float | None = None
        self._seen_t = now  # rings or dots
        self._pull: float | None = None  # since when the triggers are pulled
        self._phase, self._phase_t = "in", float("-inf")
        self._agree: float | None = None  # since when every picture says that the ring is full, pink or empty
        self._on = ON_S
        self._both, self._both_t = False, float("-inf")  # L2 and R2 are there, looked at then
        self._sure = 0  # so many pictures in a row show both triggers, or both dots
        self._hold = Hold(0), Hold(1)
        self._out = Pads()

    def update(self, frame: np.ndarray, now: float, fresh: bool = True) -> Pads:
        """``fresh``: this picture has not been here before."""
        if self.done:
            return Pads()
        if self._began is not None and now - self._began > MAX_S:
            return self._end(False, f"it was not over after {MAX_S / 60:.0f} minutes")
        if not fresh:
            if now - self._new_t > STALE_S:
                self._let_go()
                return Pads()
            if self._pull is not None:
                self._out = self._triggers(now)
            return Pads(lt=self._out.lt, rt=self._out.rt, lx=self._out.lx, ly=self._out.ly, rx=self._out.rx, ry=self._out.ry)
        self._new_t = now
        self._out = self._step(frame, now)
        return self._out

    def _end(self, ok: bool, why: str) -> Pads:
        self.done, self.ok, self.why = True, ok, why
        self.numbers["breaths"] = self.breaths
        self._let_go()
        return Pads()

    def _let_go(self) -> None:
        self._pull, self._out = None, Pads()
        for h in self._hold:
            h.reset()

    # -- before it begins
    def _find(self, frame: np.ndarray, now: float) -> Pads:
        if triggers(shrink(frame)):  # it has begun already, for example before a pause
            self._sure += 1
            if self._sure >= 2:
                return self._start(now)
            return Pads()
        self._sure = 0
        if self._times and now - self._look_t < 0.1:  # the whole picture takes longer
            return Pads()
        self._look_t = now
        self._times = [t for t in self._times if now - t < 1.0] + ([now] if prompt(signs.fit(frame)) else [])
        if len(self._times) >= SEEN and self._times[-1] == now and now - self._times[0] >= SEEN_S:
            if self._presses >= PRESSES:
                return self._end(False, f"the prompt is still there after {PRESSES} presses")
            self._presses += 1
            self._times.clear()
            self._step, self._t = self._settle, now
            self.log.append("Meditate: holding Triangle." if self._presses == 1 else "Meditate: the prompt is still there - once more.")
            return Pads(press="Y", hold=HOLD_S)
        if now - self._t > FIND_S:
            return self._end(False, "the prompt MEDITATE with Triangle was not recognised, so nothing was pressed" if not self._presses else
                             "it did not begin after Triangle was pressed")
        return Pads()

    def _settle(self, frame: np.ndarray, now: float) -> Pads:
        """The character sits down. Rings or dots end the wait, and so does the prompt when it is still there."""
        if now - self._t < 1.5:
            return Pads()
        f = shrink(frame)
        self._sure = self._sure + 1 if triggers(f) else 0
        if self._sure >= 2 or now - self._t > SETTLE_S and self._dots(f, now) is not None:
            return self._start(now)
        if now - self._t > SETTLE_S and prompt(signs.fit(frame)):
            self._step, self._t = self._find, now
        elif now - self._t > SETTLE_S + OVER_S:
            return self._end(False, "it did not begin after Triangle was pressed")
        return Pads()

    def _start(self, now: float) -> Pads:
        self.log.append("Meditate: it has begun.")
        self._began = self._seen_t = now
        self._let_go()
        self._sure = 0
        self._phase, self._phase_t = "in", float("-inf")
        self._step = self._sit
        return Pads()

    # -- while it goes on
    def _sit(self, frame: np.ndarray, now: float) -> Pads:
        f = shrink(frame)
        if now - self._both_t >= LOOK_S[self._both]:
            self._both, self._both_t = triggers(f), now
        if self._both:
            self._seen_t = now
            for h in self._hold:
                h.reset()
            return self._breathe(f, now)
        if self._pull is not None and now - self._seen_t < 0.3:  # one bad picture
            return self._triggers(now)
        if self._pull is not None:
            self._phase, self._phase_t = "in", now
        self._pull = None
        sticks = self._dots(f, now)
        if sticks is not None:
            self._seen_t = now
            (lx, ly), (rx, ry) = sticks
            return Pads(lx=lx, ly=ly, rx=rx, ry=ry)
        if now - self._seen_t > OVER_S:
            took = self._seen_t - self._began
            return self._end(took >= LEAST_S, f"it was over after {took:.0f} s and {self.breaths} breaths"
                             + ("" if took >= LEAST_S else ", which is too short for a whole one"))
        return Pads()

    def _dots(self, f: np.ndarray, now: float):
        """What the sticks do about the dots; None: there are none. One alone can be anything bright, so at first
        both have to be there."""
        at = [dot(f, i, self._hold[i].at) for i in (0, 1)]
        if any(h.first_t is None for h in self._hold) and None in at:
            for h in self._hold:
                if h.first_t is not None and now - h.t > KEEP_S:
                    h.reset()
            return None
        out = [h.update(p, now) for h, p in zip(self._hold, at)]
        return out if any(p is not None for p in at) or any(now - h.t < KEEP_S for h in self._hold) else None

    def _triggers(self, now: float) -> Pads:
        pull = min(1.0, PULL_FROM + (1 - PULL_FROM) * (now - self._pull) / RAMP_S)
        return Pads(lt=pull, rt=pull)

    def _breathe(self, f: np.ndarray, now: float) -> Pads:
        light, pink = zip(*(ring(f, at) for at in HOME))
        t = now - self._phase_t
        if self._phase == "in":
            if self._pull is None:
                if t < REST_S:
                    return Pads()
                if min(pink) > 0.5:  # joined in the middle of a breath
                    return self._next("out", now, pull=True)
                self._pull, self._phase_t = now, now
                return self._triggers(now)
            if self._agrees(min(l + p for l, p in zip(light, pink)) >= FULL, self._on, now) or t > PULL_MOST_S:
                return self._next("turn", now)
            return self._triggers(now)
        if self._phase == "turn":  # let go until they are dark pink
            if self._agrees(min(pink) > 0.5, 0.05, now):
                return self._next("out", now, pull=True)
            if t > TURN_S:  # it was let go too early
                self._on = min(1.2, self._on + 0.3)
                return self._next("in", now)
            return Pads()
        if self._pull is None:  # it had let go because no new picture came: pull again
            self._pull = now
        empty = self._agrees(max(pink) <= EMPTY, self._on, now)
        if empty or t > PULL_MOST_S:
            self.breaths += empty
            return self._next("in", now)
        return self._triggers(now)

    def _agrees(self, seen: bool, seconds: float, now: float) -> bool:
        """Has every picture said so for so long?"""
        self._agree = None if not seen else now if self._agree is None else self._agree
        return seen and now - self._agree >= seconds

    def _next(self, phase: str, now: float, pull: bool = False) -> Pads:
        self._phase, self._phase_t, self._agree = phase, now, None
        self._pull = now if pull else None
        return self._triggers(now) if pull else Pads()
