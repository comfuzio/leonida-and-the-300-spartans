"""Riding a motorbike on its back wheel for as long as possible, without AI calls.

Learned in GTA VI on a PS5 (December 2026); this control completed the game's challenge (0.4 km) on an SFB 1000. The
stick stays fully back and the front wheel is kept fairly low with quick, strong corrections of the gas; a high wheel
tips over backwards. How high the wheel is shows in the picture from behind: the
number plate sinks towards the tyre's foot as the front comes up. The plate is found as a bright box with something
dark above it (lamp, seat) and the dark tyre below, so neither the light nor the rider's clothes matter much.

Own work; the idea of balancing with feedback from what is seen owes something to "Learning Bicycle Stunts"
(Tan, Gu, Liu, Turk; Georgia Tech, 2014).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from capture import middle_16_9

SIZE = (1024, 576)  # the picture everything here was measured in
CROP = (440, 340, 590, 520)  # x0, y0, x1, y1: the bike seen from behind
SEEN = 0.75  # how plate-like the best spot has to be

ROLL_S, ROLL_GAS = 2.4, 0.36  # roll first, so that the camera comes round behind the bike
LEAN_S = 0.1  # then the stick goes back
MAX_S = 22.0  # a fast bike covers 800 m in this time; the drag strip ends soon after
QUICK_H, QUICK_V = 0.02, 0.035  # s: smoothing of the height and its speed; slower than this it starts to rock
LOST_S = 0.9  # plate gone this long = fallen
STOP_S = 1.8  # brake afterwards
PIN_S = 1.0  # the destination gone from the compass this long = nearly there: the road may end
NO_PLATE = 0.5  # seen in fewer than this share of the pictures while rolling = not a bike from behind


@dataclass
class Balance:
    """Gas for the wheel height ``h`` (83 = on the ground, about 110-125 = a steady wheelie, over 145 = nearly upright).

    Fitted to rides in the game: the higher the wheel, the less gas holds it there, and near the top hardly any. The
    gas for a height comes from that curve; the rest corrects quickly what is left."""
    aim: float = 112.5
    gas: float = 0.72  # holds the wheel at 110
    curve: float = 0.41  # how much of the fitted curve to follow
    kp: float = 0.015  # less gas per unit too high
    kd: float = 0.0083  # less gas per unit/s on the way up
    ki: float = 0.0081  # per unit and second: learns what this bike and speed need ...
    learn: float = 0.12  # ... up to this much gas
    lift: float = 98.0  # full gas from the start until the wheel gets here ...
    lift_s: float = 3.0  # ... or for this long
    lift_gas: float = 1.0
    ahead: float = 0.28  # s: how far ahead of the picture to look for that
    min_gas: float = 0.03
    max_gas: float = 1.0
    tip: float = 140.0  # nearly over: closing the gas is too slow here, a tap of the brake brings the bike back
    tip_brake: float = 0.3
    learnt: float = field(default=0.0, init=False)

    def tipping(self, h: float, v: float) -> bool:
        return h + 0.15 * v > self.tip

    def throttle(self, h: float, v: float, dt: float = 0.0) -> float:
        self.learnt = max(-self.learn, min(self.learn, self.learnt - self.ki * (h - self.aim) * min(0.05, dt)))
        h += 0.01 * v
        y = max(-15.0, min(30.0, h - 110))
        gas = self.gas - self.curve * (1.9 * y + 0.34 * y * y) / 650 + self.learnt
        return max(self.min_gas, min(self.max_gas, gas - self.kp * (h - self.aim) - self.kd * v))


def _box(a: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.boxFilter(a, -1, (w, h), borderType=cv2.BORDER_REPLICATE)


def _shift(a: np.ndarray, d: int, edge: float | None = None) -> np.ndarray:
    """Every pixel gets the value ``d`` rows below it (above it when negative)."""
    out = np.roll(a, -d, 0)
    if d > 0:
        out[-d:] = out[-d - 1] if edge is None else edge
    else:
        out[:-d] = out[-d] if edge is None else edge
    return out


class WheelHeight:
    """How high the front wheel is, from where the number plate is in the picture."""

    def __init__(self) -> None:
        self.y: int | None = None
        self.x = 75.0
        self._missed = 0

    def _find(self, bgr: np.ndarray) -> tuple[int, int, float]:
        c = bgr.astype(np.float32)
        light = np.log(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) + 8)
        sat = (c.max(2) - c.min(2)) / (c.max(2) + 20)
        plate = _box(light - 0.9 * np.clip(sat - 0.25, 0, 1), 21, 7)  # bright, not coloured
        below = plate - _shift(_box(light, 9, 9), 14)  # the tyre is darker
        above = plate - _shift(_box(light, 13, 5), -12)  # the lamp or the seat is darker
        b, g, r = c[..., 0], c[..., 1], c[..., 2]
        red = np.clip((r - np.maximum(b, g)) / (r + 12) - 0.28, 0, 0.3)  # the lamp, when it is lit
        red[(r < 26) | (g > b * 1.45 + 6)] = 0
        red = _shift(_box(red, 13, 7), -12, 0.0)
        like = (np.minimum(below, 1.6) + 0.6 * np.minimum(above, 1.2) - 2.5 * np.clip(0.18 - above, 0, 0.4)
                + 4 * np.minimum(red, 0.2))
        ys, xs = np.arange(like.shape[0]), np.arange(like.shape[1])
        like = like - ((xs - 75) / 28.0)[None] ** 2
        if self.y is not None and self._missed < 10:  # it does not jump
            like = like - ((ys - self.y) / 24.0)[:, None] ** 2 - 0.5 * ((xs - self.x) / 22.0)[None] ** 2
        _, best, _, at = cv2.minMaxLoc(like[45:168, 36:114])
        return at[1] + 45, at[0] + 36, best

    def __call__(self, frame: np.ndarray, t: float) -> tuple[float, bool]:
        """-> (height, plate seen). ``t``: seconds since the bike left; the camera is nearer at first."""
        x0, y0, x1, y1 = CROP
        y, x, best = self._find(frame[y0:y1, x0:x1])
        seen = best > SEEN
        if seen:
            self.y, self.x, self._missed = y, float(x), 0
        else:
            self._missed += 1
        at = 102 if self.y is None else self.y
        if not seen and at >= 126:
            at = 157  # out of sight at the bottom: nearly upright
        flat = 83 + 17 * max(0.0, min(1.0, 1 - (t - 0.4) / 1.4))
        return 108 + (at - flat) * 0.66, seen


def race_marker(frame: np.ndarray) -> float | None:
    """Where the pink marker of a race or time trial stands: 0 = straight ahead, 1 = 90 degrees to the right."""
    x0 = 312
    hsv = cv2.cvtColor(frame[50:330, x0:712], cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (162, 68, 150), (175, 190, 255))
    _, most, _, (x, y) = cv2.minMaxLoc(cv2.boxFilter(pink.astype(np.float32) / 255, -1, (17, 17), normalize=False))
    if most < 45:
        return None
    left = max(0, x - 11)
    cols = np.nonzero(pink[max(0, y - 9):y + 10, left:x + 12])[1]
    return ((int(cols.min()) + int(cols.max())) / 2 + left + x0 - SIZE[0] / 2) / 1147


class _Aim:
    """Keeps the bike pointed at a marker. Its stick has a wide dead zone, so corrections start beyond it."""

    def __init__(self, k: float, kd: float, most: float, window: float, fade: float) -> None:
        self.k, self.kd, self.most, self.window, self.fade = k, kd, most, window, fade
        self.stick = 0.0
        self._seen: list[tuple[float, float]] = []

    def update(self, t: float, off: float | None) -> float:
        if off is None:
            self.stick *= self.fade
            return self.stick
        self._seen = [s for s in self._seen if t - s[0] < self.window] + [(t, off)]
        first = self._seen[0]
        turn = (off - first[1]) / max(0.05, t - first[0]) if len(self._seen) > 3 else 0.0
        want = off + self.kd * turn
        self.stick = 0.0 if abs(want) < 0.012 else math.copysign(min(self.most, 0.25 + self.k * abs(want)), want)
        return self.stick


@dataclass
class Pad:
    lx: float = 0.0
    ly: float = 0.0
    gas: float = 0.0
    brake: float = 0.0


class Wheelie:
    """One ride: roll, lift the wheel, keep it up, brake. Call ``update`` with every new picture, as often as
    possible (the ride in the game had about 80 a second); ``done`` tells when it is over."""

    def __init__(self, now: float, balance: Balance | None = None) -> None:
        self.balance = balance or Balance()
        self.done = False
        self.why = ""  # how it ended
        self.seconds = 0.0  # time with the stick back
        self.h, self.v = 0.0, 0.0
        self._t0 = now
        self._last_t = now
        self._up_t: float | None = None  # the ride proper began
        self._end_t: float | None = None
        self._seen_t = now
        self._steer_t = float("-inf")
        self._pin_t: float | None = None  # the destination was on the compass
        self._rolled = [0, 0]  # pictures with the plate, all pictures
        self._launch = True
        self._height = WheelHeight()
        self._aim = _Aim(0.8, 0.45, 0.9, 0.35, 0.9)

    def _end(self, now: float, why: str) -> Pad:
        self.why, self._end_t = why, now
        self.seconds = max(0.0, self._seen_t - self._up_t) if self._up_t is not None else 0.0
        return Pad(brake=0.55)

    def update(self, frame: np.ndarray, now: float, marker=lambda: None) -> Pad:
        """``marker``: asked for the bearing of the destination when no race marker is in sight."""
        if self._end_t is not None:
            self.done = now - self._end_t >= STOP_S
            return Pad(brake=0.0 if self.done else 0.55)
        frame = middle_16_9(frame)
        if (frame.shape[1], frame.shape[0]) != SIZE:
            frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        steer = now - self._steer_t >= (0.02 if self._up_t is None else 0.05)
        if steer:
            self._steer_t = now
            off = race_marker(frame)
            if off is None:
                off = marker()
                if off is not None:
                    self._pin_t = now
            elif self._pin_t is not None:  # following a race now, not the destination
                self._pin_t = None
            self._aim.update(now, off)
        if self._up_t is None:
            return self._roll(frame, now)
        t = now - self._up_t
        if t > MAX_S:
            return self._end(now, "time is up")
        if self._pin_t is not None and now - self._pin_t > PIN_S:
            return self._end(now, "the destination is close")
        dt = self._follow_wheel(frame, now, t)
        if now - self._seen_t > LOST_S:
            return self._end(now, "the bike fell over or its number plate is out of sight")
        if t <= LEAN_S:
            return Pad(lx=self._aim.stick, gas=0.6)
        b = self.balance
        if self._launch and (self.h + b.ahead * self.v > b.lift or t > b.lift_s):
            self._launch = False
        if b.tipping(self.h, self.v):
            self._launch = False
            return Pad(lx=self._aim.stick, ly=-1.0, brake=b.tip_brake)
        gas = b.lift_gas if self._launch else b.throttle(self.h, self.v, dt)
        return Pad(lx=self._aim.stick, ly=-1.0, gas=gas)

    def _roll(self, frame: np.ndarray, now: float) -> Pad:
        t = now - self._t0
        if t > ROLL_S / 2:  # the camera needs the first half
            x0, y0, x1, y1 = CROP
            self._rolled[0] += WheelHeight()._find(frame[y0:y1, x0:x1])[2] > SEEN
            self._rolled[1] += 1
        if t >= ROLL_S:
            if self._rolled[0] < NO_PLATE * max(1, self._rolled[1]):
                return self._end(now, "no number plate seen from behind: is this a motorbike?")
            self._up_t = self._last_t = self._seen_t = now
            self._aim = _Aim(0.5, 0.6, 0.42, 0.45, 0.7)
            return Pad(gas=0.6)
        return Pad(lx=self._aim.stick, gas=ROLL_GAS)

    def _follow_wheel(self, frame: np.ndarray, now: float, t: float) -> float:
        dt = max(0.004, now - self._last_t)
        self._last_t = now
        h, seen = self._height(frame, t)
        if seen or h > 145:
            self._seen_t = now
        if t <= dt or self.h == 0.0:
            self.h = h
            return dt
        old = self.h
        self.h += min(1.0, dt / QUICK_H) * (h - self.h)
        self.v += min(1.0, dt / QUICK_V) * ((self.h - old) / dt - self.v)
        return dt
