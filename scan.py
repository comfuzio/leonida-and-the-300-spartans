"""Scanning a place with the phone's WAiNK app in GTA VI, without AI calls.

Worked out on a PS5 (December 2026). Near a place that can be scanned, the scan camera shows a small white ring of
dots on it. Leonida opens the camera, turns until it sees the ring, brings it into the frame in the middle, and holds
R1 once the game shows by a white "WAiNK IT" (grey before) that it can be scanned. The game then writes the new
count at the top right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (1024, 576)  # the picture everything here was measured in
MID = (512, 288)  # the frame of the scan camera

PROMPT = (928, 512, 994, 541)  # "WAiNK IT (R1)", without the app's icon
BACK = (950, 543, 994, 562)  # "BACK (O)" below it, always white
ICON = (912, 516, 931, 533)  # the app's icon in front of the prompt
MESSAGE = (806, 143, 978, 167)  # "WAiNK Landmarks 8 / 31"
PHONE = (575, 325, 690, 410)  # where the app's icon is on the phone's screen

READY = 0.78  # brightness of "WAiNK IT" compared with "BACK": 0.44 to 0.67 while it is grey, 0.86 to 0.94 when it can be used
RIM = 30  # how much brighter the ring round the chosen app is than the phone behind it
RING = 0.66  # how ring-like the best spot has to be

OPEN_S, APP_S = 1.9, 2.3  # the phone comes out; the camera opens
STEP_S = 0.45  # between two presses on the phone
STEPS = 8
SETTLE_S = 0.3  # let the picture arrive after a turn
TURN_S = 0.42  # one step of looking round, less than the width of the picture
ROUND = 9  # steps for once round
TILTS = (0.0, 0.55, 0.5, -1.7)  # s of tilting up before each round: straight, up, higher, down
AIM_TRIES = 14
HOLD_S = 1.6
COUNT_S = 4.0  # wait for the message this long
MAX_S = 110.0


@dataclass
class Pad:
    rx: float = 0.0
    ry: float = 0.0
    press: str = ""  # tap this button now
    hold: float = 0.15  # for so long


def _crop(f: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return f[y0:y1, x0:x1]


def _white(f: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """How bright the brightest neutral pixels are (text and symbols)."""
    return float(np.percentile(_crop(f, box).min(2), 93))


def fit(frame: np.ndarray) -> np.ndarray:
    if (frame.shape[1], frame.shape[0]) == SIZE:
        return frame
    return cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)


def _app_colours(f: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the pink and the light blue of the app's icon."""
    a = _crop(f, box).astype(np.int16)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    return (r - g > 22) & (b - g > 15), (b - r > 50) & (g - r > 25)


def camera_open(f: np.ndarray) -> bool:
    """The scan camera with its prompt is on the screen."""
    pink, blue = _app_colours(f, ICON)
    return pink.mean() > 0.13 and blue.mean() > 0.13 and _white(f, BACK) > 150


def ready(f: np.ndarray) -> bool:
    """The game offers the scan: "WAiNK IT" is as white as "BACK"."""
    return camera_open(f) and _white(f, PROMPT) > READY * _white(f, BACK)


def app_chosen(f: np.ndarray) -> bool | None:
    """On the phone: is the WAiNK icon the chosen one (white ring)? None: the icon is not in sight."""
    pink, _ = _app_colours(f, PHONE)
    n, _, stats, mids = cv2.connectedComponentsWithStats(cv2.morphologyEx(
        pink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    best = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], default=0)
    if not best or stats[best, cv2.CC_STAT_AREA] < 60:
        return None
    x1 = PHONE[0] + stats[best, 0] + stats[best, 2]  # the pink half ends at the right and bottom rim
    y1 = PHONE[1] + stats[best, 1] + stats[best, 3]
    grey = cv2.GaussianBlur(f.min(2), (3, 3), 0).astype(np.float32)
    rim = 0.0
    for cx in range(x1 - 17, x1 - 9):
        for cy in range(y1 - 17, y1 - 9):
            on, out = (np.mean([grey[int(round(cy + q * s)), int(round(cx + q * c))] for c, s in _CIRCLE]) for q in (17, 22))
            rim = max(rim, float(on - out))
    return rim > RIM


_CIRCLE = [(math.cos(k * math.pi / 8), math.sin(k * math.pi / 8)) for k in range(16)]


def _ring(radius: float) -> np.ndarray:
    t = np.zeros((HALF * 2 + 1,) * 2, np.float32)
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    for k in range(6):
        x, y = radius * math.sin(k * math.pi / 3), radius * math.cos(k * math.pi / 3)
        t += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 0.9 ** 2))
    return t


HALF = 8
_RINGS = [_ring(r) for r in (3.4, 3.9)]


def _hidden(res: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Nothing is looked for in this part of the picture."""
    res[max(0, y0 - HALF):max(0, y1 - HALF), max(0, x0 - HALF):max(0, x1 - HALF)] = -1


def find_ring(f: np.ndarray) -> tuple[int, int, float] | None:
    """The white ring of six dots on something that can be scanned: x, y, score."""
    grey = f.min(2).astype(np.float32)
    res = np.maximum(*(cv2.matchTemplate(grey, t, cv2.TM_CCOEFF_NORMED) for t in _RINGS))
    w, h = SIZE
    for part in ((0, 0, w, 64), (0, 405, 250, h), (870, 490, w, h), (780, 130, w, 180),  # compass, minimap, texts
                 (MID[0] - 28, MID[1] - 16, MID[0] + 28, MID[1] + 16)):  # the frame itself
        _hidden(res, *part)
    for _ in range(6):
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < RING:
            return None
        p = grey[y:y + 2 * HALF + 1, x:x + 2 * HALF + 1]
        dots = float(p[_RINGS[0] > 0.6].mean())
        colour = f[y:y + 2 * HALF + 1, x:x + 2 * HALF + 1][_RINGS[0] > 0.6].mean(0)
        if (dots - float(np.median(p)) > 25 and dots - float(p[HALF, HALF]) > 8
                and colour[1] - colour[2] < 35):  # the destination's green pin is no marker
            return x + HALF, y + HALF, float(score)
        res[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = -1
    return None


def message_shown(f: np.ndarray) -> float:
    """How much white text is where the game writes the new count."""
    a = _crop(f, MESSAGE).min(2)
    low = cv2.blur(a, (31, 31)).astype(np.int16)
    return float(((a.astype(np.int16) - low > 60) & (a > 150)).mean())


class Scan:
    """One scan: open the camera, look round, aim, scan, close. Call ``update`` with every new picture;
    ``done`` tells when it is over, ``ok`` whether the game counted it, ``why`` what happened."""

    def __init__(self, now: float) -> None:
        self.done = self.ok = False
        self.why = ""
        self.log: list[str] = []  # for the agent's log
        self._t0 = now
        self._next = now  # the next step may start
        self._stop = now  # the stick is let go
        self._stick = (now, now)  # rx, ry until
        self._dir = (0.0, 0.0)
        self._step = self._open
        self._n = 0
        self._round = 0
        self._aims = 0
        self._last: tuple[int, int, float, float] | None = None  # ring seen at x, y after turning so long
        self._rate = [750.0, 270.0]  # pixels a second of full stick (measured), corrected while aiming
        self._before = 0.0
        self._tilted = 0.0

    # -- helpers
    def _end(self, now: float, ok: bool, why: str) -> Pad:
        self.ok, self.why = ok, why
        self._step, self._n, self._next = self._close, 0, now
        return Pad()

    def _turn(self, now: float, x: float, y: float) -> Pad:
        """Full stick for so many seconds (sign = direction; y up), then wait for the picture."""
        self._stick = (now + abs(x), now + abs(y))
        self._dir = (math.copysign(1.0, x) if x else 0.0, math.copysign(1.0, y) if y else 0.0)
        self._next = now + max(abs(x), abs(y)) + SETTLE_S
        return Pad(*self._dir)

    def update(self, frame: np.ndarray, now: float) -> Pad:
        if self.done:
            return Pad()
        if now < self._next:
            return Pad(self._dir[0] if now < self._stick[0] else 0.0, self._dir[1] if now < self._stick[1] else 0.0)
        if now - self._t0 > MAX_S and self._step != self._close:
            return self._end(now, False, "it took too long")
        return self._step(fit(frame), now)

    # -- steps
    def _open(self, f: np.ndarray, now: float) -> Pad:
        if camera_open(f):
            self._step, self._before = self._search, message_shown(f)
            return Pad()
        if self._n == 0:
            self._n, self._next = 1, now + OPEN_S
            return Pad(press="DPAD_UP")
        chosen = app_chosen(f)
        if chosen:
            self._step, self._next = self._wait_camera, now + APP_S
            return Pad(press="A")
        if self._n > STEPS:
            return self._end(now, False, "the WAiNK app was not found on the phone")
        self._n += 1
        self._next = now + STEP_S
        return Pad(press="DPAD_DOWN")

    def _wait_camera(self, f: np.ndarray, now: float) -> Pad:
        if not camera_open(f):
            return self._end(now, False, "the scan camera did not open")
        self._step, self._before = self._search, message_shown(f)
        self._n = 0
        return Pad()

    def _search(self, f: np.ndarray, now: float) -> Pad:
        if ready(f):
            return self._shoot(now)
        ring = find_ring(f)
        if ring is not None:
            self.log.append("Scan: the marker is in sight.")
            self._step, self._last = self._aim, None
            return self._aim(f, now)
        self._n += 1
        if self._n >= ROUND:
            self._n = 0
            self._round += 1
            if self._round >= len(TILTS):
                return self._end(now, False, "no marker in sight all round: too far away, something is in the way, "
                                             "or it was scanned before")
            return self._turn(now, TURN_S, TILTS[self._round])
        return self._turn(now, TURN_S, 0.0)

    def _aim(self, f: np.ndarray, now: float) -> Pad:
        if ready(f):
            return self._shoot(now)
        ring = find_ring(f)
        self._aims += 1
        if self._aims > AIM_TRIES:
            return self._end(now, False, "the marker cannot be scanned from here: go closer or round what is in the way")
        if ring is None and self._last is not None:  # behind the frame, or hidden: where it should be by now
            dx = self._last[0] - self._last[2] * self._rate[0]
            dy = self._last[1] + self._last[3] * self._rate[1]
            if abs(dx) > 60 or abs(dy) > 45:
                self._last = None
        if ring is None and self._last is None:  # move a little and look again
            return self._turn(now, 0.05 if self._aims % 2 else -0.05, 0.05 if self._aims % 4 < 2 else -0.05)
        if ring is not None:
            dx, dy = ring[0] - MID[0], ring[1] - MID[1]
        if ring is not None and self._last is not None:  # learn how far a turn goes
            for i, (was, is_) in enumerate(((self._last[0], dx), (self._last[1], dy))):
                t = self._last[2 + i]
                if abs(t) > 0.06:
                    seen = (was - is_) / t * (1 if i == 0 else -1)
                    if 60 < seen < 1500:
                        self._rate[i] = 0.5 * self._rate[i] + 0.5 * seen
        x = max(-0.5, min(0.5, dx / self._rate[0]))
        y = max(-0.6, min(0.6, -dy / self._rate[1]))
        x = 0.0 if abs(dx) < 8 else math.copysign(max(0.035, abs(x)), x)
        y = 0.0 if abs(dy) < 6 else math.copysign(max(0.035, abs(y)), y)
        self._last = (dx, dy, x, y)
        return self._turn(now, x, y)

    def _shoot(self, now: float) -> Pad:
        self.log.append("Scan: the marker is in the frame - scanning.")
        self._step, self._next = self._count, now + HOLD_S + 0.2
        self._stop = now + HOLD_S + COUNT_S
        return Pad(press="RB", hold=HOLD_S)

    def _count(self, f: np.ndarray, now: float) -> Pad:
        if message_shown(f) > self._before + 0.02:
            return self._end(now, True, "the game shows the new count")
        if now > self._stop:
            if ready(f) and self._aims <= AIM_TRIES:  # the button did not reach the game
                self._aims += 5
                return self._shoot(now)
            return self._end(now, False, "the game showed no new count")
        return Pad()

    def _close(self, f: np.ndarray, now: float) -> Pad:
        self._n += 1
        if self._n > 3 or (self._n > 1 and not camera_open(f) and app_chosen(f) is None):
            self.done = True
            return Pad()
        self._next = now + 1.2
        return Pad(press="B")
