"""Scanning a place with the phone's WAiNK app in GTA VI, without AI calls.

Worked out on a PS5 (December 2026). Near a place that can be scanned, the scan camera shows a small white ring of
dots on it. Leonida opens the camera, turns until it sees the ring, brings it into the frame in the middle, and holds
R1 once the game shows by a white "WAiNK IT" (grey before) that it can be scanned. Without "WAiNK IT" nothing is
near enough, and once round is enough to know. After a scan the game shows the
name of the place in a grey bar, and the new count at the top right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from capture import middle_16_9

SIZE = (1024, 576)  # the picture everything here was measured in
MID = (512, 288)  # the frame of the scan camera

PLATE = (986, 520, 998, 531)  # the white plate with "R1" behind "WAiNK IT"; it has a dark ring round it
BACK = (950, 543, 994, 562)  # "BACK (O)" below it, always white
ICON = (912, 516, 931, 533)  # the app's icon in front of the prompt
NAME = (788, 491, 1000, 529)  # inside the bar with the name of the place just scanned; the bar begins at 782 to 784
PHONE = (575, 325, 690, 410)  # where the app's icon is on the phone's screen

READY = 0.75  # brightness of the plate compared with "BACK": 0.42 to 0.5 while it is grey, 1.0 when it can be used
RIM = 30  # how much brighter the ring round the chosen app is than the phone behind it
RING = 0.66  # how much like the marker the best spot has to be: markers 0.70 to 0.89, anything else up to 0.62
CONTRAST = 50  # between its strokes and its middle: 84 and more on markers; an even wall can look like anything
BLACK = 20  # its middle is black: 0 to 4 on markers, 35 and more on leaves and glitter

LONG_S, LONG_WAIT_S = 1.2, 2.4  # a long press of D-pad up opens the camera directly
OPEN_S, APP_S = 1.9, 2.3  # otherwise: the phone comes out; its camera opens
STEP_S = 0.45  # between two presses on the phone
STEPS = 8
SETTLE_S = 0.3  # let the picture arrive after a turn
AIM_SETTLE_S = 0.45  # ... while aiming: the view runs on for 0.2 s and the picture is 0.25 to 0.3 s late
STILL = 2  # the marker stands still when it moved less than this between two pictures
TURN_S = 0.42  # one step of looking round, less than the width of the picture
ROUND = 9  # steps for once round
TILTS = (0.0, 0.3, -0.6, 0.9)  # s of tilting up before each round: as it is, up, down, higher up
AIM_TRIES = 12  # for one marker
AIM_MAX_S = (0.4, 0.5)  # the longest single push sideways, up or down
SLOWEST, FASTEST = 25, 2500  # pixels a second that a push may turn out to have moved the view
IDLE_MAX_S = 0.15  # the longest time a push may need before the view moves at all
HOLD_S = 1.6
NAME_S = 4.0  # wait for the name this long
MAX_S = 110.0


FAR = ("nothing that can be scanned is near enough, or it was scanned before (the game does not even show "
       "\"WAiNK IT\"): go closer first")
HIDDEN = "no marker in sight all round: too far away, something is in the way, or it was scanned before"
REFUSED = ("the game did not take the scan of what it offered (vehicles can be pointed at too); "
           "the place may have been scanned before")
VEHICLES = "nothing with a marker could be scanned: vehicles carry one too, or the place is too far away or hidden"


@dataclass
class Pad:
    rx: float = 0.0
    ry: float = 0.0
    ly: float = 0.0  # walking (homing.py)
    press: str = ""  # tap this button now
    hold: float = 0.15  # for so long


def _crop(f: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return f[y0:y1, x0:x1]


def _white(f: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """How bright the brightest neutral pixels are (text and symbols)."""
    return float(np.percentile(_crop(f, box).min(2), 93))


def fit(frame: np.ndarray) -> np.ndarray:
    """The picture as it was measured. Of an ultrawide one the middle: squeezed together, nothing fits any more."""
    frame = middle_16_9(frame)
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


def back_shown(f: np.ndarray) -> bool:
    """"BACK (O)": the scan camera shows it alone while nothing that can be scanned is near enough."""
    grey = _crop(f, BACK).min(2)  # letters, not a bright wall
    return _white(f, BACK) > 150 and _white(f, BACK) - float(np.percentile(grey, 40)) > 40


def ready(f: np.ndarray) -> bool:
    """The game offers the scan: "WAiNK IT (R1)" is as white as "BACK". Only the plate is measured: between the
    letters shows what is behind them, and a bright cloud there looked like white letters."""
    return camera_open(f) and float(np.percentile(_crop(f, PLATE).min(2), 75)) > READY * _white(f, BACK)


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


def _star(ox: float, oy: float) -> np.ndarray:
    """Six short white strokes with a dark outline round a black middle; ox, oy: between two pixels."""
    big = 16  # drawn large, then made small
    t = np.zeros(((HALF * 2 + 1) * big,) * 2, np.float32)

    def at(r: float, k: int) -> tuple[int, int]:
        a = k * math.pi / 3
        return (round((HALF + 0.5 + ox + r * math.sin(a)) * big), round((HALF + 0.5 + oy + r * math.cos(a)) * big))
    cv2.circle(t, at(0, 0), round(2.2 * big), -0.5, -1)
    for shade, width in ((-0.5, 2.8), (1.0, 1.4)):
        for k in range(6):
            cv2.line(t, at(2.2, k), at(4.2, k), shade, round(width * big))
    return cv2.resize(t, (HALF * 2 + 1,) * 2, interpolation=cv2.INTER_AREA)


HALF = 8
_RINGS = [_star(x, y) for x in (0.0, 0.5) for y in (0.0, 0.5)]
# Only the marker itself is compared, not what is round it: a floodlit tower beside it had spoiled the comparison.
_DISC = (np.hypot(*np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]) <= 4.6).astype(np.float32)


def _hidden(res: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Nothing is looked for in this part of the picture."""
    res[max(0, y0 - HALF):max(0, y1 - HALF), max(0, x0 - HALF):max(0, x1 - HALF)] = -1


def find_ring(f: np.ndarray) -> tuple[int, int, float] | None:
    """The white ring of six strokes on something that can be scanned: x, y, score."""
    grey = f.min(2).astype(np.float32)
    res = np.max([np.nan_to_num(cv2.matchTemplate(grey, t, cv2.TM_CCOEFF_NORMED, mask=_DISC),
                                nan=-1, posinf=-1, neginf=-1) for t in _RINGS], axis=0)
    res[cv2.erode(grey, np.ones((4, 4)))[HALF:-HALF, HALF:-HALF] >= BLACK] = -1
    w, h = SIZE
    for part in ((0, 0, w, 64), (0, 405, 250, h), (870, 490, w, h), (780, 130, w, 180),  # compass, minimap, texts
                 (MID[0] - 28, MID[1] - 16, MID[0] + 28, MID[1] + 16)):  # the frame itself
        _hidden(res, *part)
    for _ in range(12):
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < RING:
            return None
        part = (slice(y, y + 2 * HALF + 1), slice(x, x + 2 * HALF + 1))
        colour = f[part][_RINGS[0] > 0.5].mean(0)
        spot = grey[part]
        clear = spot[_DISC > 0].max() - spot[HALF - 1:HALF + 2, HALF - 1:HALF + 2].min() >= CONTRAST
        if clear and colour[1] - colour[2] < 35:  # the destination's green pin is no marker
            return x + HALF, y + HALF, float(score)
        res[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = -1
    return None


def name_shown(f: np.ndarray) -> bool:
    """After a scan the game writes the place's name in a grey bar where "WAiNK IT" was."""
    if _white(f, BACK) < 150 or camera_open(f):
        return False
    x0, y0, x1, y1 = NAME
    bar = f[y0:y1, x0:x1].min(2).astype(np.float32)
    edges = np.concatenate([bar[3:8], bar[-8:-3]])  # above and below the letters
    letters = bar[11:-11]
    return (float(np.abs(np.diff(cv2.blur(edges, (5, 1)), axis=1)).max()) < 9 and float(edges.std()) < 14
            and float(np.percentile(letters, 98)) - float(np.median(edges)) > 60)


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
        self._lost = 0
        self._nudges = 0
        self._skipped = 0
        self._refused = 0  # so often the game offered a scan and did not take it
        self._near = False  # the prompt was there: something that can be scanned is near enough
        self._seen: tuple[int, int, float] | None = None
        self._last: tuple[int, int, float, float] | None = None  # ring seen at x, y after turning so long
        self._was: tuple[int, int] | None = None  # the marker in the picture before, to see whether it stands still
        self._still = 0
        self._rate = [750.0, 700.0]  # pixels a second of full stick (measured), corrected while aiming
        self._idle = [0.0, 0.0]  # s before a push moves the view at all, learned while aiming

    # -- helpers
    def _end(self, now: float, ok: bool, why: str) -> Pad:
        self.ok, self.why = ok, why
        self._step, self._n, self._next = self._close, 0, now
        return Pad()

    def _turn(self, now: float, x: float, y: float, settle: float = SETTLE_S) -> Pad:
        """Full stick for so many seconds (sign = direction; y up), then wait for the picture."""
        self._stick = (now + abs(x), now + abs(y))
        self._dir = (math.copysign(1.0, x) if x else 0.0, math.copysign(1.0, y) if y else 0.0)
        self._next = now + max(abs(x), abs(y)) + settle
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
            self._step = self._search
            return Pad()
        if self._n == 0:
            self._n, self._next = 1, now + LONG_WAIT_S
            return Pad(press="DPAD_UP", hold=LONG_S)
        chosen = app_chosen(f)
        if self._n == 1 and chosen is None and back_shown(f):  # the camera, with nothing near
            self._step, self._n = self._search, 0
            return Pad()
        if self._n == 1 and chosen is None:  # neither the camera nor the phone: by way of the phone's home screen
            self._n, self._next = 2, now + OPEN_S
            return Pad(press="DPAD_UP")
        if chosen:
            self._step, self._next = self._wait_camera, now + APP_S
            return Pad(press="A")
        if self._n > STEPS + 1:
            return self._end(now, False, "the WAiNK app was not found on the phone (it cannot be used on a vehicle: get off first)")
        self._n += 1
        self._next = now + STEP_S
        return Pad(press="DPAD_DOWN")

    def _wait_camera(self, f: np.ndarray, now: float) -> Pad:
        if not camera_open(f) and not back_shown(f):
            return self._end(now, False, "the scan camera did not open")
        self._step = self._search
        self._n = 0
        return Pad()

    def _search(self, f: np.ndarray, now: float) -> Pad:
        if ready(f):
            return self._shoot(now)
        ring = find_ring(f)
        if ring is not None:
            if self._seen is None or math.hypot(ring[0] - self._seen[0], ring[1] - self._seen[1]) > 5:
                self._seen, self._next = ring, now + 0.15  # does it stay there?
                return Pad()
            self.log.append("Scan: the marker is in sight.")
            self._step, self._last, self._seen, self._nudges, self._aims, self._lost = self._aim, None, None, 0, 0, 0
            return self._aim(f, now)
        self._seen = None
        self._near = self._near or camera_open(f)
        self._n += 1
        if self._n >= ROUND:
            if not self._near:
                return self._end(now, False, FAR)
            self._n = 0
            self._round += 1
            if self._round >= len(TILTS):
                if self._refused:
                    return self._end(now, False, REFUSED)
                if self._skipped:
                    return self._end(now, False, VEHICLES)
                return self._end(now, False, HIDDEN)
            return self._turn(now, TURN_S, TILTS[self._round])
        return self._turn(now, TURN_S, 0.0)

    def _aim(self, f: np.ndarray, now: float) -> Pad:
        if ready(f):
            return self._shoot(now)
        ring, last = find_ring(f), self._last
        if ring is not None and last is not None and self._still < 6:  # the view may still be turning
            was, self._was = self._was, ring[:2]
            if was is None or math.dist(was, ring[:2]) >= STILL:
                self._still += 1
                self._next = now + 0.07
                return Pad()
        self._was, self._still = None, 0
        self._aims += 1
        if self._aims > AIM_TRIES:
            return self._skip(now)
        if last is not None:  # where it should be after the last turn
            dx, dy = last[0] - last[2] * self._rate[0], last[1] + last[3] * self._rate[1]
            if ring is not None and math.hypot(ring[0] - MID[0] - dx, ring[1] - MID[1] - dy) > \
                    60 + 0.7 * math.hypot(dx - last[0], dy - last[1]):
                ring = None  # something else that glitters
        if ring is not None:
            dx, dy = ring[0] - MID[0], ring[1] - MID[1]
            self._lost = self._nudges = 0
            if last is not None and math.hypot(dx, dy) < math.hypot(last[0], last[1]) - STILL:
                self._aims -= 1  # it comes closer: a slow view is no reason to give up
            if last is not None:  # learn how far a turn goes
                for i, (was, is_) in enumerate(((last[0], dx), (last[1], dy))):
                    push = last[2 + i]
                    moved = (was - is_) * math.copysign(1, push) * (1 if i == 0 else -1)
                    if push and abs(moved) <= STILL:  # so short that the view did not move at all
                        self._idle[i] = min(IDLE_MAX_S, self._idle[i] + 0.03)
                    elif push and abs(push) - self._idle[i] > 0.02:
                        seen = moved / (abs(push) - self._idle[i])
                        if SLOWEST < seen < FASTEST:
                            self._rate[i] = 0.4 * self._rate[i] + 0.6 * seen
        elif last is None or abs(dx) > 40 or abs(dy) > 28:  # lost: half the way back, then look round again
            self._lost += 1
            self._last = None
            if last is None or self._lost > 2:
                return self._skip(now)
            return self._turn(now, -last[2] / 2, -last[3] / 2)
        else:  # it should be behind the frame, where the game offers the scan
            self._nudges += 1
            if self._nudges > 4:
                return self._skip(now)
        x, y = (0.0 if abs(d) < near else math.copysign(min(longest, idle + max(0.03, 0.9 * abs(d) / rate)), d)
                for d, near, longest, idle, rate in zip((dx, -dy), (10, 8), AIM_MAX_S, self._idle, self._rate))
        if not x and not y:  # in the middle, but the game does not offer the scan
            x = math.copysign(self._idle[0] + 0.03, 1 if self._aims % 2 else -1)
        self._last = (dx, dy, x, y)
        return self._turn(now, x, y, AIM_SETTLE_S)

    def _skip(self, now: float) -> Pad:
        """This marker leads nowhere (vehicles carry one too): look on beyond it."""
        self._skipped += 1
        self._step, self._last, self._seen, self._aims = self._search, None, None, 0
        return self._turn(now, TURN_S, 0.0)

    def _shoot(self, now: float) -> Pad:
        self.log.append("Scan: the marker is in the frame - scanning.")
        self._step, self._next = self._result, now + HOLD_S + 0.2
        self._stop = now + HOLD_S + NAME_S
        return Pad(press="RB", hold=HOLD_S)

    def _result(self, f: np.ndarray, now: float) -> Pad:
        if name_shown(f):
            return self._end(now, True, "the game shows the name of the place")
        if now > self._stop:
            if ready(f) and self._aims <= AIM_TRIES:  # the button did not reach the game
                self._aims += 5
                return self._shoot(now)
            self._refused += 1
            return self._skip(now) if self._refused < 3 else self._end(now, False, REFUSED)
        return Pad()

    def _close(self, f: np.ndarray, now: float) -> Pad:
        self._n += 1
        if self._n > 3 or (self._n > 1 and not camera_open(f) and app_chosen(f) is None):
            self.done = True
            return Pad()
        self._next = now + 1.2
        return Pad(press="B")
