"""Refuels the vehicle that the character sits in, beside a pump (GTA VI): Services, Refuel, hold R2 until the tank is full.

The steps were done on a PS5 by hand (December 2026): Cross for a second opens "Services", Cross on "Refuel", R2 for about
11 seconds. The game sometimes ends it early without filling the tank, so the fuel ring is read afterwards, and it is tried
once more. In a vehicle R2 is the accelerator: it is only held while the game shows the R2 sign and nothing in the picture
moves. The ring stands above the minimap, a small pump in a circle; exactly where and in which colours was only read about.
"""

from __future__ import annotations

from collections.abc import Callable, Generator

import cv2
import numpy as np

import signs
from capture import middle_16_9
from couple import _line as words_beside
from menutext import fits
from savegame import LOOK_S, Reader, Screen, beside, look, one_of
from signs import Pads

# ---- what the game says ----
SERVICES, REFUEL = ("SERVICES", "SERVICE"), ("REFUEL", "REFUEL VEHICLE", "FILL UP")
LEAVE = ("BACK", "EXIT", "CLOSE", "LEAVE", "CANCEL")
WORD = 0.8
NO_ROW = '"Refuel" did not appear under "Services"'
# ---- the ring, in a picture 1024 wide ----
SIZE = (1024, 576)
WHERE = (0, 285, 300, 445)  # x0, y0, x1, y1: the strip above the minimap
RADIUS = (8, 24)
LIGHT, RIM = 135, 35  # the filled part is so bright, and so much brighter than the empty part
ROUND = 24  # mean contrast of the line all round
FULL = 0.97
K = 3  # the strip is enlarged so much
# ---- times, in seconds ----
MAX_S = 100.0
STILL_S, MOVED = 0.8, 5.0  # nothing moves for so long; mean change of a small grey picture when it drives
DAY = 15.0  # the contrast of that small picture by day
FIND_S, OPEN_S, BEGIN_S = 4.0, 3.0, 9.0  # by hand it took up to 7 s until the sign for R2 came
HOLD_S, TAP_S = 1.0, 0.1  # Cross for "Services"; for a row
FILL_S, SIGN_S = 11.0, 0.8  # R2; the sign may be away so long
CHECK_S = 4.0
STALE_S = 0.4  # without a new picture R2 is let go
MOST_ROWS = 8

Steps = Generator[Pads, None, bool]


def gauge(frame: np.ndarray) -> float | None:
    """How full the tank is, 0..1, or None when no such ring is seen."""
    f = middle_16_9(frame)
    if (f.shape[1], f.shape[0]) != SIZE:
        f = cv2.resize(f, SIZE, interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = WHERE
    g = cv2.resize(f[y0:y1, x0:x1].max(2), None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, 12, param1=80, param2=13, minRadius=RADIUS[0] * K, maxRadius=RADIUS[1] * K)
    if circles is None:
        return None
    # The circles found are a little off, as the bright part pulls them: the best one near each has a line all round.
    best = max((_fit(g, *c[:3]) for c in circles.reshape(-1, circles.shape[-1])[:14]), key=lambda v: v[0])
    return _share(g, *best[1:]) if best[0] > ROUND else None


_ANGLES = np.linspace(0, 2 * np.pi, 72, endpoint=False)
_SIN, _COS = np.sin(_ANGLES), np.cos(_ANGLES)


def _on(g: np.ndarray, cx, cy, radius) -> np.ndarray:
    """The brightness on circles; the last axis is the angle."""
    cx, cy, radius = (np.asarray(v, np.float32)[..., None] for v in (cx, cy, radius))
    x = np.rint(cx + radius * _SIN).astype(int).clip(0, g.shape[1] - 1)
    y = np.rint(cy - radius * _COS).astype(int).clip(0, g.shape[0] - 1)
    return g[y, x].astype(np.float32)


_STEPS = np.array([(x, y, r) for x in range(-6, 7, 2) for y in range(-6, 7, 2) for r in range(-8, 9, 2)], np.float32)


def _fit(g: np.ndarray, cx: float, cy: float, r: float) -> tuple[float, float, float, float]:
    """The circle near this one with the clearest line all round, filled or not: how clear, and where."""
    x, y, r = cx + _STEPS[:, 0], cy + _STEPS[:, 1], np.maximum(RADIUS[0] * K, r + _STEPS[:, 2])
    line = _on(g, x, y, r)
    clear = 0.75 * (line - _on(g, x, y, r - 4 * K)).clip(-20, 45) + 0.25 * (line - _on(g, x, y, r + 3 * K)).clip(-20, 45)  # outside may be anything
    score = clear.mean(1)
    i = int(score.argmax())
    return float(score[i]), float(x[i]), float(y[i]), float(r[i])


def _share(g: np.ndarray, cx: float, cy: float, r: float) -> float | None:
    """The filled share of this circle; None when it is no gauge."""
    line = np.median([_on(g, cx, cy, r + d) for d in (-2, 0, 2)], axis=0)
    dark = min(float(line.min()), 110.0)
    filled = (line > LIGHT) & (line > dark + RIM) & (line > (dark + float(np.percentile(line, 98))) / 2)
    filled = np.median([np.roll(filled, d) for d in (-1, 0, 1)], axis=0) > 0
    edges = int((filled != np.roll(filled, 1)).sum())
    if edges > 2 or not filled.any():
        return None
    if edges and not (filled[:5].any() or filled[-5:].any()):  # it is filled from the top on
        return None
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    middle = g[np.hypot(xx - cx, yy - cy) < 0.5 * r]
    pump = float((middle > LIGHT).mean()) if middle.size else 0.0
    if not 0.1 < pump < 0.85:  # the small pump in it
        return None
    return float(filled.mean())


class Refuel:
    """A small state machine like the ones in cab.py and savegame.py."""

    name = "Refuelling"
    still_s = 3.0  # hardly anything moves at the pump

    def __init__(self, now: float) -> None:
        self.done, self.ok, self.why = False, False, ""
        self.log: list[str] = []
        self.now = self._began = self._fresh_t = now
        self.tank: float | None = None
        self.screen, self._signs, self._words = Screen(), set(), False
        self._for = ""  # what has to be read now: "services", "list", "R2" or nothing
        self._place: tuple[int, int] | None = None  # of the R2 sign
        self._frame: np.ndarray | None = None
        self._small: np.ndarray | None = None
        self._still_t, self._look_t, self._looks = now, float("-inf"), 0
        self._reader, self._unread = Reader(), True
        self._run = self._steps()

    def update(self, frame: np.ndarray, now: float, fresh: bool = True) -> Pads:
        self.now = now
        if self.done:
            return Pads()
        self._unread |= fresh
        if fresh:
            self._fresh_t = now
        if now - self._look_t >= LOOK_S:
            self._look_t, self._looks = now, self._looks + 1
            if self._unread:
                self._see(frame, now)
        try:
            return next(self._run)
        except StopIteration as end:
            self.done, self.ok = True, bool(end.value)
            return Pads()

    def _see(self, frame: np.ndarray, now: float) -> None:
        self._frame, self._unread = frame, False
        self.screen = look(frame, self._reader) if self._for == "list" else Screen()
        self._words, self._signs = False, set()
        if self._for == "R2":
            self._r2(signs.fit(frame))
        elif self._for == "services":
            self._services(signs.fit(frame))
        small = cv2.resize(cv2.cvtColor(middle_16_9(frame), cv2.COLOR_BGR2GRAY)[:frame.shape[0] * 6 // 10], (48, 18),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        moved = MOVED * min(1.0, max(0.1, float(small.std()) / DAY))  # at night everything differs less
        if self._small is None or float(np.median(np.abs(small - self._small))) > moved:  # the median: somebody may walk by
            self._still_t = now
        self._small = small

    def _services(self, f: np.ndarray) -> None:
        seen = signs.look(f)
        self._words = any(n == "A" and any(fits(text, w) >= WORD for side in ("left", "right") for text, _ in words_beside(f, x, y, side)
                                           for w in SERVICES) for n, x, y, _ in seen.buttons())

    def _r2(self, f: np.ndarray) -> None:
        """Is the R2 sign there? Once it was seen, only its place is looked at: that is quick, and it has to be."""
        h, w = f.shape[:2]
        if self._place is not None:
            x, y = self._place
            x0, y0, x1, y1 = max(0, x - 45), max(0, y - 40), min(w, x + 45), min(h, y + 40)
            if "RT" in signs.look(f[y0:y1, x0:x1], (0.0, 0.0, (x1 - x0) / signs.SIZE[0], (y1 - y0) / signs.SIZE[1])).at:
                self._signs = {"RT"}
            return
        at = signs.look(f).at.get("RT")
        if at is not None:
            self._signs, self._place = {"RT"}, (int(at[0]), int(at[1]))

    # -- helpers
    @property
    def still(self) -> bool:
        return self.now - self._still_t >= STILL_S

    def _wait(self, seconds: float, until: Callable[[], bool]) -> Steps:
        """Until ``until()`` is true in two looks in a row; False when the time is over."""
        end, since = self.now + seconds, None
        while self.now < end:
            yield Pads()
            if not until():
                since = None
            elif since is None:
                since = self._looks
            elif self._looks > since:
                return True
        return False

    def _fuel(self, seconds: float, least: float = 0.0) -> Steps:
        """Read the ring; the same in two looks. ``least``: wait for so much."""
        self.tank, old, seen, end = None, None, self._looks, self.now + seconds
        while self.now < end:
            yield Pads()
            if self._looks == seen:
                continue
            seen = self._looks
            new = gauge(self._frame)
            if new is not None and old is not None and abs(new - old) < 0.05:
                self.tank = new
                if new >= least:
                    return True
            old = new
        return False

    # -- the steps
    def _steps(self) -> Steps:
        if not (yield from self._wait(3.0, lambda: self.still)):
            self.why = "the vehicle does not stand still"
            return False
        if not (yield from self._fuel(1.0)):
            yield Pads(press="DPAD_DOWN", hold=TAP_S)  # shows the vehicle's name, fuel and state
            yield from self._fuel(2.0)
        if self.tank is not None and self.tank >= FULL:
            self.why = "the tank is full already"
            return True
        before = self.tank
        for again in (False, True):
            if not (yield from self._begin()) or not (yield from self._fill()):
                return False
            if not (yield from self._fuel(1.5, FULL)):
                yield Pads(press="DPAD_DOWN", hold=TAP_S)
                yield from self._fuel(CHECK_S, FULL)
            if self.tank is None:
                self.why = "R2 was held, but the fuel ring could not be read: look yourself whether the tank is full"
                return False
            if self.tank >= FULL:
                self.why = "the tank is full" + (f" (it was {before:.0%})" if before is not None else "")
                return True
            if not again:
                self.log.append(f"Refuelling: it ended early at about {self.tank:.0%}, trying once more.")
        self.why = f"the tank is only about {self.tank:.0%} full after two tries"
        return False

    def _begin(self) -> Steps:
        """Cross for a second on "Services", then "Refuel"."""
        listed = lambda: self._row() is not None  # noqa: E731
        for again in (False, True):  # a press can get lost
            self._for = "services"
            if not (yield from self._wait(FIND_S, lambda: self._words and self.still)):
                if again:  # something has opened, but not what was expected
                    yield from self._leave()
                    self.why = NO_ROW
                    return False
                self.why = 'the sign "Services" with Cross is not there: the vehicle is not close enough to a free pump'
                return False
            self._for = "list"
            yield Pads(press="A", hold=HOLD_S)
            if (yield from self._wait(HOLD_S + OPEN_S, listed)):
                break
        else:
            self.why = NO_ROW
            return False
        chosen = False
        for _ in range(MOST_ROWS):
            if self._chosen():
                break
            old = [b.text for b in self.screen.bars]
            yield Pads(press="DPAD_DOWN", hold=TAP_S)
            yield from self._wait(1.0, lambda old=old: [b.text for b in self.screen.bars] != old)
        for _ in range(2):
            self._for = "list"
            if not (yield from self._wait(1.0, self._chosen)):
                break
            chosen = True
            yield Pads(press="A", hold=TAP_S)
            self._for, self._place = "R2", None
            if (yield from self._wait(BEGIN_S, lambda: "RT" in self._signs)):
                return True
        self.why = '"Refuel" was not the marked row' if not chosen else "the R2 sign did not appear, so R2 was not pressed"
        yield from self._leave()
        return False

    def _row(self):
        return next((v for v in self.screen.bars + self.screen.lines if one_of(v, REFUEL)), None)

    def _chosen(self) -> bool:
        """Would Cross choose "Refuel" now, and nothing else that costs money?"""
        if self.screen.bars:
            return len(self.screen.bars) == 1 and one_of(self.screen.bars[0], REFUEL)  # with two it is not clear which one is marked
        return self._frame is not None and "A" in beside(self._frame, self.screen, REFUEL)

    def _leave(self) -> Steps:
        """Out of the list, only when the game says that Circle does that."""
        self._for = "list"
        yield from self._wait(0.5, lambda: False)
        if self._frame is not None and "B" in beside(self._frame, self.screen, LEAVE):
            yield Pads(press="B", hold=TAP_S)
            yield from self._wait(1.0, lambda: False)

    def _fill(self) -> Steps:
        """R2, as long as the sign is there and nothing moves."""
        end, sign_t = self.now + FILL_S, self.now
        still_t = self._still_t
        while self.now < end:
            if self._still_t > still_t:
                self.why = "the vehicle moved, so R2 was let go"
                return False
            there = "RT" in self._signs
            if there:
                sign_t = self.now
            if self.now - sign_t > SIGN_S:  # the game has ended it, perhaps too early
                break
            yield Pads(rt=1.0 if there and self.now - self._fresh_t < STALE_S else 0.0)  # else it may be the accelerator again
        self._for = ""
        yield Pads()
        return True
