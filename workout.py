"""Workouts in GTA VI: start the exercise, lift, and stop when the game's counter is full.

Tried by hand on a PS5 (December 2026). Triangle starts, and L2 and R2 together are one repetition: on the bench press
1.6 s down and 1.4 s of rest, with a kettlebell 0.9 and 0.9. The bench asks for the weight first (Cross); weights that
are locked show a padlock. A heart in the prompt means that the exercise does something for the body, a padlock that
it is over for now. "REPS 8/14" is the count and the goal; the goal is another one for each character. Not every
squeeze counts (nine gave eight), so the counter in the picture decides, not the number of squeezes.

What is not recognised is not pressed. Only the squeezing itself goes on without the counter, by time and with a limit.
How the prompts, the counter and the bar look and where they are is assumed: see here and in signs.py.
"""

from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import signs
from signs import SIZE, Pads, Seen, U

TIMES = {"bench_press": (1.6, 1.4), "kettlebell": (0.9, 0.9), "reps": (1.8, 1.4),
         "workout": (1.6, 1.4)}  # s down, s of rest
ACTIONS = ("bench_press", "kettlebell")  # "reps" goes on with an exercise that has begun; "workout" (goals.py) is
ASKS_WEIGHT = ("bench_press", "workout")  # whichever of the two it stands at

# ---- ASSUMPTIONS: not measured in the game ----
WORD = "REPS"  # stands right in front of the numbers, in one line with them, white
TEXT_H = (10, 48)  # height of its letters in a picture 1536 wide
STAMINA_AREA = (0.0, 0.0, 0.30, 0.16)  # the bar is somewhere here, lying flat, of one bright colour
BAR_W, BAR_H = 45, (3, 14)  # at least so wide, so high, in a picture 1024 wide
# ---- timing ----
NO_PICTURE_S = 3.0  # after Triangle: without a new picture for so long, it is given up
FIND_S = 2.0  # look for the prompt this long
MENU_S = 5.0  # ... for the weight or the counter after Triangle
READ_S = 1.0  # ... for the counter before the first repetition
LOOK_S = 0.15  # read the picture this often
AGAIN_S = 0.1  # a sign is there in two pictures at least so far apart
TAP_S = 0.12
LOST_S = 3.0  # the counter was there and is gone for so long: the exercise is over
# ---- limits ----
NO_COUNTER_REPS = 8  # without a counter: then the AI looks
MAX_REPS = 45
NO_GAIN = 3  # squeezes in a row that did not count: too tired, or it wants something else
TIRED, RESTED, REST_S = 0.15, 0.5, 20.0  # of the stamina bar; rest this long at most


# ------------------------------------------------------------------ the counter
_GLYPH = (14, 20)


def _norm(a: np.ndarray) -> np.ndarray:
    a = cv2.resize(a, _GLYPH, interpolation=cv2.INTER_AREA if a.shape[0] > _GLYPH[1] else cv2.INTER_LINEAR).astype(np.float32)
    a -= a.mean()
    return a / (float(np.linalg.norm(a)) or 1.0)


def _letters() -> dict[str, list[tuple[np.ndarray, float]]]:
    """Every character in a few fonts that need no file: its picture and how wide it is for its height."""
    out: dict[str, list] = {}
    for c in "0123456789/" + WORD:
        for font in (400, 600, 800, "pillow"):
            ink = np.zeros((120, 120), np.uint8)
            if font == "pillow":
                page = Image.fromarray(ink)
                ImageDraw.Draw(page).text((30, 10), c, fill=255, font=ImageFont.load_default(80), stroke_width=2)
                ink = np.array(page)
            else:
                cv2.putText(ink, c, (30, 90), 255, cv2.FontFace("sans"), 70, font)
            x, y, w, h = cv2.boundingRect(ink)
            out.setdefault(c, []).append((_norm(ink[y:y + h, x:x + w]), w / h))
    return out


_LETTERS = _letters()


def _holes(a: np.ndarray) -> int:
    """Closed holes in a character: they tell 6 from 5 and 8 from 3 in every font."""
    big = cv2.resize(cv2.copyMakeBorder(a, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=int(a.min())), None, fx=4, fy=4,
                     interpolation=cv2.INTER_CUBIC)
    low, high = np.percentile(big, (10, 95))
    stats = cv2.connectedComponentsWithStats((big < (low + high) / 2).astype(np.uint8), connectivity=4)[2][1:]
    inside = (stats[:, 0] > 0) & (stats[:, 1] > 0) & (stats[:, 0] + stats[:, 2] < big.shape[1])
    return int((inside & (stats[:, 4] > 0.008 * big.size)).sum())


HOLES = {"0": (1, 2), "4": (0, 1), "6": (1,), "8": (2,), "9": (1,)}  # none in the others; some fonts have a line through 0


def _likes(a: np.ndarray, chars: str, wide: float = 1.0) -> dict[str, float]:
    """How like each character it is. ``wide``: how wide this font is compared with the drawn ones."""
    n, w = _norm(a), a.shape[1] / a.shape[0] / wide
    return {c: max(float((n * t).sum()) - 0.3 * abs(float(np.log(w / tw))) for t, tw in _LETTERS[c]) for c in chars}


def _number(a: np.ndarray, wide: float) -> str:
    """The digit or slash in a small picture; "?" when it is not clear."""
    like, holes = _likes(a, "0123456789/", wide), _holes(a)
    for c in like:
        if holes not in HOLES.get(c, (0,)):
            like[c] -= 0.3
    first, second = sorted(like, key=like.__getitem__, reverse=True)[:2]
    return first if like[first] > 0.58 and like[first] - like[second] > 0.06 else "?"


def counter(f: np.ndarray) -> tuple[int, int] | None:
    """"REPS 8/14" -> (8, 14) in a picture that ``signs.fit`` has made. None when it is not there or not clear."""
    b, green, r = cv2.split(f)
    g = cv2.min(cv2.min(b, green), r)  # white letters; NumPy's min(2) takes ten times as long
    g[int(signs.MINIMAP[1] * SIZE[1]):, :int(signs.MINIMAP[2] * SIZE[0])] = 0
    for level in (200, 165, 135):  # thin letters are less bright
        stats = cv2.connectedComponentsWithStats((g >= level).astype(np.uint8), connectivity=8)[2][1:]
        stats = stats[(stats[:, 3] >= TEXT_H[0]) & (stats[:, 3] <= TEXT_H[1]) & (stats[:, 2] <= 1.3 * stats[:, 3])
                      & (stats[:, 4] > 0.15 * stats[:, 2] * stats[:, 3])]
        if not len(WORD) + 3 <= len(stats) <= 600:
            continue
        boxes = sorted(stats[:, :4].tolist())
        for i in range(len(boxes)):
            line = _line(boxes, i)
            wide = _word(g, line) if len(line) >= len(WORD) + 3 else None
            read = None if wide is None else _numbers(g, line[len(WORD):], wide)
            if read is not None:
                return read
    return None


def _line(boxes: list, i: int) -> list:
    """The boxes that follow box ``i`` in one line of text."""
    line, (_, y, _, h) = [boxes[i]], boxes[i]
    for b in boxes[i + 1:]:
        last = line[-1]
        gap = b[0] - last[0] - last[2]
        if gap > 1.2 * h:
            break
        if abs(b[1] + b[3] / 2 - y - h / 2) < 0.25 * h and 0.75 * h < b[3] < 1.45 * h and gap > -0.2 * h:
            line.append(b)
    return line


def _word(g: np.ndarray, boxes: list) -> float | None:
    """How wide the font is if these boxes are "REPS", else None."""
    wide = []
    for (x, y, w, h), want in zip(boxes, WORD):
        a = g[y:y + h, x:x + w]
        n = _norm(a)
        if max(float((n * t).sum()) for t, _ in _LETTERS[want]) < 0.6:
            return None
        wide.append(w / h / float(np.median([tw for _, tw in _LETTERS[want]])))
    k = float(np.median(wide))
    for (x, y, w, h), want in zip(boxes, WORD):
        like = _likes(g[y:y + h, x:x + w], WORD, k)
        if max(like, key=like.__getitem__) != want:
            return None
    return k


def _numbers(g: np.ndarray, boxes: list, wide: float) -> tuple[int, int] | None:
    text, last = "", None
    for x, y, w, h in boxes:
        if last is not None and x - last > 0.6 * h:
            break  # something else further on
        text += _number(g[y:y + h, x:x + w], wide)
        last = x + w
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})", text)
    if m is None:
        return None
    count, goal = int(m[1]), int(m[2])
    return (count, goal) if 0 < goal <= MAX_REPS and count <= goal else None


class Count:
    """The counter over time: one wrong reading must not end the exercise or drive it on."""

    def __init__(self) -> None:
        self.at: tuple[int, int] | None = None
        self.seen_t = float("-inf")
        self._last: tuple[int, int] | None = None

    def add(self, read: tuple[int, int] | None, now: float, squeezes: int) -> None:
        """``squeezes``: since the count was last confirmed; it cannot have gone up by more."""
        twice, self._last = read is not None and read == self._last, read
        if not twice or self.at is not None and (
                read[1] != self.at[1] or not self.at[0] <= read[0] <= self.at[0] + squeezes + 1):
            return
        self.at, self.seen_t = read, now


# ------------------------------------------------------------------ the stamina bar
class Stamina:
    """How full the bar at the top left is, compared with the fullest it has been. Of several bars there the emptiest
    counts. None: no bar was recognised."""

    def __init__(self) -> None:
        self._bars: list[list] = []  # x, y in the area, the longest so far, how full it was last

    def update(self, frame: np.ndarray) -> float | None:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = STAMINA_AREA
        part = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        part = cv2.resize(part, (round((x1 - x0) * 1024), round((y1 - y0) * 576)), interpolation=cv2.INTER_AREA).astype(np.int16)
        if not self._bars:
            self._bars = self._find(part)
        shares = []
        for bar in self._bars:
            x, y, longest, last = bar
            n = self._length(part[y], x)
            if n:
                bar[2] = max(longest, n)
                bar[3] = n / bar[2]
            elif last > 0.35:
                continue  # it was long just before: something hides it
            else:
                bar[3] = 0.0  # empty
            shares.append(bar[3])
        return min(shares, default=None)

    @staticmethod
    def _length(row: np.ndarray, x: int) -> int:
        """How far the colour at x goes on to the right."""
        if int(row[x + 1].max()) < 110:
            return 0
        same = np.abs(row[x:] - row[x + 1]).max(1) < 32
        return int(len(same) if same.all() else np.argmin(same))

    @classmethod
    def _find(cls, part: np.ndarray) -> list[list]:
        bright = part.max(2) > 110
        flat = np.abs(np.diff(part, axis=1, prepend=part[:, :1])).max(2) < 14
        ok = (bright & flat).astype(np.uint8)
        out = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(ok, connectivity=4)[2][1:].tolist():
            if w >= BAR_W and BAR_H[0] <= h <= BAR_H[1] and area > 0.85 * w * h and x > 1:
                out.append([x + 1, y + h // 2, w - 1, 1.0])
        return out[:4]


# ------------------------------------------------------------------ the exercise
class Workout:
    """One exercise. Call ``update`` with every picture; ``done`` tells when it is over, ``ok`` whether the goal was
    reached, ``why`` what happened."""

    name = "Workout"

    def __init__(self, what: str, now: float, seconds: float = 15.0) -> None:
        self.what = what
        self.done = self.ok = False
        self.why = ""
        self.log: list[str] = []
        self._down, self._rest = TIMES[what]
        # "reps" without a counter does what it always did: as many as fit into the time the AI gave it.
        self._limit = max(1, round(seconds / (self._down + self._rest))) if what == "reps" else NO_COUNTER_REPS
        self._step = self._lift if what == "reps" else self._start
        self._t = now
        self._look_t = self._gone_t = float("-inf")
        self._first: tuple[str, float] | None = None  # a sign, and since when it has been there
        self._weight = False  # the weight was confirmed
        self._best: dict[str, float] = {}
        self._count, self._stamina = Count(), Stamina()
        self.numbers: dict[str, float] = {}  # for the report
        self._full: float | None = None
        self._watch_bar = True
        self.squeezes = self._uncounted = 0
        self._squeeze_t: float | None = None  # when the last one began
        self._resting: float | None = None

    def update(self, frame: np.ndarray, now: float, fresh: bool = True) -> Pads:
        """``fresh``: this picture has not been here before. Old ones are not read."""
        if self.done:
            return Pads()
        f = None
        if fresh and now - self._look_t >= LOOK_S:
            self._look_t = now
            f = signs.fit(frame)
            before = self._count.at
            self._count.add(counter(f), now, self._uncounted)
            if self._count.at != before:
                self._uncounted = 0
        return self._step(f, now)

    # -- helpers
    def _go(self, step, now: float) -> None:
        self._step, self._t, self._first, self._best = step, now, None, {}

    def _end(self, ok: bool, why: str) -> Pads:
        self.done, self.ok, self.why = True, ok, why
        self.numbers["repetitions"] = self._count.at[0] if self._count.at is not None else 0
        return Pads()

    def _prompt(self, f: np.ndarray, button: str) -> Seen:
        """The button's sign, and the heart or padlock beside it."""
        seen = signs.look(f)
        if button in seen:
            near = signs.beside(f, seen.at[button])
            seen.at.update(near.at)
            seen.best.update(near.best)
        for n, v in seen.best.items():
            self._best[n] = max(self._best.get(n, 0.0), v)
        return seen

    def _twice(self, sign: str, now: float) -> bool:
        if not sign or self._first is None or self._first[0] != sign:
            self._first = (sign, now) if sign else None
            return False
        return now - self._first[1] >= AGAIN_S

    def _near(self, *names: str) -> str:
        return "best likeness " + Seen(best=self._best).text(*names).replace(" not seen", "")

    # -- until it begins
    def _start(self, f: np.ndarray | None, now: float) -> Pads:
        if self._count.at is not None:
            self._go(self._lift, now)  # it has begun already
            return Pads()
        if f is not None:
            seen = self._prompt(f, "Y")
            sign = "" if "Y" not in seen else "lock" if "lock" in seen else "heart" if "heart" in seen else ""
            if self._twice(sign, now):
                if sign == "lock":
                    return self._end(False, "there is a padlock on this exercise: it is over for now, do another one")
                self.log.append("Workout: Triangle with a heart - starting.")
                self._go(self._begin, now)
                return Pads(press="Y", hold=TAP_S)
        if now - self._t > FIND_S:
            return self._end(False, "no Triangle prompt with a heart was recognised, so nothing was pressed "
                             f"({self._near('Y', 'heart', 'lock')}). If you see one, press Y with interact yourself, and "
                             "then use reps")
        return Pads()

    def _begin(self, f: np.ndarray | None, now: float) -> Pads:
        """After Triangle: the bench asks for the weight, then the counter comes."""
        if self._count.at is not None:
            self._go(self._lift, now)
            return Pads()
        if f is None and now - max(self._t, self._look_t) > NO_PICTURE_S:
            return self._end(False, "no new picture came after the exercise was started")
        if f is None or now - self._t < 0.5:  # the picture is late: the old prompt may still be there
            return Pads()
        seen = self._prompt(f, "A")
        if self.what in ASKS_WEIGHT and not self._weight and "A" in seen:
            if self._twice("lock" if "lock" in seen else "A", now):
                if "lock" in seen:
                    return self._end(False, "the chosen weight has a padlock: choose another one with the D-pad, confirm it "
                                     "with A, and then use reps")
                self.log.append("Workout: Cross - taking the weight.")
                self._weight = True
                self._go(self._begin, now)
                return Pads(press="A", hold=TAP_S)
            return Pads()
        if now - self._t <= MENU_S:
            return Pads()
        if self.what in ASKS_WEIGHT and not self._weight:
            return self._end(False, "neither the question for the weight nor the counter was recognised, so nothing more was "
                             f"pressed ({self._near('A')}). If the weights are shown, confirm one with A, and then use reps")
        if "A" in seen and self._weight:
            return self._end(False, "the game still asks for the weight: this one may be locked, choose another one")
        if "Y" in signs.look(f):
            return self._end(False, "the Triangle prompt is still there: the exercise did not begin")
        self._go(self._lift, now)
        return Pads()

    # -- lifting
    def _lift(self, f: np.ndarray | None, now: float) -> Pads:
        at = self._count.at
        if f is not None and self._watch_bar:
            self._full = self._stamina.update(f)
        if at is not None and at[0] >= at[1]:
            return self._end(True, f"the counter is full: {at[0]}/{at[1]} after {self.squeezes} squeezes")
        if self._squeeze_t is not None:
            t = now - self._squeeze_t
            if t < self._down:
                return Pads(lt=1.0, rt=1.0)
            if t < self._down + self._rest:
                return Pads()
        return self._next(at, now)

    def _next(self, at: tuple[int, int] | None, now: float) -> Pads:
        """One more squeeze?"""
        if at is None:
            if now - self._t < READ_S and not self.squeezes:
                return Pads()
            if self.squeezes >= self._limit:
                return self._end(False, f"{self.squeezes} squeezes, but the counter could not be read: look how far it is, "
                                 "and use reps for the rest")
        else:
            if now - self._count.seen_t > LOST_S:
                over = at[0] >= at[1] - 1
                return self._end(over, f"the counter went away at {at[0]}/{at[1]}: " + (
                    "that was probably the last one" if over else "look why; the exercise may be over for now"))
            if now - self._count.seen_t > 2 * self._rest:
                return Pads()  # only on what the counter says now
            if self._uncounted >= NO_GAIN:
                return self._end(False, f"the last {NO_GAIN} squeezes did not count, it stays at {at[0]}/{at[1]}: the "
                                 "character may be too tired")
            if self.squeezes >= MAX_REPS:
                return self._end(False, f"{self.squeezes} squeezes and still {at[0]}/{at[1]}")
        if self._full is not None and (self._full < TIRED or self._resting is not None and self._full < RESTED):
            if self._resting is None:
                self._resting = now
                self.log.append("Workout: the stamina bar is nearly empty - resting.")
            if now - self._resting <= REST_S:
                return Pads()
            self.log.append("Workout: the bar does not fill up, so it may be something else - going on without it.")
            self._watch_bar, self._full = False, None
        self._resting = None
        self.squeezes += 1
        self._uncounted += 1
        self._squeeze_t = now
        return Pads(lt=1.0, rt=1.0)
