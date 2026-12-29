"""Reads the PS5's trophy list from a picture: name, progress in per cent, earned or not. No AI, nothing to pay.

Compared with 14 real pictures of a PS5's list (December 2026, 1024 x 576, English); those stay private, the tests draw
their own. What is not sure is None, "I don't know": a wrong number is worse than none.

 - Earned: the square at the left shows a picture AND a date stands at the right. Not earned: it is plain grey with a
   lock AND there is no date. When the two do not agree: None.
 - Progress: only the number in the grey square. "0.1% of players earned" below the name is never looked at.
 - Hidden trophies have no line with the kind of cup. They are only counted: no name is kept or shown.
 - Names are read letter by letter with drawn letters, so some are wrong ("Stirk Fiddler"). ``sure`` is only set when the
   name fits one that is already known; all others are for the player to check.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import cv2
import numpy as np

import menutext
from fitness import _digit as read_digit
from progress import ProgressStore

WIDE = 1024  # all places below are for a picture this wide; it is read in its own size
RATIO = (1.70, 1.86)  # the PS5's picture is 16:9
TOP, BOTTOM = 135, 566  # names above are cut off by the head of the list, below there is no room for the next line
NAME_X, NAME_END, NAME_START = 186, 470, (189, 197)  # the column with the names, and where their first letter begins
CAP = (8, 18)  # height of a line with a name, with and without g, p, y
STEP = 101.6  # from one row to the next
CUP, PLAYERS = (19, 37), (41, 54)  # below the top of the name: "Bronze", "Rare | 21.5% of players earned"
SQUARE = (114, 172, -1, 48)  # inside the square with picture or lock: x, x, y, y below the top of the name
NUMBER = (136, 174, 15, 35)  # where "75%" stands in it
SIGN = 158.5  # the per cent sign begins right of this, all digits end left of it
DATE = (470, 586)
INK, FAINT, WHITE = 65, 32, 120  # brighter than their background (darkest channel): text, thin grey text, a name
FLAT, BUSY = 0.70, 0.45  # part of the square in one colour: at least for a lock, at most for a picture
FITS, BETTER = 0.74, 0.08  # how well a name fits a known one, and how much better than the next


@dataclass
class Trophy:
    name: str | None = None  # as read; None when hidden or not readable
    sure: bool = False  # the name is one that was known before
    percent: int | None = None  # None: there is no number, or it is not sure
    earned: bool | None = None  # None: not sure
    hidden: bool = False
    y: int = 0  # top of the name in the picture
    picture: np.ndarray | None = field(default=None, repr=False, compare=False)  # the name as it stands there


def read(frame: np.ndarray, known: Iterable[str] = ()) -> list[Trophy]:
    """All rows that can be seen completely enough. Empty when this is not a trophy list."""
    if frame is None or frame.ndim != 3 or frame.shape[1] < 640 or not RATIO[0] < frame.shape[1] / frame.shape[0] < RATIO[1]:
        return []
    k = frame.shape[1] / WIDE
    small = cv2.resize(frame, (WIDE, round(frame.shape[0] / k)), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_CUBIC)
    names = list(known)
    rows = [(top, end) for top, end in _lines(small)]
    rows = [r for r in rows if any(r is not o and _on_grid(r[0] - o[0]) for o in rows)]
    found = [t for t in (_row(frame, small, k, top, end, names) for top, end in rows) if t is not None]
    return found if len(found) >= 2 else []


def _on_grid(apart: float) -> bool:
    n = round(apart / STEP)
    return n != 0 and abs(apart - n * STEP) < 3


def _lines(small: np.ndarray) -> list[tuple[int, int]]:
    """Top and end of every line that may be a name: bright, at the left edge of its column, "players earned" below it."""
    ink = small.min(2)
    column = _above(ink[:, NAME_X:NAME_END], axis=1)
    on = (column > INK).sum(1) > 1
    out, start = [], None
    for y in range(len(on) + 1):
        if y < len(on) and on[y]:
            start = y if start is None else start
        elif start is not None:
            part = column[start:y]
            first = np.flatnonzero((part > INK).any(0))[0] + NAME_X
            below = ink[start + PLAYERS[0]:start + PLAYERS[1], 205:300]
            if (start >= TOP and y <= BOTTOM and CAP[0] <= y - start <= CAP[1] and part.max() > WHITE
                    and NAME_START[0] <= first <= NAME_START[1] and _covered(below) > 0.15):
                out.append((start, y))
            start = None
    return out


def _above(ink: np.ndarray, axis: int | None = None) -> np.ndarray:
    """How much brighter than its background each pixel is."""
    return ink.astype(np.float32) - np.median(ink, axis=axis, keepdims=True)


def _covered(ink: np.ndarray) -> float:
    """Which part of the width has writing in it, however faint."""
    return float((_above(ink) > FAINT).any(0).mean()) if len(ink) > 2 else 0.0


def _row(frame: np.ndarray, small: np.ndarray, k: float, top: int, end: int, known: list[str]) -> Trophy | None:
    x0, x1, y0, y1 = SQUARE
    square = small[top + y0:top + y1, x0:x1]
    middle = np.median(square.reshape(-1, 3), axis=0)
    flat = float((np.abs(square.astype(np.float32) - middle).max(2) < 14).mean())
    white = float((square.min(2) > 200).mean())
    grey = flat > FLAT and np.ptp(middle) < 40 and middle.max() < 130 and 0.01 < white < 0.25
    date = _covered(small[max(0, top - 2):top + 14, DATE[0]:DATE[1]].min(2))
    t = Trophy(y=round(top * k))
    if grey and date < 0.02:
        t.earned = False
        t.percent = _percent(frame, k, top)
    elif flat < BUSY and date > 0.25:
        t.earned = True
    cup = _covered(small[top + CUP[0]:top + CUP[1], 205:300].min(2))
    if t.earned is False and t.percent is None and cup < 0.04:
        t.hidden = True
        return t
    t.picture = frame[round((top - 4) * k):round((end + 4) * k), round(NAME_X * k):round(NAME_END * k)].copy()
    line = menutext.read(t.picture.min(2))
    if line is not None and line.sure > 0.5:
        t.name = tidy(line.text)
        match = known_name(t.name, known)
        if match:
            t.name, t.sure = match, True
    return t


def _percent(frame: np.ndarray, k: float, top: int) -> int | None:
    x0, x1, y0, y1 = NUMBER
    part = frame[round((top + y0) * k):round((top + y1) * k), round(x0 * k):round(x1 * k)].min(2)
    zoom = 4 / k
    part = cv2.resize(part, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA)
    low, high = float(np.median(part)), float(part.max())
    if high - low < 80:
        return None
    said = {_number(part, low, low + level * (high - low), (SIGN - x0) * 4) for level in (0.5, 0.62, 0.74)} - {None}
    return said.pop() if len(said) == 1 else None


def _number(part: np.ndarray, low: float, level: float, edge: float) -> int | None:
    """One or two digits and a per cent sign, each on its own at this level of brightness."""
    stats = cv2.connectedComponentsWithStats((part > level).astype(np.uint8), connectivity=8)[2][1:]
    boxes = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, n in stats if n > 12)
    sign = [b for b in boxes if b[0] + b[2] / 2 > edge]
    digits = [b for b in boxes if b[0] + b[2] / 2 <= edge]
    if not sign or not 1 <= len(digits) <= 2:
        return None
    # A wider sign has swallowed the digit before it: "10%" must not become 1.
    left, right = min(b[0] for b in sign), max(b[0] + b[2] for b in sign)
    tall = max(b[1] + b[3] for b in sign) - min(b[1] for b in sign)
    if not 0.7 * tall < right - left < 1.35 * tall or left - (digits[-1][0] + digits[-1][2]) > 0.5 * tall:
        return None
    if len(digits) == 2 and digits[1][0] - digits[0][0] - digits[0][2] > 0.5 * tall:
        return None
    text = ""
    for x, y, w, h in digits:
        if x < 2 or not 0.8 * tall < h < 1.25 * tall or w > 1.05 * h:  # cut off, a part, or two that touch
            return None
        d = read_digit(part[y:y + h, x:x + w].astype(np.float32) - low)
        if d is None:
            return None
        text += str(d)
    return None if len(text) == 2 and text[0] == "0" else int(text)


def tidy(text: str) -> str:
    """The commonest mistakes of the letter reader that need no dictionary: "RetaiI", "PIay", "GO"."""
    text = re.sub(r"(?<=[a-z])I|I(?=[a-z])(?<=[A-Za-z]I)", "l", text)
    text = re.sub(r"(?<=[a-z])[O0](?=[a-z]|\b)", "o", text)
    return re.sub(r"\s+", " ", text).strip()


def known_name(text: str, known: Iterable[str]) -> str | None:
    """The one known name this can only be. None when none fits, or two fit about as well."""
    ranked = sorted(((menutext.fits(text, n), n) for n in dict.fromkeys(known)), reverse=True)
    if not ranked or ranked[0][0] < FITS or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < BETTER
                                             and not ranked[0][0] == 1 > ranked[1][0]):
        return None
    return ranked[0][1]


def _same(a: str, b: str) -> bool:
    """The same trophy, read twice? "Part 1" and "Part 2" are not."""
    return re.findall(r"\d+", a) == re.findall(r"\d+", b) and menutext.fits(a, b) > 0.9


def merge(so_far: list[Trophy], new: list[Trophy]) -> list[Trophy]:
    """Adds the rows of the next picture (the list is scrolled). A row that was there already only fills in what was
    unknown; if two pictures say different things about it, that becomes unknown. Hidden rows look all the same and
    are not added up."""
    out = list(so_far)
    for t in new:
        if t.hidden or t.name is None:
            continue
        old = next((o for o in out if _same(o.name, t.name)), None)
        if old is None:
            out.append(t)
            continue
        for what in ("percent", "earned"):
            a, b = getattr(old, what), getattr(t, what)
            setattr(old, what, b if a is None else a if b is None or a == b else None)
        if t.sure and not old.sure:
            old.name, old.sure = t.name, True
    return out


def record(store: ProgressStore, trophies: Iterable[Trophy]) -> int:
    """Put what is certain into the records; returns how many changed. Never takes back a trophy that is recorded as
    earned: they cannot be lost."""
    changed = 0
    for t in trophies:
        if t.hidden or not t.sure or not t.name or t.earned is None:
            continue
        old = store.get(t.name)
        if old is not None and old.done:
            continue
        if t.earned:
            store.mark(t.name, "unlocked", how="already", kind="trophy")
        else:
            note = "" if t.percent is None else f"{t.percent}%"
            if old is not None and old.kind == "trophy" and (old.note == note or not note):
                continue
            store.mark(t.name, "pending", how="already", kind="trophy", note=note)
        changed += 1
    return changed
