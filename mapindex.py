"""Sets a destination with the map's Index (GTA VI): the nearest gym, gas station or food place, or a place by name.

The Index is the list on the left of the map: nine groups, in each the kinds of places, in each kind the places that the
character has discovered. The chosen one stands in the middle of the map with its distance below it. Where things are on
this screen was measured in pictures of the map; how the D-pad moves in it was only read in guides. So nothing here
counts on a button having worked: every press is checked in the next pictures, and when the screen does not show what it
should, the map is closed again and ``why`` says what was missing. Cross is only pressed while "SET DESTINATION" stands
beside it, and Circle only while the map is seen.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass

import cv2
import numpy as np

import menutext
from capture import DETAIL, middle_16_9
from capture import part as _cut
from menutext import fits
from signs import Pads

# ---- where things are, as fractions of the picture ----
GROUP_X, GROUP_Y, GROUP_STEP = 0.029, 0.1307, 0.0519  # the nine signs on the left edge
PANEL = 0.283  # the open Index ends here
TITLE = (0.010, 0.028, 0.275, 0.084)
BAR_X = (0.0535, 0.0585)  # the white bar of the chosen row, left of its sign
TEXT_X = (0.079, 0.266)
ROW_H = 0.0593
LABEL_X, LABEL_Y, LABEL_STEP, LABEL_H = (0.83, 0.9615), 0.7672, 0.0481, 0.0355  # the buttons at the bottom right
DIGIT = 0.0145  # height of a digit of the distance, which stands in capture.DETAIL
GROUPS = ("PERSONAL", "STORY", "ROBBERIES", "ACTIVITIES", "EXPLORATION", "VEHICLES", "WEAPONS", "STYLE", "FOOD")
# kind (places.py) -> group, and what its rows in that group may be called
KINDS: dict[str, tuple[int, tuple[str, ...]]] = {
    "gym": (3, ("Gyms",)),
    "gas": (5, ("Gas Stations",)),
    "food": (8, ("Fast Food", "Cafes & Takeout", "Street Food")),
    "modshop": (5, ("Mod Shops",)),
    "paynspray": (5, ("Pay 'n' Sprays",)),
    "carwash": (5, ("Car Washes",)),
}
# ---- how sure ----
UNREAD = 0.1  # so many of the distances may be unreadable, as white letters on a white road are; the log says it
LABEL, NAME, CLEARER = 0.66, 0.78, 0.06  # likeness with the expected text; and so much more than with any other
# ---- limits ----
MAX_S = 150.0
OPEN_S, CHANGE_S, SET_S = 6.0, 1.2, 3.0  # for the map to open, a press to show, the destination to be set
SETTLE_S = 1.6  # for the map to get to the chosen place, with its distance
MAX_ROWS = 80
TAP_S = 0.1


@dataclass(frozen=True)
class Find:
    """What to look for: the nearest place of a kind, or the one with this name."""
    kind: str
    name: str = ""


@dataclass
class Screen:
    """What the map screen shows."""
    open: bool  # the Index is open; Circle closes it before the map
    group: int | None
    title: str
    row: str  # the chosen row
    row_y: float
    cross: str  # "set", "remove" or "" when Cross does nothing now
    rows: np.ndarray  # where bright letters are in the list, coarsely: several places can have the same name

    def same(self, other: Screen) -> bool:
        """The same row is chosen, as far as can be told."""
        return (self.open == other.open and self.group == other.group and abs(self.row_y - other.row_y) < ROW_H / 3
                and (fits(self.row, other.row) > 0.85 or not self.row and not other.row)
                and float(np.abs(self.rows - other.rows).mean()) < 0.012)


def _text(f: np.ndarray, *where: float, dark: bool = False) -> str:
    line = menutext.read(cv2.cvtColor(_cut(f, *where), cv2.COLOR_BGR2GRAY), dark) if _cut(f, *where).size else None
    return line.text if line is not None else ""


def _label(f: np.ndarray, i: int) -> str:
    y = LABEL_Y + i * LABEL_STEP
    return _text(f, LABEL_X[0], y - LABEL_H / 2, LABEL_X[1], y + LABEL_H / 2)


def look(frame: np.ndarray) -> Screen | None:
    """What the map shows, or None when this is not the map."""
    f = middle_16_9(frame)
    if fits(_label(f, 0), "RECENTER") < NAME:
        return None
    last = _label(f, 4)
    close, leave = fits(last, "CLOSE MENU"), fits(last, "EXIT")
    if max(close, leave) < LABEL or abs(close - leave) < CLEARER:
        return None
    is_open = close > leave
    cross = _label(f, 3)
    as_set, as_remove = fits(cross, "SET DESTINATION"), fits(cross, "REMOVE DESTINATION")
    does = "" if max(as_set, as_remove) < LABEL or abs(as_set - as_remove) < CLEARER else "set" if as_set > as_remove else "remove"
    y = _bar(f) if is_open else None
    row = _text(f, TEXT_X[0], y - 0.021, TEXT_X[1], y + 0.021, dark=True) if y is not None else ""
    bright = (_cut(f, TEXT_X[0], 0.1, TEXT_X[1], 0.98).min(2) > 165).astype(np.float32)
    rows = cv2.resize(bright, (24, 90), interpolation=cv2.INTER_AREA) if is_open else np.zeros((90, 24), np.float32)
    return Screen(is_open, _group(f), _text(f, *TITLE) if is_open else "", row, y or 0.0, does, rows)


def _group(f: np.ndarray) -> int | None:
    """Which of the nine signs has the lighter box behind it."""
    gray = []
    for i in range(len(GROUPS)):
        y = GROUP_Y + i * GROUP_STEP
        spots = [_cut(f, x, y + dy, x + 0.0025, y + dy + 0.006) for x in (GROUP_X - 0.0115, GROUP_X + 0.0085) for dy in (0.012, -0.005)]
        gray.append(float(np.median([s.min(2).mean() for s in spots if s.size] or [0])))
    first, second = np.argsort(gray)[::-1][:2]
    return int(first) if gray[first] - gray[second] > 18 else None


def _bar(f: np.ndarray) -> float | None:
    """The middle of the white bar, or None."""
    h = f.shape[0]
    strip = _cut(f, BAR_X[0], 0.1, BAR_X[1], 1.0).min(2).mean(1) > 165
    edges = np.flatnonzero(np.diff(np.concatenate([[0], strip.astype(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if 0.75 * ROW_H * h < b - a < 1.2 * ROW_H * h:
            return float(0.1 + (a + b) / 2 / h)
    return None


Far = tuple[float, float]  # metres at least and at most


def _sign(frame: np.ndarray) -> np.ndarray:
    """Where the distance stands, as sharp as there is."""
    detail = getattr(frame, "detail", None)
    return _cut(middle_16_9(frame), *DETAIL) if detail is None else detail


def how_far(frame: np.ndarray) -> Far | None:
    """How far the chosen place is."""
    sign = _sign(frame)
    read = menutext.distance(sign, DIGIT * sign.shape[0] / (DETAIL[3] - DETAIL[1]))
    return read[:2] if read is not None else None


Steps = Generator[str, None, bool]


class Finder:
    """A small state machine like the ones in workout.py: ``update`` says what to press."""

    name = "Destination"
    offer = True  # the map has a Square sign of its own, which is no struggle
    still_s = 5.0  # an open map hardly moves, so the picture may stand still for so long

    def __init__(self, find: Find, now: float, map_button: str = "BACK", names: tuple[str, ...] = ()) -> None:
        self.find, self.map_button = find, map_button
        self.names = names  # all names of this kind, so that one is not taken for another
        self.done, self.ok, self.why = False, False, ""
        self.log: list[str] = []
        self.now = self._began = now
        self.screen: Screen | None = None
        self._frame: np.ndarray | None = None
        self._pressed_t, self._seen_t = float("-inf"), now
        self._opened = False
        self._sign: tuple[np.ndarray, Far | None] | None = None
        self._run = self._steps()

    def update(self, frame: np.ndarray, now: float, fresh: bool = True) -> Pads:
        self.now = now
        if self.done:
            return Pads()
        if fresh or self._frame is None:
            self._frame, self.screen = frame, look(frame)
            if self.screen is not None:
                self._opened, self._seen_t = True, now
        try:
            press = next(self._run)
        except StopIteration as end:
            self.done, self.ok = True, bool(end.value)
            return Pads()
        if press:
            self._pressed_t = now
        return Pads(press=press, hold=TAP_S)

    # -- helpers for the steps
    def _wait(self, seconds: float, until) -> Steps:
        """Until ``until()`` is true in two pictures in a row; False when the time is over."""
        end, before = self.now + seconds, False
        while self.now < end:
            yield ""
            is_so = bool(until())
            if is_so and before:
                return True
            before = is_so
        return False

    def _press(self, button: str, until, seconds: float = CHANGE_S) -> Steps:
        """Press it while the map is seen, then wait for what it should do."""
        if self.screen is None and not (yield from self._wait(1.0, lambda: self.screen is not None)):
            return False
        yield button
        return (yield from self._wait(seconds, until))

    def _surely(self, button: str, until, seconds: float = CHANGE_S) -> Steps:
        """The same; once more when nothing has changed at all, as a press can get lost. Not for Cross, which would undo it."""
        old = self.screen
        if (yield from self._press(button, until, seconds)):
            return True
        if old is None or self.screen is None or not self.screen.same(old):
            return False
        return (yield from self._press(button, until, seconds))

    def _moves(self, button: str) -> Steps:
        """Press a direction -> did another row become the chosen one?"""
        old = self.screen
        return (yield from self._press(button, lambda: self.screen is not None and old is not None and not self.screen.same(old)
                                       and (self.screen.row or not self.screen.open)))

    def _late(self) -> bool:
        return self.now - self._began > MAX_S

    # -- the way through the map
    def _steps(self) -> Steps:
        found = yield from self._set()
        closed = yield from self._close()
        if found and not closed:
            self.why = "the destination is set, but the map did not close"
        return found and closed

    def _set(self) -> Steps:
        if self.screen is None:
            yield self.map_button
            if not (yield from self._wait(OPEN_S, lambda: self.screen is not None)):
                self.why = "the map was not recognised, it may still be open"
                return False
        if self.screen is not None and self.screen.open and not (
                yield from self._surely("B", lambda: self.screen is not None and not self.screen.open)):
            self.why = "the Index of the map did not close"
            return False
        group, rows = KINDS[self.find.kind]
        if not (yield from self._to_group(group)):
            return False
        found: list[tuple[Far | None, str, str]] = []  # how far, the place's row, the row of its kind
        seen = 0
        listed = yield from self._rows_named(rows)
        if listed is None:
            return False
        for row in listed:
            if not (yield from self._to_row(row)) or not (yield from self._into()):
                self.why = self.why or f'the list "{row}" did not open'
                return False
            places = yield from self._places()
            seen += len(places)
            if self.find.name:
                places = [p for p in places if self._is_it(p[0])]
            found += [(far, name, row) for name, far in places]
            if self._late():
                self.why = "it took too long"
                return False
            if not (yield from self._back(group)):
                self.why = "it did not get back out of the list"
                return False
        what = f'"{self.find.name}"' if self.find.name else "any"
        read = [p for p in found if p[0] is not None]
        if not read and not (found and self.find.name):
            self.why = f"the map lists {seen} places there, but not {what}: it may not be discovered yet" if self.find.name \
                else f"the distances could not be read ({seen} places)" if seen else "no such place is discovered yet"
            return False
        best = min(read, key=lambda p: p[0][1]) if read else found[0]
        unread = sum(p is not best and (p[0] is None or p[0][0] < best[0][1]) for p in found) if read else 0
        if not self.find.name and unread > seen * UNREAD:  # any of these may be nearer
            self.why = f"the distance of {unread} of {seen} places could not be read, so the nearest is not known"
            return False
        self.log.append(f"Map: {seen} places, {'found' if self.find.name else 'the nearest is'} \"{best[1]}\""
                        + (f", {best[0][1]:.0f} m away" if best[0] and best[0][1] < float("inf") else "")
                        + (f" ({unread} could not be read: it may be nearer)" if unread else "") + ".")
        if not (yield from self._to_row(best[2])) or not (yield from self._into()) or not (yield from self._choose(best)):
            self.why = self.why or "the place was not found in the list again"
            return False
        return (yield from self._mark())

    def _to_group(self, group: int) -> Steps:
        """To one of the nine signs. Guides differ in whether the Index has to be open for that."""
        for first in ("", "RIGHT", "LEFT"):
            if first:
                yield from self._press("DPAD_" + first, lambda: False, 0.6)
            for _ in range(len(GROUPS)):
                now = self.screen.group if self.screen is not None else None
                if now is None and not (yield from self._wait(1.0, lambda: self.screen is not None and self.screen.group is not None)):
                    self.why = "the chosen group of the Index was not recognised"
                    return False
                now = self.screen.group if self.screen is not None else now
                if now == group:
                    break
                step = 1 if group > now else -1
                if not (yield from self._surely("DPAD_DOWN" if step > 0 else "DPAD_UP", lambda now=now, step=step: self.screen is not None
                                               and self.screen.group == now + step)):
                    break
            if self.screen is not None and self.screen.group == group:
                opened = lambda: self.screen is not None and self.screen.open and self.screen.row != ""  # noqa: E731
                if opened() or (yield from self._surely("DPAD_RIGHT", opened, 2.0)):
                    if fits(self.screen.title, GROUPS[group]) >= NAME:
                        return True
                    self.why = f'the Index shows "{self.screen.title}" instead of "{GROUPS[group]}"'
                    return False
                self.why = f'the group "{GROUPS[group]}" did not open'
                return False
        self.why = "the Index does not go from one group to the next"
        return False

    def _walk(self, on_row) -> Steps:
        """Through the whole list until ``on_row()`` says True. -> did it? It normally begins at the top, so it goes down;
        and up as well when there is something above."""
        if (yield from on_row()):
            return True
        first = self.screen
        above = yield from self._moves("DPAD_UP")
        if above and not (yield from self._moves("DPAD_DOWN")):
            return False
        for button in ("DPAD_DOWN", "DPAD_UP") if above else ("DPAD_DOWN",):
            for _ in range(MAX_ROWS):
                # A press can get lost, so the list only ends here when a second one does nothing either.
                if self._late() or not ((yield from self._moves(button)) or (yield from self._moves(button))):
                    break
                if first is not None and self.screen is not None and self.screen.same(first) and button == "DPAD_DOWN":
                    return False  # once round
                if (yield from on_row()):
                    return True
        return False

    def _rows_named(self, rows: tuple[str, ...]) -> Steps:
        """Which of these rows the group has."""
        there: list[str] = []

        def on_row() -> Steps:
            row = self._which(rows)
            if row and row not in there:
                there.append(row)
            return len(there) == len(rows)
            yield

        yield from self._walk(on_row)
        if not there:
            self.why = f'the Index does not list "{rows[0]}": nothing of it may be discovered yet'
            return None
        return there

    def _which(self, rows: tuple[str, ...]) -> str:
        like = sorted(((fits(self.screen.row, r), r) for r in rows), reverse=True) if self.screen is not None else []
        return like[0][1] if like and like[0][0] >= NAME else ""

    def _to_row(self, row: str) -> Steps:
        def on_row() -> Steps:
            return self._which((row,)) == row
            yield
        return (yield from self._walk(on_row))

    def _into(self) -> Steps:
        """Open the list behind the chosen row."""
        old = self.screen
        return (yield from self._surely("DPAD_RIGHT", lambda: self.screen is not None and self.screen.open and self.screen.row != ""
                                       and not self.screen.same(old), 2.0))

    def _back(self, group: int) -> Steps:
        old = self.screen
        if not (yield from self._surely("DPAD_LEFT", lambda: self.screen is not None and not self.screen.same(old), 2.0)):
            return False
        return self.screen.open and self.screen.group == group and fits(self.screen.title, GROUPS[group]) >= NAME

    def _metres(self) -> Steps:
        """The distance of the chosen place, once the map has got there: read twice in a row."""
        end, last = self.now + SETTLE_S, None
        while self.now < end:
            yield ""
            read = self._far() if self.screen is not None else None
            if read is not None and read == last:
                return read
            last = read
        return None

    def _far(self) -> Far | None:
        """``how_far``, but the same picture is not read twice: it takes 0.1 s."""
        sign = _sign(self._frame)
        if self._sign is None or not np.array_equal(sign, self._sign[0]):
            self._sign = sign.copy(), how_far(self._frame)
        return self._sign[1]

    def _places(self) -> Steps:
        """All places of the open list, with their distances."""
        out: list[tuple[str, Far | None]] = []

        def on_row() -> Steps:
            row = self.screen.row
            if self.find.name and not self._is_it(row):
                metres = None  # only counted
            else:
                yield from self._wait(0.25, lambda: False)  # the last distance is still there for a moment
                metres = yield from self._metres()
            if not any(fits(row, n) > 0.9 and m == metres for n, m in out):
                out.append((row, metres))
            return False

        yield from self._walk(on_row)
        return out

    def _is_it(self, row: str) -> bool:
        """Is this row the place that was asked for, and not another one of its kind?"""
        def like(name: str) -> float:
            a, b = menutext.plain(row), menutext.plain(name)
            cut = fits(row, b[:len(a)]) - 0.04 if 12 <= len(a) < len(b) else 0.0  # a long name does not fit into its row
            return max(fits(row, name), cut)
        mine = like(self.find.name)
        return mine >= NAME and all(mine >= like(n) + CLEARER for n in self.names if fits(n, self.find.name) < 0.999)

    def _choose(self, best: tuple[Far | None, str, str]) -> Steps:
        def on_row() -> Steps:
            if fits(self.screen.row, best[1]) < NAME:
                return False
            if best[0] is None:
                return self._is_it(self.screen.row)
            yield from self._wait(0.25, lambda: False)
            far = yield from self._metres()
            return far is not None and far[0] <= best[0][1] and best[0][0] <= far[1]
        return (yield from self._walk(on_row))

    def _mark(self) -> Steps:
        """Cross, but only while the sign beside it says that it sets the destination."""
        if self.screen is not None and self.screen.cross == "remove":
            self.why = "it was already the destination"
            return True
        if not (yield from self._wait(1.0, lambda: self.screen is not None and self.screen.cross == "set")):
            self.why = 'the sign "SET DESTINATION" was not there'
            return False
        if (yield from self._press("A", lambda: self.screen is not None and self.screen.cross == "remove", SET_S)):
            self.why = "the destination is set"
            return True
        self.why = "the game did not take the destination"
        return False

    def _close(self) -> Steps:
        """Circle closes the Index, then the map; only while one of them is seen."""
        for _ in range(4):
            if self.screen is None and (not self._opened or (yield from self._wait(0.6, lambda: self.screen is None))):
                return True
            old = self.screen
            if old is not None:
                yield from self._press("B", lambda old=old: self.screen is None or self.screen.open != old.open, 2.5)
        return self.screen is None
