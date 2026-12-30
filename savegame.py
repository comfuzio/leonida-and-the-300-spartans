"""Saves the game in the pause menu (GTA VI): Options, Game, Save, the slot that the user chose by its name.

Square deletes a save in that list, so it is never pressed here, and agent_goals.py blocks it at the controller as long as the
menu may be open. How the list and the question look was compared with real pictures from a PS5 (December 2026): rows are
"Coffee Break (35%)" with the date beside them, and the question is "OVERWRITE SAVED GAME?", then '"Coffee Break (35%)"
(12/29/26 10:20) will be permanently overwritten with your new save.', with YES and NO each left of its sign. The whole way
was never walked by Leonida itself. Nothing is looked for at a fixed place: the marked
row is a bright bar with dark letters, as in the map's Index, and everything else is a line of light letters. The marked
row is read before every press, because the list goes round and the cursor can jump. Cross is only pressed on a row that
was read, and on a question that asks about saving, names the chosen save, and says that Cross means yes. Anything else
ends it: ``why`` says what was missing.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

import menutext
import signs
from capture import middle_16_9
from couple import _line as words_beside
from menutext import Line, fits
from signs import Pads

# ---- how sure ----
NOT_THAT = 0.78  # what must not be asked: here a doubtful word counts
WORD, NAME, LIKE = 0.8, 0.82, 0.7  # a word of the menu, the chosen save, and what may be it as well
AUTO = "autosave"
BRACKET_H, BRACKET_W = 1.04, 0.35  # a bracket is higher than a digit, and narrow; real ones: 1.07 to 1.26, 0.21 to 0.29
PERCENT_H, PERCENT_W = 0.75, 0.78  # the first ring of a percent sign is lower than a digit; one that is a single blot is wider
# ---- what the menu says ----
GAME, SAVE = ("GAME",), ("SAVE", "SAVE GAME")
KNOWN = (*GAME, *SAVE, "LOAD", "LOAD GAME")  # one of them is on every screen of this menu
YES, NO = ("YES", "OVERWRITE", "CONFIRM", "SAVE", "OK", "ACCEPT"), ("NO", "CANCEL", "BACK")
ASKS = ("overwrite", "overwriting", "replace", "save", "saving")  # the question has one of these words ...
NEVER = ("delete", "deleting", "erase", "remove", "load", "loading", "quit", "exit", "restart")  # ... and none of these
# ---- limits ----
MAX_S = 120.0
LOOK_S = 0.12  # the whole picture is searched for text so often
OPEN_S, CHANGE_S, SAVED_S = 6.0, 1.2, 10.0
LATE_S = 3.0  # a press that seems lost may still arrive so late
MOST_TABS, MOST_ROWS, MOST_PRESSES = 12, 40, 120
EMPTY = 16  # so many rows may have the same name, like "Empty"
TAP_S = 0.1
W, H = 1536, 864

Steps = Generator[str, None, bool]


# ------------------------------------------------------------------ is this the chosen save?
def _digit(m: menutext.Mark, c: str, sure: bool, six: bool) -> bool:
    """In real pictures an 8 or a 5 was never read as anything else as well, but a 6 on the bright bar was read as "85"."""
    if six and c in "568" and m.digits[0] in "568":
        return True
    if sure:
        return m.digits[0] == c and (len(m.digits) == 1 or c not in "58")
    return c in m.digits or len(m.digits) > 1 and c in "568" and m.digits[0] in "568"


def _number(marks: list[menutext.Mark], number: str, sure: bool, six: bool = False) -> bool:
    """Is this word this number ("35%", "35.2%"), alone or in brackets as in the game? "22%" is another save than "35%",
    so every digit counts."""
    if marks and marks[0].high >= BRACKET_H and marks[0].wide < BRACKET_W:
        marks = marks[1:]
    digits = number.rstrip("%")
    if len(marks) < len(digits):
        return False
    for m, c in zip(marks, digits):
        if c == ".":
            if m.digits:
                return False
        elif not m.digits or m.high < PERCENT_H or not _digit(m, c, sure, six):
            return False
    rest = marks[len(digits):]
    while rest and rest[-1].wide < BRACKET_W:  # the other bracket, and a quotation mark
        rest = rest[:-1]
    if not rest:
        return not (sure and number.endswith("%"))
    return number.endswith("%") and bool(rest[0].digits) and (
        rest[0].high < PERCENT_H or len(rest) == 1 and rest[0].wide > PERCENT_W
        or len(rest) == 2 and rest[1].high < PERCENT_H and rest[0].wide > PERCENT_W - 0.05)  # its right ring stands alone


def _split(name: str) -> tuple[str, list[str]]:
    """"Coffee Break (35%)" -> "Coffee Break", ["35%"]: the numbers at its end. The brackets may be typed or not."""
    words, numbers = name.split(), []
    while words and re.fullmatch(r"\d+(\.\d+)?%?", n := words[-1].strip("()[]\"'\u201c\u201d")):
        numbers.insert(0, n)
        words.pop()
    return " ".join(words), numbers


def is_name(line: Line, name: str, sure: bool = True, six: bool = False) -> bool:
    """Does the line hold this name? ``sure=False``: could it be? ``six``: a 5, a 6 and an 8 count as the same.
    The number has to stand right behind the letters: the date and the time in the same line are numbers as well."""
    letters, numbers = _split(name)
    read = line.text.split()
    starts = [i for i, m in enumerate(line.marks) if m.first] + [len(line.marks)]
    if len(starts) - 1 != len(read):
        return False
    words = [line.marks[a:b] for a, b in zip(starts, starts[1:])]

    def numbers_at(i: int) -> bool:
        return i + len(numbers) <= len(words) and all(_number(words[i + k], n, sure, six) for k, n in enumerate(numbers))
    if not letters:
        return bool(numbers) and any(numbers_at(i) for i in range(len(words)))
    many = len(letters.split())
    places = [(fits(" ".join(read[i:i + n]), letters), i, n) for n in range(max(1, many - 1), many + 3) for i in range(len(read) - n + 1)]
    best = max(places, default=(0.0, 0, 0))
    if best[0] < (NAME if sure else LIKE):
        return False
    if fits(letters, AUTO) < WORD and any(fits(w, AUTO) >= WORD for w in read[:best[1] + 1]):
        return False  # "(Autosave) Coffee Break (35%)" belongs to the game
    # Only where the letters fit best, or the "Road" of "The End of the Road" passes for a number.
    return any(numbers_at(i + n) for like, i, n in places if like > best[0] - 0.02)


# ------------------------------------------------------------------ what is on the screen?
@dataclass
class Screen:
    bars: list[Line] = field(default_factory=list)  # marked rows: dark letters on a bright bar
    lines: list[Line] = field(default_factory=list)  # light letters, from top to bottom
    small: np.ndarray = field(default_factory=lambda: np.zeros((54, 96), np.float32))

    def has(self, words: tuple[str, ...], least: float = WORD) -> bool:
        return any(one_of(line, words, least) for line in self.bars + self.lines)

    def same(self, other: Screen) -> bool:
        """Nothing has moved: two saves can have the same name, so the letters alone do not tell."""
        return len(self.bars) == len(other.bars) and all(_same(a, b) for a, b in zip(self.bars, other.bars)) \
            and float(np.abs(self.small - other.small).mean()) < 0.004


def one_of(line: Line, words: tuple[str, ...], least: float = WORD) -> bool:
    return any(fits(line.text, w) >= least for w in words)


def _same(a: Line, b: Line) -> bool:
    """The same line at the same place. In a list that scrolls below the bar, only a digit may differ."""
    return abs(a.y - b.y) < 8 and abs(a.x - b.x) < 12 and fits(a.text, b.text) > 0.85 and (len(a.marks) != len(b.marks) or not any(
        m.digits and n.digits and m.digits[0] not in n.digits and n.digits[0] not in m.digits for m, n in zip(a.marks, b.marks)))


class Reader:
    """Reads lines, but not those again that look as in the last picture: a menu hardly changes, and reading takes time."""

    def __init__(self) -> None:
        self._old: list[tuple[np.ndarray, Line | None]] = []
        self._new: list[tuple[np.ndarray, Line | None]] = []

    def next(self) -> None:
        self._old, self._new = self._new, []

    def __call__(self, gray: np.ndarray, x: int, y: int, w: int, h: int, dark: bool = False) -> Line | None:
        x, y, w, h = int(x), int(y), int(w), int(h)
        strip = gray[max(0, y):y + h, max(0, x):x + w]
        soft = cv2.blur(strip, (3, 3))
        line = next((v for s, v in self._old if s.shape == soft.shape and cv2.absdiff(s, soft).max() < 16), self)
        if line is self:
            line = menutext.read(strip, dark)
        self._new.append((soft, line))
        # The place of the strip is enough; in a bar the text begins somewhere.
        return None if line is None else replace(line, x=x + (line.x if dark else 0), y=y, w=w, h=h)


def look(frame: np.ndarray, _read: Reader | None = None) -> Screen:
    _read = _read or Reader()
    _read.next()
    f = cv2.resize(middle_16_9(frame), (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_CUBIC)
    low, gray = cv2.min(cv2.min(f[..., 0], f[..., 1]), f[..., 2]), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    out = Screen(small=cv2.resize((low > 165).astype(np.float32), (96, 54), interpolation=cv2.INTER_AREA))
    bright = (low > 165).astype(np.uint8)
    # A bar stays when everything thinner than a letter's height is wiped away; its letters are holes in it.
    solid = cv2.morphologyEx(cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((9, 15), np.uint8)), cv2.MORPH_OPEN, np.ones((20, 40), np.uint8))
    rest = bright.copy()
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(solid)[2][1:]:
        inside = bright[y:y + h, x:x + w]
        if not 22 <= h <= 75 or w < 45 or inside.mean() < 0.55 or inside[2:5].mean() < 0.8 or inside[-5:-2].mean() < 0.8:
            continue
        right = x + w  # it may fade out to the right
        edge = np.percentile(low[y + 2:y + h - 2, :], 80, axis=0) > 100
        while right < W and edge[right]:
            right += 1
        rest[y:y + h, x:right] = 0
        line = _read(gray, x + 3, y + 3, right - x - 6, h - 6, dark=True)
        if line is not None and len(line.text) > 1:
            out.bars.append(line)
    joined = cv2.dilate(rest, np.ones((3, 23), np.uint8))
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(joined)[2][1:]:
        if 11 <= h <= 60 and w > 1.2 * h and len(out.lines) < 80:
            line = _read(gray, x, y - 4, w, h + 8)
            if line is not None and len(line.text) > 1 and line.sure > 0.45:
                out.lines.append(line)
    out.bars.sort(key=lambda v: (v.y, v.x))
    out.lines.sort(key=lambda v: (v.y // 14, v.x))
    return out


def over(frame: np.ndarray) -> bool:
    """"WASTED" or "BUSTED" in large letters across the middle."""
    f = cv2.resize(middle_16_9(frame), (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)
    part = f[round(0.3 * H):round(0.7 * H), round(0.2 * W):round(0.8 * W)]
    for g in (part.max(2), part.min(2)):  # red or white
        mask = cv2.dilate((g > 150).astype(np.uint8), np.ones((3, 45), np.uint8))
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if 45 <= h <= 200 and w > 2.5 * h:
                line = Reader()(g, x, y - 6, w, h + 12)
                if line is not None and one_of(line, ("WASTED", "BUSTED")):
                    return True
    return False


def confirms(frame: np.ndarray, screen: Screen) -> bool:
    """Would Cross say yes now? Either "Yes" is the marked answer, or the Cross sign belongs to it."""
    if any(one_of(b, YES) for b in screen.bars):
        return True
    if any(one_of(b, NO) for b in screen.bars):
        return False
    pairs = _answers(frame)
    if pairs is not None:
        return pairs
    there = beside(frame, screen, YES)
    return "A" in there and not {"X", "B"} & there


def _answers(frame: np.ndarray) -> bool | None:
    """"YES" and "NO" in one line, each with its sign: is Cross the sign of "YES"? None: there is no such line.
    A sign between them has a word on both sides, so all signs of the line have to have theirs on the same side."""
    f = signs.fit(frame)
    seen = [v for v in signs.look(f).buttons() if v[0] in ("A", "B")]
    for _, xa, ya, _ in (v for v in seen if v[0] == "A"):
        for _, xb, yb, _ in (v for v in seen if v[0] == "B" and abs(v[2] - ya) < 12):
            told = {}
            for side in ("left", "right"):
                a, b = ([t for t, _ in words_beside(f, x, y, side)] for x, y in ((xa, ya), (xb, yb)))
                told[side] = any(fits(t, w) >= WORD for t in a for w in YES) and any(fits(t, w) >= WORD for t in b for w in NO)
                if any(fits(t, w) >= WORD for t in a + b for w in YES + NO):
                    told["words"] = True
            if told.get("words"):
                return told["left"] != told["right"]
    return None


def beside(frame: np.ndarray, screen: Screen, words: tuple[str, ...]) -> set[str]:
    """The button signs right beside one of these words."""
    f = cv2.resize(middle_16_9(frame), (W, H))
    out: set[str] = set()
    for line in screen.lines:
        if one_of(line, words):
            y0, x0, x1 = max(0, line.y - 14), max(0, line.x - 70), min(W, line.x + line.w + 70)
            y1 = min(H, line.y + line.h + 14)
            out |= set(signs.look(f[y0:y1, x0:x1], (0.0, 0.0, (x1 - x0) / W, (y1 - y0) / H)).at)
    return out


# ------------------------------------------------------------------ the way through the menu
class Saver:
    """A small state machine like the ones in mapindex.py and cab.py: ``update`` says what to press."""

    name = "Save"
    offer = True  # the menu has a Square sign of its own, which is no struggle
    still_s = 12.0  # an open menu does not move
    no_square = True  # agent_goals.py: not even another part of Leonida may press it

    def __init__(self, slot: str, now: float) -> None:
        self.slot = " ".join(slot.split())
        self.done, self.ok, self.why = False, False, ""
        self.log: list[str] = []
        self.now = self._began = now
        self.screen = Screen()
        self.asked = 0  # Cross on the question
        self._frame: np.ndarray | None = None
        self._look_t, self._looks, self._opened = float("-inf"), 0, False
        self._unread, self._read = True, Reader()
        self._pictures = 0  # new ones
        self._pressed_t, self._loose = float("-inf"), False  # a press without an answer may still be on its way
        self._run = self._steps()

    def update(self, frame: np.ndarray, now: float, fresh: bool = True) -> Pads:
        self.now = now
        if self.done:
            return Pads()
        self._unread |= fresh and frame is not self._frame
        self._pictures += fresh
        if now - self._look_t < LOOK_S:
            return Pads()  # decide nothing between two looks
        self._look_t, self._looks = now, self._looks + 1
        if self._unread:
            self._frame, self.screen, self._unread = frame, look(frame, self._read), False
        try:
            press = next(self._run)
        except StopIteration as end:
            self.done, self.ok = True, bool(end.value)
            return Pads()
        return Pads(press=press if press != "X" else "", hold=TAP_S)

    # -- helpers
    def _wait(self, seconds: float, until: Callable[[], bool]) -> Steps:
        """Until ``until()`` is true in two looks in a row; False when the time is over."""
        end, since = self.now + seconds, None
        while self.now < end:
            yield ""
            if not until():
                since = None
            elif since is None:
                since = self._looks
            elif self._looks > since:
                return True
        return False

    def _press(self, button: str, until: Callable[[], bool], seconds: float = CHANGE_S) -> Steps:
        yield button
        self._pressed_t = self.now
        ok = yield from self._wait(seconds, until)
        self._loose |= not ok
        return ok

    def _calm(self) -> Steps:
        """Before Cross: wait for presses that seemed lost. One that arrives late would move the mark just before it."""
        while self._loose and self.now - self._pressed_t < LATE_S:
            yield ""
        self._loose = False

    def _moves(self, button: str) -> Steps:
        """Press it -> has the screen changed, and stands still again?"""
        old, last = self.screen, [self.screen]

        def changed() -> bool:
            before, last[0] = last[0], self.screen
            return not self.screen.same(old) and (self.screen is before or self.screen.same(before))
        return (yield from self._press(button, changed))

    def _late(self) -> bool:
        return self.now - self._began > MAX_S

    # -- the steps
    def _steps(self) -> Steps:
        saved = yield from self._save()
        closed = yield from self._close()
        if not closed:
            self.why += ", and the pause menu may still be open"
        return saved

    def _save(self) -> Steps:
        if not self.slot:
            self.why = "no save is chosen in the Controls tab"
            return False
        if not _split(self.slot)[1]:
            self.why = f'"{self.slot}" has no percent: write the save in the Controls tab as the list shows it, like "Coffee Break (35%)"'
            return False
        yield "START"
        if not (yield from self._wait(OPEN_S, lambda: self.screen.has(GAME))):
            self.why = "the pause menu was not recognised"
            return False
        self._opened = True
        if not (yield from self._to_game()) or not (yield from self._to_save()):
            return False
        before = self.screen
        opened = lambda: self._row(before) is not None  # noqa: E731
        if not (yield from self._press("A", opened, 3.0)) and not (
                self.screen.same(before) and self._on_save() and (yield from self._press("A", opened, 3.0))):  # a press can get lost
            self.why = "the list of saves did not open: the game may not allow saving now"
            return False
        if not (yield from self._find(before)):
            return False
        return (yield from self._answer(before))

    def _to_game(self) -> Steps:
        """Until "GAME" is the marked one, or its entries are there."""
        for button in ("RB", "DPAD_RIGHT", "DPAD_DOWN"):
            for _ in range(MOST_TABS):
                if any(one_of(b, GAME) for b in self.screen.bars) or self.screen.has(SAVE):
                    return True
                if not ((yield from self._moves(button)) or (yield from self._moves(button))):
                    break
        self.why = '"Game" was not found in the pause menu'
        return False

    def _to_save(self) -> Steps:
        if not self.screen.has(SAVE) and not (yield from self._wait(0.6, lambda: self.screen.has(SAVE))):
            yield from self._calm()
            if not any(one_of(b, GAME) for b in self.screen.bars) or not (yield from self._press("A", lambda: self.screen.has(SAVE), 2.0)):
                self.why = '"Save" was not found under "Game"'
                return False
        for button in ("DPAD_DOWN", "A", "DPAD_DOWN", "A", "DPAD_DOWN", "DPAD_UP"):  # Cross only on "Game", to get into its entries
            for _ in range(MOST_TABS if button != "A" else 1):
                if (yield from self._wait(0.5, self._on_save)):
                    if not self._loose:
                        return True
                    yield from self._calm()
                    if (yield from self._wait(0.5, self._on_save)):
                        return True
                if button == "A" and not (len(self.screen.bars) == 1 and one_of(self.screen.bars[0], GAME)):
                    break
                if not ((yield from self._moves(button)) or button != "A" and (yield from self._moves(button))):
                    break
        self.why = '"Save" could not be marked'
        return False

    def _on_save(self) -> bool:
        return any(one_of(b, SAVE) for b in self.screen.bars)

    def _row(self, before: Screen) -> Line | None:
        """The marked save: the only bar that was not there before the list opened."""
        new = [b for b in self.screen.bars if b.x < W / 2 and not any(_same(b, o) for o in before.bars)]  # right: the save's picture
        return new[0] if len(new) == 1 else None

    def _twice(self, row: Line) -> bool:
        """Is the name there a second time in the list?"""
        there = [v for v in self.screen.lines if abs(v.x - row.x) < 60 and is_name(v, self.slot, sure=False)]
        return bool(there)

    def _find(self, before: Screen) -> Steps:
        """Read the whole list first: the name must be there once and nothing else may be mistaken for it.

        A second one of the same name may be too far away to be on the screen together. In a list that goes round, the way
        from the name to the name is therefore walked twice: with two of them the two ways differ."""
        rows: list[str] = []
        ours = None
        ways: list[list[str]] = []  # the rows after each time the name was marked
        idle, button, turned = 0, "DPAD_DOWN", False
        for _ in range(MOST_PRESSES):
            row = self._row(before)
            if row is None and not (yield from self._wait(1.0, lambda: self._row(before) is not None)):
                self.why = "the marked save was not recognised"
                return False
            row = self._row(before)
            new = not any(fits(row.text, r) > 0.97 for r in rows)
            idle = 0 if new else idle + 1
            if new:
                rows.append(row.text)
            if is_name(row, self.slot, sure=False):
                if not is_name(row, self.slot, six=True):  # Cross on it only opens the question, which has to be sure
                    self.why = f'"{row.text}" may be the chosen save or not'
                    return False
                if ours is not None and fits(ours, row.text) < 0.9 or self._twice(row):
                    self.why = f'more than one save looks like "{self.slot}"'
                    return False
                ours = row.text
                if len(ways) > 2 and len(ways[-1]) == len(ways[-2]) and all(fits(a, b) > 0.85 for a, b in zip(*ways[-2:])):
                    break
                ways.append([])
            elif ways:
                ways[-1].append(row.text)
            if ours is None and idle > len(rows) + EMPTY:  # once round, also when the cursor has jumped back in between
                break
            if self._late() or len(rows) > MOST_ROWS:
                self.why = "it took too long"
                return False
            if not ((yield from self._moves(button)) or (yield from self._moves(button)) or (yield from self._moves(button))):
                if turned:  # it has gone from one end to the other
                    if len(ways) > 1:
                        self.why = f'more than one save looks like "{self.slot}"'
                        return False
                    break
                button, turned = "DPAD_UP", True  # the end of a list that does not go round
                ways = []  # the same row is read again now
        else:
            self.why = "the list of saves has no end" if ours is None else f'it is not clear whether "{self.slot}" is there only once'
            return False
        if ours is None:
            self.why = f'there is no save "{self.slot}" among {len(rows)}'
            return False
        mine = lambda: (r := self._row(before)) is not None and is_name(r, self.slot, six=True)  # noqa: E731
        button = "DPAD_DOWN"
        for _ in range(MOST_PRESSES):
            if (yield from self._wait(0.5, mine)):
                if not self._loose:
                    return True
                yield from self._calm()
                if (yield from self._wait(0.5, mine)):
                    return True
            if self._late():
                break
            if not ((yield from self._moves(button)) or (yield from self._moves(button))):
                button = "DPAD_UP" if button == "DPAD_DOWN" else "DPAD_DOWN"
        self.why = f'the cursor did not get to "{self.slot}"'
        return False

    def _added(self, listed: Screen) -> Screen:
        """What was not there while only the list was seen."""
        old = listed.lines + listed.bars
        return Screen(*([v for v in now if not any(abs(v.y - o.y) < 8 and abs(v.x - o.x) < 12 for o in old)]
                        for now in (self.screen.bars, self.screen.lines)))

    def _question(self, listed: Screen) -> str:
        """What the new lines ask: "" = no question, "ours", or what is wrong with it."""
        new = self._added(listed).lines
        words = [w for v in new for w in v.text.lower().split()]
        said = " ".join(v.text for v in new)
        joined = ["".join(v.text.lower().split()) for v in new]  # "DEL ETE"
        if any(fits(w, n) >= NOT_THAT for w in words for n in NEVER) or any(
                fits(j[i:i + len(n)], n) >= WORD for j in joined for n in ("delete", "erase", "remove") for i in range(len(j) - len(n) + 1)):
            return f'the game asks something else ("{said[:80]}")'
        # "... overwritten with your new save" is right, "Start a new game?" is not.
        after = [b for a, b in zip(words, [*words[1:], ""]) if fits(a, "new") >= NOT_THAT]
        if after and (not any(fits(w, "overwrite") >= 0.86 for w in words) or any(fits(b, "game") >= NOT_THAT for b in after)):
            return f'the game asks something else ("{said[:80]}")'
        if not any(fits(w, a) >= 0.86 for w in words for a in ASKS):
            return ""
        if not any(is_name(v, self.slot) for v in new):
            return f'the question does not name "{self.slot}" ("{said[:80]}")'
        return "ours"

    def _answer(self, before: Screen) -> Steps:
        """Cross on the save, read the question, and Cross again only when it is the right one."""
        listed, asked = self.screen, [""]

        def there() -> bool:
            asked[0] = self._question(listed)
            return asked[0] != ""
        for _ in range(2):  # a press can get lost
            yield from self._calm()
            row = self._row(before)
            if row is None or not is_name(row, self.slot, six=True):
                self.why = "the cursor has moved away from the chosen save"
                return False
            if (yield from self._press("A", there, 3.0)):
                break
            if not self.screen.same(listed):
                self.why = "the game did not ask what was expected"
                return False
        else:
            self.why = "the game did not ask whether to overwrite the save"
            return False
        yield from self._wait(0.4, lambda: False)  # it may still be fading in: read it again
        if self._question(listed) != "ours":
            self.why = self._question(listed) or "the question has gone away"
            return False
        page = self._row(before) is None  # as in the real game: the question has the whole screen, and no list behind it
        for button in ("", "DPAD_LEFT", "DPAD_UP", "DPAD_RIGHT", "DPAD_DOWN"):
            if button and any(one_of(b, NO) for b in self._added(listed).bars):
                yield from self._moves(button)
            if confirms(self._frame, self._added(listed)):
                break

        def back() -> bool:
            """The list is there again, and nothing in front of it. A black or dim picture without the question is not enough."""
            new = self._added(listed).lines
            if page and self._row(before) is not None and self._question(listed) != "ours":
                kept = [v for v in listed.lines if any(_same(v, n) for n in self.screen.lines)]
                return len(kept) >= max(3, len(listed.lines) / 2)  # the saved one may have moved, with the rows round it
            return self._question(listed) == "" and self._row(before) is not None and (
                not new or any(fits(w, "saved") >= WORD for v in new for w in v.text.lower().split()))
        for _ in range(2):
            yield from self._calm()
            if self._question(listed) != "ours" or not confirms(self._frame, self._added(listed)):
                self.why = "it was not clear that Cross says yes to the question"
                return False
            self.asked += 1
            pictures = self._pictures
            if (yield from self._press("A", back, SAVED_S if self.asked > 1 else 4.0)):
                self.why = f'saved over "{self.slot}"; the save may have another name now, so choose it again for the next time'
                return True
            if self._question(listed) == "" and (yield from self._wait(SAVED_S, back)):  # it takes its time
                self.why = f'saved over "{self.slot}"; the save may have another name now, so choose it again for the next time'
                return True
            if self._question(listed) == "" or self._pictures - pictures < 2:  # nobody presses twice on a picture that stands still
                self.why = f'it is not clear whether it was saved over "{self.slot}": the list of saves did not come back'
                return False
        self.why = "the question did not go away"
        return False

    def _close(self) -> Steps:
        """Circle, but only while the menu is seen."""
        if not self._opened:
            return not self.screen.has(KNOWN)
        for _ in range(8):
            if (yield from self._wait(0.8, lambda: not self.screen.has(KNOWN + YES + NO) and not self.screen.bars)):
                return True
            if self.screen.has(KNOWN) or _answers(self._frame) or "B" in beside(self._frame, self.screen, NO):
                yield from self._moves("B")
        return False
