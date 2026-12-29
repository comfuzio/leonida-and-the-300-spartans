"""Jason and Lucia as a couple in GTA VI: the partner menu, and what they do together.

Tried by hand on a PS5 (December 2026). Holding D-pad right shows the partner menu. Apart, the bottom right says
"MEET UP" (Triangle) and "CHECK IN" (Square), the words left of the buttons. With a weapon in the hand Triangle is "CALL
FOR BACKUP", which does not bring the partner. Right after splitting up "MEET UP" is grey: wait. Together, the words stand
beside the partner, right of the buttons: "FOLLOW ME" (Square) and "SPLIT UP & TAKE" (Triangle), or Cross = "You drive".
So Triangle can mean the opposite: a button is pressed only when the right words stand beside it. R1 changes to the
other one. Beside the partner, holding L2 while looking at them offers Square = a kiss (a heart),
Cross = chat and R2 = hold hands; then L2 is let go and R2 stays down while walking.

Without such an offer Square is a punch, and L2 or R2 take a weapon out. So nothing here is pressed on a guess: the
signs have to be seen in two new pictures, the button goes down on the second one, and a sign that is not recognised
means that nothing happens and the AI is told. How the signs look is assumed (signs.py). The reader was tried on real
pictures of other words in the same corner of the game, not yet on the partner menu itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import menutext
import signs
from signs import Pads, Seen

MENU_KEY = "DPAD_RIGHT"
WORDS = {  # what the menu can say -> the button it belongs to, on which side of it the words stand ("": not known)
    "MEET UP": ("Y", "left"), "CHECK IN": ("X", "left"), "CALL FOR BACKUP": ("Y", "left"),
    "FOLLOW ME": ("X", "right"), "SPLIT UP & TAKE": ("Y", "right"), "SPLIT UP": ("Y", ""), "YOU DRIVE": ("A", ""),
}
APART = {"MEET UP", "CHECK IN", "CALL FOR BACKUP"}
MENU = {  # what to press in the partner menu -> the button, and the words that have to stand beside it
    "partner_message": ("X", ("CHECK IN",)),
    "partner_meet": ("Y", ("MEET UP",)),
    "partner_drive": ("A", ("YOU DRIVE",)),
    "partner_split": ("Y", ("SPLIT UP", "SPLIT UP & TAKE")),
    "partner_switch": ("RB", ()),
}
PERSON = {  # beside the partner, with L2 down
    "partner_kiss": ("X", {"LT", "X", "heart"}),
    "partner_chat": ("A", {"LT", "A"}),
    "partner_hands": ("RT", {"LT", "RT"}),
}
ACTIONS = (*MENU, *PERSON)

# ---- ASSUMPTIONS: not measured in the game ----
# - The menu may close when D-pad right is let go, so it stays down until the button has been pressed.
# - The L2 sign stays on the screen while L2 is down.
MENU_S = 3.0  # wait for the menu this long
LIST_S = 3.0  # ... and for the list after L2 went down
FIND_S = 1.5  # look for the L2 sign this long before anything is pressed
# ---- timing ----
LOOK_S = 0.08  # read a picture this often: up to 12 a second
AGAIN_S = 0.1  # the second picture is at least this much later than the first
TAP_S = 0.12
AFTER_S = 0.6  # L2 (or D-pad right) stays down this long after the press: Square alone would be a punch
SWITCH_S, SWITCH_HOLD_S = 0.8, 0.5  # the menu is open for so long before R1, and R1 stays down for so long
PUT_AWAY_S = 1.2  # to put the weapon away
AGAIN_MENU_S = 1.0  # after "meet up", before the menu is opened once more
GONE_S = 0.5  # the L2 sign is gone for so long: the partner has turned away
HANDS_S = 0.8  # L2 and R2 together, until they hold hands
FROZEN_S = 1.5  # no new picture for so long while walking: stop
WALK = 0.6  # how far the stick is pushed
# ---- reading the words; sizes in pixels of signs.SIZE. Measured beside other buttons in real pictures of the game ----
CORNER = (0.62, 0.6)  # the two faces and the words above them are right of and below this
ROW, GAP, FAR = 14, 17, 330  # half the height of a line; a wider gap ends it; the longest line
LIKE, CLEARER = 0.76, 0.2  # likeness with the expected words, and so much more than with any others
LIT = 0.7  # letters less bright than this, for the brightest button in the menu, are grey: not to be pressed now


@dataclass(frozen=True)
class Word:
    text: str
    lit: bool  # white; grey ones cannot be chosen


def _line(f: np.ndarray, x: int, y: int, side: str) -> list[tuple[str, float]]:
    """What stands on this side of a button sign: the line as it is and without what is behind it, and how bright it is."""
    near, far = round(10.5 * signs.U), FAR
    x0, x1 = (max(0, x - far), max(0, x - near)) if side == "left" else (x + near, x + far)
    part = f[max(0, y - ROW):y + ROW + 1, x0:x1].min(2)
    if part.shape[0] < 2 * ROW or part.shape[1] < 20:
        return []
    out = []
    for pic in (part, cv2.morphologyEx(part, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))):  # only what is thin and bright
        letters = pic >= (np.percentile(pic, 40) + np.percentile(pic, 99)) / 2
        ink = letters[3:-3].any(0)
        cols = np.flatnonzero(ink[::-1] if side == "left" else ink)
        if not len(cols) or cols[0] > GAP:
            continue
        gaps = np.flatnonzero(np.diff(cols) > GAP)
        end = int(cols[gaps[0]] if len(gaps) else cols[-1]) + 4
        cut = slice(max(0, len(ink) - end), None) if side == "left" else slice(0, end)
        line = menutext.read(pic[:, cut])
        if line is not None:
            out.append((line.text, float(np.percentile(part[:, cut][letters[:, cut]], 92))))
    return out


def _white(f: np.ndarray, x: int, y: int) -> float:
    return float(np.percentile(f[max(0, y - 9):y + 10, max(0, x - 9):x + 10].min(2), 90))


def _word(f: np.ndarray, button: str, x: int, y: int, white: float) -> Word | None:
    """The words of the menu beside this sign, if they are clear and belong to this button."""
    corner = x > CORNER[0] * f.shape[1] and y > CORNER[1] * f.shape[0]
    found = set()
    for side in ("left", "right"):
        for text, bright in _line(f, x, y, side):
            like = sorted(((menutext.fits(text, w), w) for w in WORDS), reverse=True)
            best, name = like[0]
            other = max(v for v, w in like if w[:5] != name[:5])
            whole = len(menutext.plain(text)) >= len(menutext.plain(name)) - 1  # "MEET" alone is not "MEET UP"
            if whole and best >= LIKE and best - other >= CLEARER:
                its, where = WORDS[name]
                if its != button or where not in ("", side) or (where == "left" and not corner):
                    return None  # the right words in the wrong place: something was misread
                found.add(Word(name, bright >= LIT * white))
    if len({w.text[:5] for w in found}) != 1:
        return None
    return Word(max(w.text for w in found), all(w.lit for w in found))


def menu_words(f: np.ndarray, seen: Seen) -> dict[str, Word]:
    """Button -> its words in the open partner menu. Empty when it is not clear, also when it seems to say both that
    the partner is there and that they are not."""
    out: dict[str, Word] = {}
    places = [(b, x, y) for b, x, y, _ in seen.buttons() if b in ("A", "X", "Y")]
    white = max((_white(f, x, y) for _, x, y in places), default=255.0)
    for button, x, y in places:
        word = _word(f, button, x, y, white)
        if word is not None:
            if button in out and out[button] != word:
                return {}
            out[button] = word
    apart = {w.text in APART for w in out.values()}
    return out if len(apart) == 1 else {}


class Couple:
    """One thing to do with the partner. Call ``update`` with every picture; ``done`` tells when it is over, ``ok``
    whether the button was pressed, ``why`` what happened."""

    name = "Partner"

    def __init__(self, what: str, now: float, seconds: float = 8.0, stick: tuple[float, float] = (0.0, 0.0)) -> None:
        self.what = what
        self.done = self.ok = False
        self.why = ""
        self.log: list[str] = []
        self.offer = False  # L2 or the menu is up: a Square sign now is an offer, nobody grabbing the character
        self._seconds, self._stick = seconds, stick
        self._step = self._before_menu if what in MENU else self._find
        self._t = self._new_t = now  # since when this step runs; when the last new picture came
        self._look_t = float("-inf")
        self._first: float | None = None  # when the signs were first seen
        self._sign_t = now  # when the L2 sign was last seen
        self._best: dict[str, float] = {}
        self._words: dict[str, Word] = {}  # what the menu said last
        self._put_away = False  # a weapon, already

    def update(self, frame: np.ndarray, now: float, fresh: bool = True) -> Pads:
        """``fresh``: this picture has not been here before. Old ones never lead to a press."""
        if self.done:
            return Pads()
        if fresh:
            self._new_t = now
            fresh = now - self._look_t >= LOOK_S
            if fresh:
                self._look_t = now
        p = self._step(frame, now, fresh)
        self.offer = bool(p.keep or p.lt)
        return p

    # -- helpers
    def _go(self, step, now: float) -> None:
        self._step, self._t, self._first, self._best = step, now, None, {}

    def _end(self, ok: bool, why: str) -> Pads:
        self.done, self.ok, self.why = True, ok, why
        return Pads()

    def _look(self, frame: np.ndarray, area) -> Seen:
        f = signs.fit(frame)
        seen = signs.look(f, area)
        if self.what == "partner_kiss" and "X" in seen:
            near = signs.beside(f, seen.at["X"])
            seen.best["heart"] = near.best.get("heart", 0.0)
            if "heart" in near:
                seen.at["heart"] = near.at["heart"]
        for n, v in seen.best.items():
            self._best[n] = max(self._best.get(n, 0.0), v)
        return seen

    def _twice(self, there: bool, now: float) -> bool:
        """The signs are there now, and were there in a picture before this one, without a gap in between."""
        if not there:
            self._first = None
        elif self._first is None:
            self._first = now
        else:
            return now - self._first >= AGAIN_S
        return False

    def _missing(self, names) -> str:
        order = [n for n in signs.LABELS if n in names]
        text = Seen(best=self._best).text(*order).replace(" not seen", "")
        return f"best likeness {text}; it takes {signs.DISC_MIN:.2f} to {signs.SYMBOL_MIN:.2f}, clearly ahead of the others"

    # -- the partner menu
    def _before_menu(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        if not fresh:
            return Pads() if now - self._t < FIND_S else self._end(False, "no new picture came")
        seen = self._look(frame, signs.ANYWHERE)
        if "Y" in seen and ("A" in seen or "X" in seen):
            return self._end(False, "button signs like those of the partner menu were already on the screen, so nothing "
                             "was pressed: close what is open (B) first")
        self._go(self._menu, now)
        return Pads(keep=MENU_KEY)

    def _read(self, frame: np.ndarray) -> Seen:
        """Look at the open menu; ``_words`` is what it says beside its buttons."""
        seen = self._look(frame, signs.ANYWHERE)
        self._words = menu_words(signs.fit(frame), seen)
        return seen

    def _menu(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        button, wanted = MENU[self.what]
        if fresh:
            seen = self._read(frame)
            word = self._words.get(button)
            if self.what == "partner_switch":  # R1 stands between the two faces whatever else the menu says
                x, y = seen.at.get("RB", (0, 0))[:2]
                corner = x > CORNER[0] * signs.SIZE[0] and y > CORNER[1] * signs.SIZE[1]
                there = (corner or bool(self._words)) and now - self._t >= SWITCH_S - AGAIN_S
                said = "R1" if corner else next((w.text for w in self._words.values()), "")
            else:
                there = word is not None and word.lit and word.text in wanted
                said = word.text if word else ""
            if self._twice(there, now):
                self.log.append(f'Partner menu: "{said}" - pressing {signs.LABELS[button]}.')
                self._go(self._after, now)
                return Pads(keep=MENU_KEY, press=button, hold=SWITCH_HOLD_S if button == "RB" else TAP_S)
            backup = self.what == "partner_meet" and word is not None and word.text == "CALL FOR BACKUP"
            if backup and not self._put_away and now - self._t > MENU_S / 3:
                self.log.append('Partner menu: "CALL FOR BACKUP" - putting the weapon away first.')
                self._put_away = True
                self._go(self._no_weapon, now)
                return Pads()
        if now - self._t > MENU_S:
            return self._end(False, self._why_not(button))
        return Pads(keep=MENU_KEY)

    def _why_not(self, button: str) -> str:
        word = self._words.get(button)
        if word is not None and not word.lit:
            return f'"{word.text}" is grey in the partner menu, so it cannot be chosen now: wait a little'
        if self.what == "partner_meet" and word is not None and word.text == "CALL FOR BACKUP":
            return 'the partner menu still says "CALL FOR BACKUP" instead of "MEET UP", so nothing was pressed: put the weapon away'
        if self._words:
            apart = next(iter(self._words.values())).text in APART
            offered = ", ".join(f'"{w.text}"' for w in self._words.values())
            if apart != (self.what in ("partner_message", "partner_meet")):
                return f"the partner menu offers something else ({offered}): " + (
                    "your partner is not with you" if apart else "you are together already")
            return f"the partner menu says {offered}, but not what was wanted, so nothing was pressed"
        return ("the words in the partner menu were not recognised, so nothing was pressed in it "
                f"({self._missing({button})}). If it is still open, close it with B")

    def _no_weapon(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        """The menu closes first, then L1 puts the weapon away, then the menu is looked at from the start."""
        t = now - self._t
        if t < 0.4:
            return Pads()
        if self._first is None:
            self._first = now
            return Pads(press="LB", hold=TAP_S)
        if t > 0.4 + PUT_AWAY_S:
            self._go(self._before_menu, now)
        return Pads()

    def _met(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        """After "meet up": the partner may already be here, and then the same button means the opposite. Only looks."""
        if now - self._t < AGAIN_MENU_S:
            self._words = {}
            return Pads()
        if fresh:
            self._read(frame)
            if self._twice(bool(self._words), now):
                if next(iter(self._words.values())).text not in APART:
                    return self._end(True, '"meet up" was pressed, and the partner is with you already')
                word = self._words.get("Y")
                if word is not None and word.text == "MEET UP" and word.lit:
                    return self._end(False, '"meet up" was pressed, but the menu still offers it: the game may have missed it')
                return self._end(True, '"meet up" was pressed; the partner is on the way')
        if now - self._t > AGAIN_MENU_S + MENU_S:
            return self._end(True, '"meet up" was pressed; the menu could not be read afterwards, so look where the partner is')
        return Pads(keep=MENU_KEY)

    # -- beside the partner
    def _find(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        if fresh and self._twice("LT" in self._look(frame, signs.PERSON_AREA), now):
            self._sign_t = now
            self._go(self._list, now)
            return Pads(lt=1.0)
        if now - self._t > FIND_S:
            return self._end(False, "no L2 sign was recognised, so nothing was pressed: stand right beside your partner "
                             f"and turn the camera to them ({self._missing({'LT'})})")
        return Pads()

    def _list(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        button, need = PERSON[self.what]
        if fresh:
            seen = self._look(frame, signs.PERSON_AREA)
            if "LT" in seen:
                self._sign_t = now
            if self._twice(need <= seen.at.keys(), now):
                self.log.append(f"Partner: {seen.text(*(n for n in signs.LABELS if n in need))} - pressing "
                                f"{signs.LABELS[button]}.")
                self._go(self._hands if button == "RT" else self._after, now)
                return Pads(lt=1.0, rt=1.0) if button == "RT" else Pads(lt=1.0, press=button, hold=TAP_S)
        if now - self._sign_t > GONE_S:
            return self._end(False, "the L2 sign went away, so nothing was pressed: your partner may have turned or walked on")
        if now - self._t > LIST_S:
            return self._end(False, f"the L2 list did not show what was wanted, so nothing was pressed ({self._missing(need)})")
        return Pads(lt=1.0)

    def _after(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        """What was held stays down until the tap is over."""
        if now - self._t < (SWITCH_HOLD_S if self.what == "partner_switch" else TAP_S) + AFTER_S:
            return Pads(keep=MENU_KEY) if self.what in MENU else Pads(lt=1.0)
        if self.what == "partner_meet":
            self._go(self._met, now)
            return Pads()
        return self._end(True, "the button was pressed; look whether the game did it")

    def _hands(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        t = now - self._t
        if t < HANDS_S:
            return Pads(lt=1.0, rt=1.0)
        if now - self._new_t > FROZEN_S:
            return self._end(False, "no new picture came while walking hand in hand, so everything was let go")
        if t - HANDS_S >= self._seconds:
            return self._end(True, f"walked for {self._seconds:.0f} s with R2 held; look whether they still hold hands "
                             "(a narrow door ends it)")
        x, y = self._stick
        if max(abs(x), abs(y)) > 0.2:
            return Pads(rt=1.0, lx=x, ly=y)
        return Pads(rt=1.0, ly=WALK, follow=True)
