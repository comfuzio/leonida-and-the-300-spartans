"""Jason and Lucia as a couple in GTA VI: the partner menu, and what they do together.

Tried by hand on a PS5 (December 2026). Holding D-pad right shows the partner menu. While they are apart it offers
Square = check in (a message) and Triangle = meet up; together it offers Cross = "You drive" and Triangle = split up;
R1 changes to the other one. Beside the partner, holding L2 while looking at them offers Square = a kiss (a heart),
Cross = chat and R2 = hold hands; then L2 is let go and R2 stays down while walking.

Without such an offer Square is a punch, and L2 or R2 take a weapon out. So nothing here is pressed on a guess: the
signs have to be seen in two new pictures, the button goes down on the second one, and a sign that is not recognised
means that nothing happens and the AI is told. How the signs look and where they stand is assumed: see signs.py.
"""

from __future__ import annotations

import numpy as np

import signs
from signs import Pads, Seen

MENU_KEY = "DPAD_RIGHT"
MENU = {  # what to press in the partner menu -> which signs it has to show, and which it must not
    "partner_message": ("X", {"X", "Y"}, {"A"}),
    "partner_meet": ("Y", {"X", "Y"}, {"A"}),
    "partner_drive": ("A", {"A", "Y"}, {"X"}),
    "partner_split": ("Y", {"A", "Y"}, {"X"}),
    "partner_switch": ("RB", {"RB", "Y"}, set()),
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
GONE_S = 0.5  # the L2 sign is gone for so long: the partner has turned away
HANDS_S = 0.8  # L2 and R2 together, until they hold hands
FROZEN_S = 1.5  # no new picture for so long while walking: stop
WALK = 0.6  # how far the stick is pushed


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

    def _menu(self, frame: np.ndarray, now: float, fresh: bool) -> Pads:
        button, need, never = MENU[self.what]
        if fresh:
            seen = self._look(frame, signs.ANYWHERE)
            there = need <= seen.at.keys() and not never & seen.at.keys()
            if self.what == "partner_switch":
                there = there and ("A" in seen or "X" in seen)
            if self._twice(there, now):
                self.log.append(f"Partner menu: {seen.text(*sorted(need))} - pressing {signs.LABELS[button]}.")
                self._go(self._after, now)
                return Pads(keep=MENU_KEY, press=button, hold=TAP_S)
            other = {"A", "Y"} if "X" in need else {"X", "Y"}
            if never and never <= seen.at.keys() and other <= seen.at.keys() and not need <= seen.at.keys() \
                    and now - self._t > MENU_S / 2:
                return self._end(False, "the partner menu offers something else: " + (
                    "you are together already" if "X" in need else "your partner is not with you"))
        if now - self._t > MENU_S:
            return self._end(False, "the partner menu was not recognised, so nothing was pressed in it "
                             f"({self._missing(need)}). If it is still open, close it with B")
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
        if now - self._t < TAP_S + AFTER_S:
            return Pads(keep=MENU_KEY) if self.what in MENU else Pads(lt=1.0)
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
