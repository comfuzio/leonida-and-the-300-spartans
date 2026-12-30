"""Other people get violent: what the picture says about it, and which buttons help.

Learned by hand in GTA VI on a PS5 (December 2026). When somebody pulls the character out of a vehicle or holds
them down, a Square prompt with a ring hangs over them, and pressing Square quickly breaks free: also from a
police officer. Left alone for a few seconds, it ends with an arrest or on the road in front of a car. While
the police are after the character, the compass bar turns thick and flashes red and blue.
"""

from __future__ import annotations

import cv2
import numpy as np

from capture import middle_16_9, width_16_9

W = 1024  # the prompt was measured in a picture this wide
R = 11  # radius of its outer ring there


def _icon(k: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """The Square button as the game draws it: a white disc with a dark square outline on it."""
    n = 2 * R + 3
    big, m = 8, np.full((n * 8, n * 8), 15, np.uint8)
    mid = (n * big // 2,) * 2
    cv2.circle(m, mid, int(10.6 * big), 180, 2 * big)
    cv2.circle(m, mid, int(7.3 * big), 255, -1)
    for half, colour in ((4.6, 20), (3.0, 255)):
        a, b = int(mid[0] - half * big), int(mid[0] + half * big)
        cv2.rectangle(m, (a, a), (b, b), colour, -1)
    return cv2.resize(m, (round(n * k),) * 2, interpolation=cv2.INTER_AREA)


_SQUARE = _icon()


def struggle_prompt(frame: np.ndarray) -> float:
    """How surely a Square prompt hangs in the middle of the scene (0..1): somebody is pulling the
    character out of the vehicle or holding them."""
    h, w = frame.shape[:2]
    wide = width_16_9(frame)
    part = frame[int(0.15 * h):int(0.85 * h), int(0.15 * w):int(0.85 * w)]
    g = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    if wide != W:
        g = cv2.resize(g, None, fx=W / wide, fy=W / wide, interpolation=cv2.INTER_AREA)
    if int(g.max()) < 200:
        return 0.0
    return max(0.0, float(cv2.minMaxLoc(cv2.matchTemplate(g, _SQUARE, cv2.TM_CCOEFF_NORMED))[1]))


WANTED_BAR = (0.352, 0.0295, 0.646, 0.0365)  # GTA VI's compass bar, as fractions of the picture


def police_bar(frame: np.ndarray, bar=WANTED_BAR) -> bool:
    """The police are after the character: the thin grey compass bar turns thick and flashes red and blue.
    False for the moment in between, when it is purple: see ``Police``."""
    frame = middle_16_9(frame)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bar
    top, low = int(y0 * h), max(int(y0 * h) + 2, int(y1 * h))
    x0, x1 = int(x0 * w), int(x1 * w)

    def share(rows: np.ndarray, hue: tuple[int, int]) -> float:
        hsv = cv2.cvtColor(rows, cv2.COLOR_BGR2HSV).astype(int)
        turned = (hsv[..., 0] + 20) % 180  # red lies at both ends of the scale: 0-24 here
        return float(((turned >= hue[0]) & (turned <= hue[1]) & (hsv[..., 1] > 110) & (hsv[..., 2] > 110)).mean())

    gap = low - top
    for hue in ((13, 24), (125, 136)):  # red, blue
        if share(frame[top:low, x0:x1], hue) > 0.85:
            # A blue sky or a menu has the same colour above and below the bar.
            above = frame[max(0, top - 3 * gap):max(1, top - 2 * gap), x0:x1]
            below = frame[low + 2 * gap:low + 3 * gap, x0:x1]
            return min(share(above, hue), share(below, hue)) < 0.5
    return False


PROMPT = 0.72  # recorded: 0.73-0.92 with the prompt, at most 0.66 in the game without
HELD_S = 0.6  # the prompt flickers while somebody moves in front of it
MASH_S = 0.11  # one press of Square this often
GIVE_UP_S = 15.0  # nobody holds on that long: it is something else, so stop pressing
BARS, BARS_S = 3, 0.08  # so many pictures over so long show the bar: the police
CALM_S = 4.0  # the bar is purple or hidden for a moment again and again


class Danger:
    """Is somebody holding the character, and are the police after them? Fed with every frame."""

    def __init__(self) -> None:
        self.held = self.wanted = False
        self._prompt_t = self._bar_t = float("-inf")
        self._held_since = float("-inf")
        self._bars, self._bars_since = 0, 0.0

    def after_them(self, now: float) -> bool:
        """The police, as far as it is known now: what was seen before a pause is old."""
        return self.wanted and now - self._bar_t < CALM_S

    def update(self, now: float, frame: np.ndarray, watch_prompt: bool = True, offer: bool = False) -> str | None:
        """-> "held", "free", "police", "calm" when that has just begun, else None. ``watch_prompt``: in quiet
        moments on foot a Square prompt is an offer (sleep, sit down), not a struggle. ``offer``: it certainly is one
        now (couple.py), and pressing it quickly would be punches."""
        if police_bar(frame):
            if now - self._bar_t >= CALM_S:
                self._bars, self._bars_since = 0, now
            self._bars += 1
            self._bar_t = now
        again = now - self._prompt_t < 15.0  # who has just been shaken off may grab again
        if not offer and (watch_prompt or again or self.wanted) and struggle_prompt(frame) > PROMPT:
            if now - self._prompt_t >= HELD_S:
                self._held_since = now
            self._prompt_t = now
        held = now - self._prompt_t < HELD_S
        held = held and now - self._held_since < GIVE_UP_S
        if held != self.held:
            self.held = held
            return "held" if held else "free"
        wanted = now - self._bar_t < CALM_S and (
            self.wanted or (self._bars >= BARS and now - self._bars_since >= BARS_S))
        if wanted != self.wanted:
            self.wanted = wanted
            return "police" if wanted else "calm"
        return None
