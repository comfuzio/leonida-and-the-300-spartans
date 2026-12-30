"""Reads GTA VI's little pop-ups about the criminal profile: psycho, violent, hardened, professional.

What is known comes from a description: psycho is grey with red eyes, violent is purple. How the other two look, whether a
word stands beside the icon and where on the screen it appears is NOT known here, so ``popup`` draws a guess, and counting is
off until real pictures have been compared with it. A pop-up only counts when its word can be read and, for the two icons
whose colour is known, the icon beside it has that colour. Reading presses nothing.
"""

from __future__ import annotations

import cv2
import numpy as np

from capture import middle_16_9
from criminal_profile import ORDER
from menutext import fits, read
from reflexes import Sure

W, H = 1280, 720  # looked at in this size
AREA = (0.62, 0.05, 1.0, 0.60)  # left, top, right, bottom: where to look; a guess
LIKE = 0.85  # how well the word has to fit
EVERY_S, SOON_S = 0.3, 0.06  # looked at so often, and as often as this once something was there
GONE_S = 1.5  # not seen for so long: the next one is another one


def _lines(g: np.ndarray):
    """Bright words: x, y, width, height."""
    mask = cv2.dilate((g > 150).astype(np.uint8), np.ones((3, 13), np.uint8))
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if 9 <= h <= 34 and w > 2.5 * h:
            yield int(x), int(y), int(w), int(h)


def _icon(part: np.ndarray) -> str:
    """"psycho" or "violent" by colour, "" for anything else."""
    if part.size == 0:
        return ""
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV).astype(int)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if ((hue > 122) & (hue < 162) & (sat > 90) & (val > 70)).mean() > 0.25:
        return "violent"
    red = ((hue < 9) | (hue > 171)) & (sat > 130) & (val > 90)
    grey = (sat < 60) & (val > 60) & (val < 215)
    if grey.mean() > 0.25 and 0.004 < red.mean() < 0.15:
        n, _, stats, middle = cv2.connectedComponentsWithStats(red.astype(np.uint8))
        eyes = sorted((middle[i] for i in range(1, n) if stats[i][4] >= 3), key=lambda m: m[0])
        if len(eyes) == 2 and abs(eyes[0][1] - eyes[1][1]) < 0.15 * part.shape[0] and eyes[1][0] - eyes[0][0] > 0.12 * part.shape[1]:
            return "psycho"
    return ""


def look(frame: np.ndarray) -> str:
    """The pop-up in this picture, or ""."""
    f = middle_16_9(frame)
    if f.shape[:2] != (H, W):
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA if f.shape[1] > W else cv2.INTER_LINEAR)
    x0, y0, x1, y1 = (round(v * s) for v, s in zip(AREA, (W, H, W, H)))
    part = f[y0:y1, x0:x1]
    g = part.min(2)
    found = set()
    for x, y, w, h in _lines(g):
        line = read(g[max(0, y - 4):y + h + 4, max(0, x - 2):x + w + 2])
        if line is None:
            continue
        name = max(ORDER, key=lambda n: fits(line.text, n.upper()))
        if fits(line.text, name.upper()) < LIKE or abs(len(line.text.replace(" ", "")) - len(name)) > 1:
            continue
        side = round(2.2 * h)  # the icon is left of the word
        mid = y + h // 2
        colour = _icon(part[max(0, mid - side // 2):mid + side // 2, max(0, x - round(1.3 * side)):max(0, x - 1)])
        if colour == name or name in ("hardened", "professional") and not colour:
            found.add(name)
    return found.pop() if len(found) == 1 else ""


class Watch:
    """Fed with every new picture -> a name, once for each pop-up."""

    def __init__(self) -> None:
        self._sure = {n: Sure(GONE_S) for n in ORDER}
        self._t, self._there = float("-inf"), False

    def see(self, frame: np.ndarray, now: float) -> str:
        if now - self._t < (SOON_S if self._there else EVERY_S):
            return ""
        self._t, name = now, look(frame)
        self._there = bool(name)
        new = [n for n, s in self._sure.items() if s.add(n == name, now)]
        return new[0] if new else ""
