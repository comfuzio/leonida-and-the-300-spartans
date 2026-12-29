"""Button signs and small symbols in the game's prompts, found with drawn pictures of them.

Only the Square prompt (defence.py) was measured in GTA VI. All other signs here are drawn after it or after what a
player described, and nobody has compared them with a picture of the game yet. So everything is made to say "not
seen" when in doubt, and whoever uses it presses nothing then. The names are the pad's: A = Cross, B = Circle,
X = Square, Y = Triangle, LB / RB = L1 / R1, LT / RT = L2 / R2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import defence
from capture import middle_16_9

SIZE = (1536, 864)  # every picture is brought to this size first: in a smaller one L1 and L2 look the same
U = SIZE[0] / 1024  # sizes below are for a picture 1024 wide, like everywhere in Leonida

# ---- ASSUMPTIONS: not measured in the game, to be corrected with the first real pictures ----
# Areas are fractions of the picture: x0, y0, x1, y1.
ANYWHERE = (0.0, 0.08, 1.0, 1.0)  # below the compass bar; the minimap is left out
MINIMAP = (0.0, 0.74, 0.25, 1.0)
PERSON_AREA = (0.35, 0.25, 1.0, 1.0)  # a person's L2 sign and list; "STAFF MEMBER L2" stands at the bottom right
SCALES = (0.85, 0.93, 1.0, 1.1, 1.2)  # signs in a menu may be a little smaller or larger than the Square prompt
PLATE_W, PLATE_H = 19, 14  # L1, L2, R1, R2: dark letters on a white plate with a dark rim, like R1 in scan.py
ROW = 18  # a symbol belongs to a button when it is at most this much higher or lower ...
BESIDE = 330  # ... and at most this far beside it
SYMBOLS = (11, 14, 18)  # widths of a heart or a padlock; both filled and brighter than what is behind them
# ---- how sure it has to be ----
DISC_MIN, PLATE_MIN, SYMBOL_MIN = 0.72, 0.72, 0.78  # likeness; 0.72 is what defence.py measured for Square
LETTERS_MIN = 0.55  # the letters on a plate without the plate: their font is not known
MARGIN = 0.05  # and so much more like this sign than like any other
FIRST = 0.45  # likeness with the mean of the symbols, to find the places worth a closer look
PLACES = 14
AROUND = 130  # it is darker than this round a sign
WHITE, SPOTS = (210, 150), 100  # white spots with something dark round them; the brighter one leaves out a grey ring


@dataclass
class Pads:
    """What a small state machine (couple.py, workout.py) wants from the pad now. All of it is let go when the
    next answer does not ask for it any more."""
    lt: float = 0.0
    rt: float = 0.0
    lx: float = 0.0
    ly: float = 0.0
    keep: str = ""  # this button stays down
    press: str = ""  # tap this button now ...
    hold: float = 0.1  # ... for so long
    follow: bool = False  # turn the camera towards the destination
    rx: float = 0.0  # or like this
    ry: float = 0.0


@dataclass
class Seen:
    """Signs that were recognised: name -> x, y, likeness."""
    at: dict[str, tuple[int, int, float]] = field(default_factory=dict)
    best: dict[str, float] = field(default_factory=dict)  # also of what was not sure enough, for the log
    every: list[tuple[str, int, int, float]] = field(default_factory=list)  # all of them, also two of the same button

    def buttons(self) -> list[tuple[str, int, int, float]]:
        """Every button sign once. Where two were seen in one place, only the clearly likelier one counts."""
        out: list[tuple[str, int, int, float]] = []
        for s in sorted(self.every, key=lambda s: -s[3]):
            same = [i for i, o in enumerate(out) if math.hypot(o[1] - s[1], o[2] - s[2]) < 9 * U]
            if not same:
                out.append(s)
            elif out[same[0]][0] != s[0] and out[same[0]][3] - s[3] < MARGIN:
                out[same[0]] = ("", *out[same[0]][1:])  # not clear which one
        return [s for s in out if s[0]]

    def __contains__(self, name: str) -> bool:
        return name in self.at

    def text(self, *names: str) -> str:
        """For the log: how near it was, so that the limits can be corrected."""
        return ", ".join(f"{LABELS[n]} {'seen' if n in self.at else 'not seen'} ({self.best.get(n, 0.0):.2f})" for n in names)


LABELS = {"A": "Cross", "B": "Circle", "X": "Square", "Y": "Triangle", "LB": "L1", "RB": "R1", "LT": "L2", "RT": "R2",
          "heart": "heart", "lock": "padlock"}
_BIG = 8  # drawn so much larger, then made small
DISC = 25  # width of a disc in SIZE: 17 * U, odd


def _disc(kind: str) -> np.ndarray:
    """A white disc with the button's symbol, without the ring that only some prompts have."""
    if kind == "X":
        m = defence._icon(U)
        mid, r = m.shape[0] // 2, DISC // 2
        return m[mid - r:mid + r + 1, mid - r:mid + r + 1]
    n = 17 * _BIG
    m, c, dark = np.full((n, n), 15, np.uint8), n // 2, round(1.6 * _BIG)
    cv2.circle(m, (c, c), int(7.3 * _BIG), 255, -1)
    if kind == "A":
        d = int(3.4 * _BIG)
        cv2.line(m, (c - d, c - d), (c + d, c + d), 20, dark)
        cv2.line(m, (c - d, c + d), (c + d, c - d), 20, dark)
    elif kind == "B":
        cv2.circle(m, (c, c), int(3.9 * _BIG), 20, dark)
    elif kind == "Y":
        r = 4.7 * _BIG
        pts = [(c + r * math.sin(a), c + 0.1 * r - r * math.cos(a)) for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
        cv2.polylines(m, [np.array(pts, np.int32)], True, 20, dark)
    return cv2.resize(m, (DISC, DISC), interpolation=cv2.INTER_AREA)


def _plate(text: str, font: str | int = 700) -> np.ndarray:
    """``font``: how thick OpenCV's own font is, or "pillow" for the other one that needs no file."""
    w, h = PLATE_W * _BIG, PLATE_H * _BIG
    m, r, edge = np.full((h, w), 15, np.uint8), 3 * _BIG, 2 * _BIG
    cv2.rectangle(m, (edge + r, edge), (w - edge - r, h - edge), 255, -1)
    cv2.rectangle(m, (edge, edge + r), (w - edge, h - edge - r), 255, -1)
    for x in (edge + r, w - edge - r):
        for y in (edge + r, h - edge - r):
            cv2.circle(m, (x, y), r, 255, -1)
    if text:
        ink = np.zeros_like(m)
        if font == "pillow":
            page = Image.fromarray(ink)
            ImageDraw.Draw(page).text((2 * _BIG, _BIG), text, fill=255, font=ImageFont.load_default(9.5 * _BIG),
                                      stroke_width=_BIG // 3)
            ink = np.asarray(page)
        else:
            cv2.putText(ink, text, (2 * _BIG, h - 3 * _BIG), 255, cv2.FontFace("sans"), 9 * _BIG, font)
        x, y, tw, th = cv2.boundingRect(ink)
        m[np.roll(ink, ((h - th) // 2 - y, (w - tw) // 2 - x), (0, 1)) > 127] = 20
    return cv2.resize(m, (round(PLATE_W * U), round(PLATE_H * U)), interpolation=cv2.INTER_AREA)


def _symbol(kind: str) -> np.ndarray:
    n = 18 * _BIG
    m, u = np.full((n, n), 30, np.uint8), n / 18
    if kind == "heart":
        t = np.linspace(0, 2 * math.pi, 80)
        x, y = 16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        cv2.fillPoly(m, [np.stack([n / 2 + x * 0.47 * u, n / 2 - (y + 2.5) * 0.47 * u], 1).astype(np.int32)], 235)
    elif kind == "lock":
        cv2.ellipse(m, (n // 2, int(7.5 * u)), (int(3.6 * u), int(4.6 * u)), 0, 180, 360, 235, int(1.9 * u))
        cv2.rectangle(m, (int(3.2 * u), int(7.6 * u)), (int(14.8 * u), int(16.2 * u)), 235, -1)
    elif kind == "dot":
        cv2.circle(m, (n // 2, n // 2), int(7.2 * u), 235, -1)
    else:
        cv2.rectangle(m, (int(2.5 * u), int(2.5 * u)), (int(15.5 * u), int(15.5 * u)), 235, -1)
    return cv2.resize(m, (round(18 * U),) * 2, interpolation=cv2.INTER_AREA)


def _scaled(pictures: dict[str, np.ndarray], factors) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
    out = []
    for k in factors:
        one = {n: cv2.resize(p, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
               for n, p in pictures.items()}
        out.append((np.mean(list(one.values()), axis=0).astype(np.uint8), one))
    return out


# "" is a sign that nobody asks for: an empty disc, dot or box must not pass for the symbol that is most like it.
_blank = np.full((17 * _BIG,) * 2, 15, np.uint8)
cv2.circle(_blank, (17 * _BIG // 2,) * 2, int(7.3 * _BIG), 255, -1)
_DISCS = _scaled({**{k: _disc(k) for k in "ABXY"}, "": cv2.resize(_blank, (DISC, DISC), interpolation=cv2.INTER_AREA)}, SCALES)
_PLATES = _scaled({"": _plate(""), **{name + " " * i: _plate(LABELS[name], font) for name in ("LB", "LT", "RB", "RT")
                                      for i, font in enumerate((700, 400, "pillow"))}}, SCALES)
_SYMBOLS = _scaled({"heart": _symbol("heart"), "lock": _symbol("lock"), "": _symbol("dot"), " ": _symbol("box")},
                   [w / 18 for w in SYMBOLS])


# What is outside the disc does not count: some prompts have a ring there.
_ROUND = (np.hypot(*np.mgrid[-(DISC // 2):DISC // 2 + 1, -(DISC // 2):DISC // 2 + 1]) <= 8.3 * U).astype(np.float32)


def fit(frame: np.ndarray) -> np.ndarray:
    frame = middle_16_9(frame)  # ultrawide: squeezed, no sign would look like itself
    if (frame.shape[1], frame.shape[0]) == SIZE:
        return frame
    return cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)


def _like(part: np.ndarray, t: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, int, int]:
    """The best place for one drawn sign in a small part of the picture: likeness, x, y."""
    res = cv2.matchTemplate(part, t, cv2.TM_CCOEFF_NORMED, mask=mask)
    res[~np.isfinite(res)] = -1  # nothing but one colour there
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return float(score), x, y


def _classify(part: np.ndarray, x0: int, y0: int, sizes: list[dict[str, np.ndarray]], limit: float, seen: Seen,
              rim: int = 0, mask: np.ndarray | None = None) -> None:
    """Which sign is in this small part of the picture? ``sizes``: the signs in every size that comes into question.
    ``rim``: so much of the edge is the same on all plates; the letters inside are compared once more without it."""
    tried = []  # for each size: name -> how sure (this is compared with the others), x, y of its middle
    for one in sizes:
        blank, found = 0.0, {}
        th, tw = next(iter(one.values())).shape
        if part.shape[0] < th or part.shape[1] < tw:
            continue
        m = None if mask is None else cv2.resize(mask, (tw, th))
        for n, t in one.items():
            score, x, y = _like(part, t, m)
            name = n.strip()  # "LT" and "LT " are the same sign in other letters
            if not name:
                blank = max(blank, score)
                continue
            if rim:
                if score < limit:
                    continue
                score, middle = 0.0, tw // 2  # the letter and the number apart: L1 and L2 are half the same
                for left, right in ((rim - 1, middle + 1), (middle - 1, tw - rim + 1)):
                    spot = part[max(0, y + rim - 3):y + th - rim + 3, max(0, x + left - 3):x + right + 3]
                    score += 0.5 * max(0.0, _like(spot, t[rim:-rim, left:right])[0])
            seen.best[name] = max(seen.best.get(name, 0.0), score)
            if score > found.get(name, (0.0,))[0]:
                found[name] = (score, x + tw // 2, y + th // 2)
        if found:
            name = max(found, key=lambda n: found[n][0])
            rest = max([v[0] for n, v in found.items() if n != name] + ([] if rim else [blank]), default=0.0)
            tried.append((*found[name], name, rest))
    if not tried:
        return
    score, x, y, name, rest = max(tried)
    if rim and any(t[3] != name and score - t[0] < MARGIN for t in tried):
        return  # in another size the letters look like another button
    if score < (LETTERS_MIN if rim else limit) or score - rest < MARGIN:
        return
    seen.every.append((name, int(x0 + x), int(y0 + y), score))
    if name not in seen.at or score > seen.at[name][2]:
        seen.at[name] = (int(x0 + x), int(y0 + y), score)


def look(f: np.ndarray, area=ANYWHERE) -> Seen:
    """The button signs in this part of a picture that ``fit`` has made."""
    w, h = SIZE
    x0, y0, x1, y1 = int(area[0] * w), int(area[1] * h), int(area[2] * w), int(area[3] * h)
    g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    g[max(0, int(MINIMAP[1] * h) - y0):, :max(0, int(MINIMAP[2] * w) - x0)] = 0
    seen = Seen()
    if int(g.max()) < 200:  # the signs are white
        return seen
    # White spots of about the right size; comparing the whole picture took 140 ms, this takes a few.
    spots = []
    for level in WHITE:
        white = cv2.morphologyEx((g >= level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))  # Square cuts its disc
        sizes = cv2.connectedComponentsWithStats(white, connectivity=4)[2][1:]
        spots += sizes[(np.abs(sizes[:, 2] - 17 * U) <= 9 * U) & (np.abs(sizes[:, 3] - 15 * U) <= 7 * U)
                       & (sizes[:, 4] > 0.25 * sizes[:, 2] * sizes[:, 3])][:SPOTS].tolist()
    for bx, by, bw, bh, _area in spots:
        out = g[max(0, by - 2):by + bh + 2, max(0, bx - 2):bx + bw + 2]
        if np.median(np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])) > AROUND:
            continue
        for sets, limit, rim, wide, high in ((_DISCS, DISC_MIN, 0, 14.6 * U, 14.6 * U),
                                             (_PLATES, PLATE_MIN, round(3 * U), (PLATE_W - 4) * U, (PLATE_H - 4) * U)):
            sizes = [one for k, (_, one) in zip(SCALES, sets) if abs(bw - wide * k) <= 3 * U and abs(bh - high * k) <= 3 * U]
            if sizes:
                r = int(13 * U * SCALES[-1])
                x, y = max(0, bx + bw // 2 - r), max(0, by + bh // 2 - r)
                _classify(g[y:by + bh // 2 + r, x:bx + bw // 2 + r], x0 + x, y0 + y, sizes, limit, seen, rim,
                          None if rim else _ROUND)
    return seen


def beside(f: np.ndarray, spot: tuple[int, int, float]) -> Seen:
    """A heart or a padlock in the same line as a button sign."""
    x, y = spot[:2]
    far, row, own = int(BESIDE * U), int(ROW * U), int(12 * U)
    x0, y0 = max(0, x - far), max(0, y - row)
    part = f[y0:y + row + 1, x0:x + far].max(2)  # the brightest channel: the heart may be red
    x_in = x - x0
    part[:, max(0, x_in - own):x_in + own + 1] = 30  # the button itself
    seen = Seen()
    for mean, one in _SYMBOLS:
        th, tw = mean.shape
        if part.shape[0] < th or part.shape[1] < tw:
            continue
        res = cv2.matchTemplate(part, mean, cv2.TM_CCOEFF_NORMED)
        res[~np.isfinite(res)] = 0  # nothing but one colour there
        for _ in range(PLACES):
            _, score, _, (px, py) = cv2.minMaxLoc(res)
            if score < FIRST:
                break
            res[max(0, py - th // 2):py + th // 2 + 1, max(0, px - tw // 2):px + tw // 2 + 1] = 0
            sx, sy = max(0, px - 3), max(0, py - 3)
            _classify(part[sy:py + th + 3, sx:px + tw + 3], x0 + sx, y0 + sy, [one], SYMBOL_MIN, seen)
    return seen
