"""Shooting ranges: the figures of the other ranges of Rodgers Ranch, besides the aliens and animals of range_targets.py.

* ``zombies``: five different characters with yellow-green skin, a thin light line round the whole figure, and any hat or hair.
* ``cops_and_robbers``: robbers by their striped shirt, and the police officers beside them, who are friends.
* ``robots``: the saloon, by day.

``Follower`` is for a live picture: fast, because it looks only around the figures it knows, and at everything twice a second.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import cv2
import numpy as np

from range_targets import HUD, H, Head, W, aliens, pool

RAYS = [math.radians(a) for a in (-20, 0, 25, 50, 75, 90, 105, 130, 155, 180, 200)]  # from the face to the line round the head

SKIN = 0.33  # share of the bright parts of the picture
DAY = 60.0  # all real zombies so far were seen by day; in weaker light nothing is sure


@dataclass(frozen=True)
class Figure:
    x: float  # the middle of the head
    y: float
    size: float  # half the width of the head
    fit: float  # 0 to 1
    sure: bool
    foe: bool = True  # False: a friend, never to be shot
    hidden: bool = False  # a friend of whom only a part looks out behind a robber


def _picture(frame: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == (H, W):
        return frame
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)


def _grey(frame: np.ndarray) -> np.ndarray:
    """The light of the picture. A picture that is this already stays as it is: working it out for every reader again takes time."""
    return frame if frame.ndim == 2 else cv2.cvtColor(_picture(frame), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _hidden(x: float, y: float) -> bool:
    return any(a <= x < c and b <= y < d for a, b, c, d in HUD)


def _cut(f: np.ndarray, box: tuple[int, int, int, int], room: int) -> tuple[np.ndarray, int, int]:
    """The part that has to be read for heads in ``box``: ``room`` is for the body below and the things around. -> picture, left, top"""
    x0, y0 = max(0, box[0] - room), max(0, box[1] - room)
    return f[y0:max(y0, box[3] + room), x0:max(x0, box[2] + room)], x0, y0


def _line_round(light: np.ndarray, x: float, y: float, near: float, far: float, least: float = 0.0) -> list[float | None]:
    """In every direction: how far away a thin light line is, with darker things on both sides of it."""
    h, w = light.shape
    r = np.arange(max(1.0, near - 3), far + 4, 0.5)
    out: list[float | None] = []
    for a in RAYS:
        xs, ys = x + r * math.cos(a), y - r * math.sin(a)
        if xs.min() < 0 or ys.min() < 0 or xs.max() > w - 2 or ys.max() > h - 2:
            out.append(None)
            continue
        p = cv2.remap(light, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        best = None
        for i in range(6, len(r) - 6):
            if near <= r[i] <= far and p[i] >= least and p[i] == p[i - 2:i + 3].max():
                rise = min(p[i] - p[i - 6:i - 2].min(), p[i] - p[i + 3:i + 7].min())
                if rise > 0.3 * p[i] + 6 and (best is None or rise > best[0]):
                    best = float(rise), float(r[i])
        out.append(best and best[1])
    return out


ROOM = 30  # so much around a face is enough for the line round the head


def _light(f: np.ndarray, x: float, y: float) -> np.ndarray:
    """How light it is around a face; only white counts in full, not leaves."""
    cut = f[max(0, int(y) - ROOM):int(y) + ROOM + 1, max(0, int(x) - ROOM):int(x) + ROOM + 1]
    low, high = cut.min(2), cut.max(2)
    return np.where(low > 0.66 * high, low, 0.5 * low).astype(np.float32)


def _middle(x: float, y: float) -> tuple[float, float]:
    """The same point in the part that ``_light`` cuts out."""
    return x - max(0, int(x) - ROOM), y - max(0, int(y) - ROOM)


def zombies(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Figure]:
    f = _picture(frame)
    bright = max(60.0, float(np.percentile(f[60:470:3, ::3].max(2), 95)))  # so that evening light counts too
    part, x0, y0 = _cut(f, box, 180)
    if not part.size:
        return []
    b, g, r = (c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(part, (3, 3), 0)))
    strong = np.minimum(g, r) - b  # how yellow-green: 88 to 112 on real zombies, plants and hay stay under 60 of 215
    skin = ((strong >= SKIN * bright) & (g >= 0.9 * r) & (g <= 1.15 * r)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, middle = cv2.connectedComponentsWithStats(skin, connectivity=8)
    parts = [(float(middle[i][0]) + x0, float(middle[i][1]) + y0, *(int(v) for v in stats[i][2:5])) for i in range(1, n) if stats[i][4] >= 6]
    out: list[Figure] = []
    for x, y, w, h, area in sorted(parts, key=lambda p: p[1]):  # from the top: what hangs under a head is an arm or a leg
        if not (box[0] <= x < box[2] and box[1] <= y < box[3]) or not (3 <= w <= 34 and 3 <= h <= 44 and area > 0.35 * w * h):
            continue
        if any(abs(o.x - x) < 3 * o.size and -o.size < y - o.y < 9 * o.size for o in out):
            continue
        around = [v for v in _line_round(_light(part, x - x0, y - y0), *_middle(x - x0, y - y0), 4, 22, 0.55 * float(g[int(y - y0), int(x - x0)])) if v is not None]
        if len(around) < 4:
            continue
        m = float(np.median(around))
        even = sum(0.5 * m - 1 < v < 1.6 * m + 1 for v in around) / len(RAYS)
        below = sum(p[4] for p in parts if 1.3 * m < p[1] - y < 8 * m and abs(p[0] - x) < 3.5 * m)
        fit = min(1.0, even + (0.25 if below >= 12 else 0.0))
        if not _hidden(x, y):
            out.append(Figure(x, y, m, fit, fit >= (0.78 if below >= 0.2 * m * m else 0.88) and below >= 12 and area >= 12 and w / h < 2 and m >= 5.5 and SKIN * bright >= DAY))
    return sorted(out, key=lambda o: (not o.sure, -o.fit))


BANDS = 5  # light and dark stripes of a robber's shirt that are always free
LOOK = 16.0  # the height of the drawn shirt in the shrunk picture
SHIRTS = tuple(round(16 * 1.12 ** i, 1) for i in range(16))  # heights to look for: 16 to 88


@cache
def shirt(height: float) -> np.ndarray:
    """The striped shirt from the front, drawn by us: stripes that bend a little down at both sides."""
    k = 8
    h, w = round(height * k), round(height * 0.62 * k)
    bend = 0.05 * h * (2 * np.arange(w, dtype=np.float32) / w - 1) ** 2
    wave = np.sin(2 * math.pi * BANDS / h * (np.arange(h, dtype=np.float32)[:, None] - bend))
    return cv2.resize(np.clip(wave * 3, -1, 1) * 100 + 120, (max(6, round(w / k)), round(h / k)), interpolation=cv2.INTER_AREA).astype(np.float32)


FLAT = 9.0  # less spread of the light than this is a flat area: it fits anything, so it counts as nothing
AROUND = 3  # a place found in the first look is measured in full so many points to each side
AT_ONCE = 6  # places in one multiplication: with more of them numpy would start threads of its own


class _Drawing:
    """A drawn figure of which only what lies in the mask counts, made ready for looking for it.

    The numbers are those of ``cv2.TM_CCOEFF_NORMED``: 1 is a perfect fit, 0 is none.
    """

    def __init__(self, pattern: np.ndarray, mask: np.ndarray | None = None) -> None:
        mask = np.ones_like(pattern) if mask is None else mask
        self.whole = bool(mask.min() == 1)
        self.size = pattern.shape
        self.both = mask * mask
        clean = self.both * (pattern - float((pattern * mask).sum() / mask.sum()))
        self.clean = clean / math.sqrt(float((clean * clean / np.maximum(self.both, 1e-9)).sum()))
        self.mask = mask / mask.sum()
        self.total, self.rest = float(self.both.sum()), float(self.clean.sum())
        self.shifted = [self._shift(a) for a in (self.clean, self.mask, self.both)]

    def _shift(self, a: np.ndarray) -> np.ndarray:
        """The same thing at all the places around, one in each column."""
        n = 2 * AROUND + 1
        out = np.zeros((self.size[0] + n - 1, self.size[1] + n - 1, n * n), np.float32)
        for i in range(n * n):
            out[i // n:i // n + self.size[0], i % n:i % n + self.size[1], i] = a
        return out.reshape(-1, n * n)

    def _fit(self, corr: np.ndarray, mean: np.ndarray, light: np.ndarray, square: np.ndarray) -> np.ndarray:
        inside = square + mean * (mean * self.total - 2 * light)
        fit = (corr - mean * self.rest) / np.sqrt(np.maximum(inside, 1.0))
        fit[inside < 1.0] = 0.0
        return fit

    def everywhere(self, small: np.ndarray) -> np.ndarray:
        """How well it fits at every place of a picture. With a mask, flat areas are not sorted out here but in ``around``."""
        small = small - 128.0  # small numbers keep the sums exact enough
        corr = cv2.matchTemplate(small, self.clean, cv2.TM_CCORR)
        if self.whole:  # sums over a rectangle are quicker
            h, w = self.size
            cut = np.s_[h // 2:h // 2 + corr.shape[0], w // 2:w // 2 + corr.shape[1]]
            mean = cv2.blur(small, (w, h))[cut]
            inside = cv2.sqrBoxFilter(small, cv2.CV_32F, (w, h), normalize=True)[cut]
            inside -= np.multiply(mean, mean, out=mean)
            flat = inside < FLAT
            corr /= np.sqrt(np.maximum(inside, FLAT, out=inside), out=inside)
            corr *= 1 / math.sqrt(self.total)
            corr[flat] = 0.0
            return corr
        mean, light = (cv2.matchTemplate(small, a, cv2.TM_CCORR) for a in (self.mask, self.both))
        return self._fit(corr, mean, light, cv2.matchTemplate(small * small, self.both, cv2.TM_CCORR))

    def around(self, small: np.ndarray, tops: np.ndarray, lefts: np.ndarray, least: float) -> list[tuple[float, int, int]]:
        """The best place around each of the given ones, if it fits at least ``least``: (fit, left, top)."""
        n = 2 * AROUND + 1
        h, w = self.size[0] + n - 1, self.size[1] + n - 1
        high, wide = small.shape
        if high < h or wide < w:
            small = cv2.copyMakeBorder(small, 0, max(0, h - high), 0, max(0, w - wide), cv2.BORDER_REPLICATE)
        tops = np.clip(tops - AROUND, 0, small.shape[0] - h)
        lefts = np.clip(lefts - AROUND, 0, small.shape[1] - w)
        points = (np.arange(h)[:, None] * small.shape[1] + np.arange(w)).ravel()
        flat, out = small.ravel(), {}
        for i in range(0, len(tops), AT_ONCE):
            a, b = tops[i:i + AT_ONCE], lefts[i:i + AT_ONCE]
            part = flat[(a * small.shape[1] + b)[:, None] + points] - 128.0
            corr, mean, light = (part @ k for k in self.shifted)
            fit = self._fit(corr, mean, light, (part * part) @ self.shifted[2])
            for row, best, top, left in zip(fit, fit.argmax(1), a, b):
                v, u = int(top) + int(best) // n, int(left) + int(best) % n
                if row[best] < least or v + self.size[0] > high or u + self.size[1] > wide:
                    continue
                if small[v:v + self.size[0], u:u + self.size[1]].var() >= FLAT:
                    out[u, v] = float(row[best])
        return [(fit, u, v) for (u, v), fit in out.items()]


def _halved(grey: np.ndarray) -> list[np.ndarray]:
    """The picture at half, a quarter and an eighth of the width and height, for the first looks: these steps are quick to make."""
    out = [grey]
    while len(out) < 4 and min(out[-1].shape) >= 16:
        out.append(cv2.resize(out[-1], (out[-1].shape[1] // 2, out[-1].shape[0] // 2), interpolation=cv2.INTER_AREA))
    return out


def _tops(sizes: list[np.ndarray], k: float, drawn: _Drawing, less: _Drawing, least: float, margin: float) -> list[tuple[float, int, int]]:
    """Where the picture, made ``k`` times as large, fits the drawing at least ``least`` and better than around: (fit, left, top).

    ``less`` is the same drawing made smaller. It says where it is worth looking in full; there a place may fit worse by ``margin``.
    """
    high, wide = round(sizes[0].shape[0] * k), round(sizes[0].shape[1] * k)
    if high <= drawn.size[0] or wide <= drawn.size[1]:
        return []
    ky, kx = round(drawn.size[0] / less.size[0]), round(drawn.size[1] / less.size[1])
    low, narrow = high // ky, wide // kx
    if low < less.size[0] or narrow < less.size[1]:
        return []
    start = next(p for p in reversed(sizes) if p.shape[0] >= low or p is sizes[0])
    more = k * sizes[0].shape[1] / start.shape[1]
    fit = less.everywhere(cv2.resize(start, None, fx=more / kx, fy=more / ky, interpolation=cv2.INTER_LINEAR))
    good = np.flatnonzero(fit >= least - margin)
    good = good[fit.ravel()[good] == cv2.dilate(fit, np.ones((3, 3), np.uint8)).ravel()[good]] if len(good) else good
    if not len(good):
        return []
    v, u = np.divmod(good, fit.shape[1])
    small = cv2.resize(sizes[0], None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return drawn.around(small, v * ky, u * kx, least)


@cache
def _drawn_shirt() -> tuple[_Drawing, _Drawing]:
    """The shirt of ``LOOK``, and a narrower one for the first look: its stripes are too thin to make it lower too."""
    pattern = shirt(LOOK)
    return _Drawing(pattern), _Drawing(cv2.resize(pattern, (pattern.shape[1] // 2, pattern.shape[0]), interpolation=cv2.INTER_AREA))


def _closer(grey: np.ndarray, x: float, y: float, height: float) -> tuple[float, float, float, float]:
    """Measures one place again in full detail: in the shrunk picture a stripe is only three points wide.

    It goes on from the best size until none is better, so that the head sits at the same height whatever size the search began with.
    """
    best = (0.0, x, y, height)
    for _ in range(4):
        new = _closer_once(grey, *best[1:])
        if new[0] <= best[0] + 0.002:
            break
        best = new
    return best


def _closer_once(grey: np.ndarray, x: float, y: float, height: float) -> tuple[float, float, float, float]:
    best = (0.0, x, y, height)
    for h in [height * 1.03 ** i for i in range(-4, 5)]:
        k = max(1.0, 36.0 / h)
        pattern = shirt(round(h * k, 1))
        a, b = 1.0 * h, 0.5 * h
        x0, y0 = max(0, int(x - b)), max(0, int(y - a))
        part = grey[y0:int(y + a) + 1, x0:int(x + b) + 1]
        part = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) if part.size else part
        if part.shape[0] <= pattern.shape[0] or part.shape[1] <= pattern.shape[1]:
            continue
        m = np.nan_to_num(cv2.matchTemplate(part, pattern, cv2.TM_CCOEFF_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
        _, fit, _, (u, v) = cv2.minMaxLoc(m)
        if fit > best[0]:
            best = (float(fit), x0 + (u + pattern.shape[1] / 2) / k, y0 + (v + pattern.shape[0] / 2) / k, h)
    return best


def stripes(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470), least: float = 0.45,
            heights: tuple[float, ...] = SHIRTS) -> list[tuple[float, float, float, float]]:
    """Places that look like the shirt: (fit, x, y of the middle, height)."""
    x0, y0, x1, y1 = box
    grey = _grey(frame)[y0:y1, x0:x1]
    pattern = shirt(LOOK)
    sizes = _halved(grey)

    def one(height: float) -> list[tuple[float, float, float, float]]:
        k = LOOK / height
        tops = _tops(sizes, k, *_drawn_shirt(), least, 0.09)
        return [(fit, x0 + (u + pattern.shape[1] / 2) / k, y0 + (v + pattern.shape[0] / 2) / k, height) for fit, u, v in tops]

    found = [c for part in pool().map(one, heights) for c in part]
    found.sort(reverse=True)

    def apart(places: list) -> list:
        out: list[tuple[float, float, float, float]] = []
        for c in places:
            if not any(abs(o[1] - c[1]) < 0.4 * max(o[3], c[3]) and abs(o[2] - c[2]) < 0.8 * max(o[3], c[3]) for o in out):
                out.append(c)
        return out

    whole = cv2.copyMakeBorder(grey, y0, 0, x0, 0, cv2.BORDER_REPLICATE)
    return apart(sorted(pool().map(lambda c: _closer(whole, *c[1:]), apart(found[:60])[:12]), reverse=True))


def _striped(grey: np.ndarray, x: float, y: float, h: float) -> bool:
    """Real stripes, and only on the body: boards and shutters go on to the left and right, black corners have none."""
    top, low = int(y - h / 2), int(y + h / 2) + 1

    def rows(a: float, b: float) -> np.ndarray:
        part = grey[max(0, top):low, max(0, int(a)):max(1, int(b))]
        line = part.mean(1) if part.size else np.zeros(max(1, low - top), np.float32)
        return line - cv2.blur(line[:, None], (1, max(3, round(2 * h / BANDS) | 1)))[:, 0]

    middle = rows(x - 0.2 * h, x + 0.2 * h)
    strong = float(middle.std())
    if strong < max(3.0, 0.07 * float(grey[max(0, top):low, max(0, int(x - 0.2 * h)):int(x + 0.2 * h) + 1].max(initial=0.0))):
        return False
    for side in (rows(x - 0.95 * h, x - 0.6 * h), rows(x + 0.6 * h, x + 0.95 * h)):
        if side.shape == middle.shape and side.std() > 0.3 * strong and float(np.corrcoef(side, middle)[0, 1]) > 0.6:
            return False
    return True


SURE, STAYS = 0.65, 0.58  # so well the shirt has to fit; and for a robber who was sure in the last picture, at the same place


def robbers(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470), heights: tuple[float, ...] = SHIRTS) -> list[Figure]:
    grey = _grey(frame)
    return [Figure(x, y - 0.95 * h, 0.2 * h, fit, fit >= SURE) for fit, x, y, h in stripes(grey, box, heights=heights) if not _hidden(x, y) and _striped(grey, x, y, h)]


TALL = 23.0  # the height of the drawn police officer (cap to belt) in the shrunk picture
FRIEND = 0.58  # lower than for robbers: a wrong friend costs one shot, a missed one costs points
CHEST = 3.3  # so many halves of a head's width below the middle of the head
HALF = 0.70  # for the visible half of an officer behind or beside a robber
OFFICERS = tuple(round(22 * 1.13 ** i, 1) for i in range(12))  # 22 to 84
_BODY = [(525, 58), (570, 58), (604, 70), (626, 110), (640, 160), (612, 200), (606, 238), (490, 238), (486, 200), (458, 160), (470, 110), (494, 70)]
_EDGES = ((26, 517, 577), (80, 488, 611), (100, 475, 621), (120, 467, 630), (145, 460, 637), (180, 471, 627))  # height, line left, line right

_EDGE = np.array(_EDGES, np.float32)
_WAY = np.array([-1, 1], np.float32)[None, :, None]
_STEP = np.arange(-34, 35, 4, dtype=np.float32)


@cache
def officer(height: float) -> tuple[np.ndarray, np.ndarray]:
    """A police officer from cap to belt, hands at the belt, drawn by us; and the mask of what counts."""
    k = 4

    def to(p: tuple[int, int]) -> list[int]:
        return [(p[0] - 450) * k, (p[1] + 12) * k]

    size = (252 * k, 200 * k)
    body = np.array([to(p) for p in _BODY], np.int32)
    pic, mask = np.full(size, 60, np.uint8), np.zeros(size, np.uint8)
    for layer, wide, line, fill in ((mask, 18, 255, 255), (pic, 10, 170, 45)):
        cv2.polylines(layer, [body], True, line, wide * k, cv2.LINE_AA)
        cv2.circle(layer, to((547, 26)), 30 * k, line, wide * k, cv2.LINE_AA)
        cv2.fillPoly(layer, [body], fill, cv2.LINE_AA)
        cv2.circle(layer, to((547, 26)), 27 * k, fill, -1, cv2.LINE_AA)
    cv2.ellipse(pic, to((547, 42)), (17 * k, 14 * k), 0, 0, 360, 120, -1, cv2.LINE_AA)  # face under the cap
    for x in (508, 574):
        cv2.circle(pic, to((x, 210)), 14 * k, 140, -1, cv2.LINE_AA)
    w, h = round(200 / 252 * height), round(height)
    return tuple(cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) for p in (pic, mask / 255.0))


@cache
def _drawn_officer() -> tuple[_Drawing, _Drawing]:
    """The officer of ``TALL``, and one half as large for the first look."""
    pattern, mask = officer(TALL)
    size = (round(pattern.shape[1] / 2), round(pattern.shape[0] / 2))
    less = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    return _Drawing(pattern, mask), _Drawing(cv2.resize(pattern * mask, size, interpolation=cv2.INTER_AREA) / np.maximum(less, 1e-3), less)


def _outlined(grey: np.ndarray, x: float, y: float, tall: float, side: slice = slice(None)) -> float:
    """How much of the light line round head and body is there, with dark cloth inside: 0 to 1. ``side``: only left or only right."""
    k = tall / 252
    rows = np.clip(np.rint(y + (_EDGE[:, 0] - 26) * k).astype(int), 0, H - 1)
    inside = np.median(grey[rows, max(0, int(x - 30 * k)):max(1, int(x + 30 * k) + 1)], axis=1)[:, None]
    at = np.clip(np.rint(x + (_EDGE[:, 1:, None] - 547 + _WAY * _STEP) * k).astype(int), 0, W - 1)
    p = grey[rows[:, None, None], at]  # six heights, left and right, from the inside to the outside
    top = p[..., 4:14].argmax(2) + 4
    light = np.take_along_axis(p, top[..., None], 2)[..., 0]
    step = np.arange(p.shape[2])
    within = np.where(step < top[..., None], p, np.inf).min(2)
    beyond = np.where(step > top[..., None], p, np.inf).min(2)
    return float(((light > 1.2 * inside + 5) & (light > 1.12 * within + 3) & (light > 1.04 * beyond + 2))[:, side].mean())


def _is_officer(whole: np.ndarray, x: float, y: float, tall: float, fit: float, line: float) -> bool:
    """Light walls with a dark window fit a little too, and have half of the outline. A real one fits better, or has most of the outline,
    or one side of it completely: the other may be hidden."""
    return line >= 0.5 and (fit >= 0.64 or line >= 0.75 or any(
        _outlined(whole, x + a, y, tall * b, side) == 1.0 for _, side in _halves() for a in (-1.5, 0, 1.5) for b in (0.94, 1.0, 1.06)))


def officers(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470), least: float = FRIEND) -> list[Figure]:
    """Police officers between the robbers: friends, a hit costs points. ``size`` and the middle are those of the head."""
    x0, y0, x1, y1 = box
    whole = _grey(frame)
    grey = whole[y0:y1, x0:x1]
    h, w = officer(TALL)[0].shape
    sizes = _halved(grey)

    def one(tall: float) -> list[tuple[float, float, float, float]]:
        k = TALL / tall
        tops = _tops(sizes, k, *_drawn_officer(), least, 0.07)
        return [(fit, x0 + (u + w * 97 / 200) / k, y0 + (v + h * 38 / 252) / k, tall) for fit, u, v in tops]

    found = [c for part in pool().map(one, OFFICERS) for c in part]
    found.sort(reverse=True)
    out: list[Figure] = []
    for fit, x, y, tall in found[:80]:
        if _hidden(x, y) or any(math.hypot(o.x - x, o.y - y) < 3 * o.size for o in out):
            continue
        if _outlined(whole, x, y, tall) < 0.25:  # most places are nothing like it: no need to look closer
            continue
        line = max(_outlined(whole, x + a, y, tall * b) for a in (-1.5, 0, 1.5) for b in (0.94, 1.0, 1.06))
        if _is_officer(whole, x, y, tall, fit, line):
            out.append(Figure(x, y, 0.13 * tall, fit, fit >= 0.68 or (fit >= 0.61 and line >= 0.7), foe=False))
    return out


@cache
def _halves() -> tuple[tuple[np.ndarray, slice], ...]:
    left, right = officer(TALL)[1].copy(), officer(TALL)[1].copy()
    w = left.shape[1]
    left[:, round(0.56 * w):] = 0
    right[:, :round(0.42 * w)] = 0
    return (left, slice(0, 1)), (right, slice(1, 2))


def _half_hidden(whole: np.ndarray, robber: Figure) -> list[Figure]:
    """Officers partly hidden by this robber: one half that fits well is enough to hold back the shot. They are never "sure"."""
    pattern, _ = officer(TALL)
    h, w = pattern.shape
    s = robber.size
    out = []

    def one(tall: float) -> Figure | None:
        k, r = TALL / tall, 0.13 * tall
        x0, y0 = max(0, int(robber.x - 4 * r - 0.5 * w / k)), max(0, int(robber.y - 9 * r - 0.15 * h / k))
        part = whole[y0:min(H, int(robber.y + 2.4 * r + 0.88 * h / k)), x0:min(W, int(robber.x + 4 * r + 0.55 * w / k))]
        small = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR) if part.size else part
        if small.shape[0] <= h or small.shape[1] <= w:
            return None
        best = None
        for mask, side in _halves():
            m = np.nan_to_num(cv2.matchTemplate(small, pattern, cv2.TM_CCOEFF_NORMED, mask=mask), nan=0.0, posinf=0.0, neginf=0.0)
            m[m > 1.01] = 0.0
            for _ in range(3):  # the best three places
                _, fit, _, (u, v) = cv2.minMaxLoc(m)
                if fit < HALF or best and fit <= best.fit:
                    break
                x, y = x0 + (u + w * 97 / 200) / k, y0 + (v + h * 38 / 252) / k
                if max(_outlined(whole, x + a, y, tall, side) for a in (-1.5, 0, 1.5)) >= 0.66:
                    best = Figure(x, y, r, float(fit), False, foe=False, hidden=True)
                    break
                m[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = 0.0
        return best

    for found in pool().map(one, [t for t in OFFICERS if 0.6 < 0.13 * t / s < 1.8]):
        if found and _beside(found, robber):
            out.append(found)
    return sorted(out, key=lambda o: -o.fit)[:1]


# Half of the outline (right side) of the two cardboard figures, in halves of a head's width from the middle of the head: middle of many real pictures.
_ROBBER = [(0, -1.35), (0.6, -1.2), (1, -0.6), (1, 0.3), (0.85, 1), (0.8, 1.6), (1.1, 1.9), (1.6, 1.95), (1.75, 1.6), (1.8, 1), (2.2, 0.7), (2.7, 0.9),
           (2.8, 1.7), (3.15, 2.2), (3.4, 3.5), (3.1, 4.2), (2.2, 4.9), (2, 5.2), (2.05, 7), (2.35, 8.2), (2.1, 9.2), (2.1, 12)]  # fmt: skip
_POLICE = [(0, -1.25), (0.6, -1.05), (0.9, -0.4), (0.9, 0.6), (1, 1), (1.8, 1.5), (2.3, 2.3), (2.6, 3.1), (2.82, 3.9), (2.6, 4.5), (1.9, 5.3), (1.65, 6), (1.6, 7.5), (1.6, 10)]
_FINE = 6  # points of the small picture to one half of a head's width
_LEFT, _UP, _WIDE, _HIGH = 8, 4, 16 * _FINE + 1, 14 * _FINE + 1  # the small picture around the robber's head
_WAYS = 16  # directions in which the outside of a line can lie
BEHIND = 17.0  # so many points of an officer's line more than chance; 11 of 199 sure robbers in real pictures reach it
CHANCE = 0.3  # so much of any outline is found somewhere in an ordinary background


def _outline(half: list[tuple[float, float]], step: float) -> np.ndarray:
    """Points at equal distances along the whole outline."""
    p = np.array([(-x, y) for x, y in half[::-1]] + half[1:], np.float32)
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.arange(0, way[-1], step)
    return np.stack([np.interp(at, way, p[:, i]) for i in (0, 1)], 1)


@cache
def _behind() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every place and size of an officer behind a robber: (x, y, size), where its points lie in the maps of the lines, and which are not hidden."""
    line = _outline(_POLICE, 0.17)
    along = np.gradient(line, axis=0)
    way = np.rint(np.arctan2(-along[:, 0], along[:, 1]) / (2 * math.pi) * _WAYS).astype(int) % _WAYS
    mask = np.ones((20 * 20, 16 * 20), np.uint8)
    cv2.fillPoly(mask, [np.rint((_outline(_ROBBER, 0.1) + (_LEFT, _UP)) * 20).astype(np.int32)], 0)
    clear = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / 20  # how far from the robber
    places = np.array([(x, y, k) for k in (0.8, 0.87, 0.94, 1.0, 1.08, 1.17, 1.27) for y in np.arange(-1.5, 1.51, 0.3) for x in np.arange(-3.6, 3.61, 0.2)])
    at = line[None] * places[:, 2, None, None] + places[:, None, :2] + (_LEFT, _UP)
    u, v = np.rint(at[..., 0] * _FINE).astype(int), np.rint(at[..., 1] * _FINE).astype(int)
    seen = (u >= 0) & (u < _WIDE) & (v >= 0) & (v < _HIGH) & (at[..., 1] < _UP + 8.5)
    seen &= clear[np.clip((at[..., 1] * 20).astype(int), 0, 399), np.clip((at[..., 0] * 20).astype(int), 0, 319)] > 0.45
    keep = seen.sum(1) >= 6
    index = way[None] * _WIDE * _HIGH + np.clip(v, 0, _HIGH - 1) * _WIDE + np.clip(u, 0, _WIDE - 1)
    return places[keep], index[keep], seen[keep].astype(np.float32), seen[keep].sum(1)


def _lines(small: np.ndarray) -> np.ndarray:
    """For each direction: is here a line like the robber's own, with something as dark as his shirt on the inner side? 0 to 1.

    Both figures stand in the same light, so his own line and his dark stripes say how an officer's line and uniform must look.
    """
    own = _outline(_ROBBER, 0.2)
    own = np.rint((own[own[:, 1] < 8] + (_LEFT, _UP)) * _FINE).astype(int)
    three = np.ones((3, 3), np.uint8)
    light = float(np.median(cv2.dilate(small, three)[own[:, 1], own[:, 0]]))
    dark = float(np.percentile(small[round(6.2 * _FINE):12 * _FINE, 7 * _FINE:9 * _FINE + 1], 12))
    c = max(light - dark, 6.0)
    right = np.clip((small - dark - 0.2 * c) / (0.3 * c), 0, 1) * np.clip((dark + 2.4 * c - small) / (0.5 * c), 0, 1)
    room = _FINE
    wide = cv2.copyMakeBorder(small, room, room, room, room, cv2.BORDER_REPLICATE)
    out = []
    for i in range(_WAYS):
        dx, dy = _FINE * math.cos(2 * math.pi * i / _WAYS), _FINE * math.sin(2 * math.pi * i / _WAYS)

        def at(d: float) -> np.ndarray:
            return cv2.warpAffine(wide, np.float32([[1, 0, room + d * dx], [0, 1, room + d * dy]]), (_WIDE, _HIGH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

        near, cloth, deep = at(-0.45), at(-0.65), at(-0.9)
        inside, beyond = np.minimum(np.minimum(near, cloth), deep), np.minimum(np.minimum(at(0.4), at(0.55)), at(0.7))
        here = right * np.clip((small - inside - 0.05 * c) / (0.25 * c), 0, 1) * np.clip((small - beyond) / (0.1 * c), 0, 1)
        out.append(cv2.dilate(here * np.clip((dark + 0.75 * c - (cloth + deep) / 2) / (0.3 * c), 0, 1), three[:2, :2]))
    return np.stack(out)


def _looks_out(whole: np.ndarray, robber: Figure) -> list[Figure]:
    """Does the line of an officer look out anywhere around this robber? Of that the hidden rest follows. Never "sure"."""
    k = _FINE / robber.size
    to = np.float32([[k, 0, _LEFT * _FINE - k * robber.x], [0, k, _UP * _FINE - k * robber.y]])
    small = cv2.warpAffine(cv2.GaussianBlur(whole, (0, 0), 0.5), to, (_WIDE, _HIGH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    places, index, seen, n = _behind()
    more = (_lines(small).ravel()[index] * seen).sum(1) - CHANCE * n
    i = int(more.argmax())
    if more[i] < BEHIND:
        return []
    x, y, size = places[i]
    return [Figure(robber.x + x * robber.size, robber.y + y * robber.size, size * robber.size, min(1.0, float(more[i] / n[i] + CHANCE)), False, foe=False, hidden=True)]


def _covers(friend: Figure, x: float, y: float) -> bool:
    """Is this point on the officer, or closer than about one head to them?"""
    s, dx, dy = friend.size, abs(x - friend.x), y - friend.y
    return dx < 2.4 * s and -2.4 * s < dy < 2 * s or dx < 3.9 * s and 0.5 * s <= dy < 14 * s


def _beside(friend: Figure, robber: Figure) -> bool:
    """Is any place one shoots at, from the head to the middle of the chest, on the officer or close to them?"""
    return any(_covers(friend, robber.x, robber.y + part * robber.size) for part in (0.0, 1.1, 2.2, CHEST))


def cops_and_robbers(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Figure]:
    """Robbers to shoot at, and the officers near them. A robber whose head or chest is on or beside an officer is never sure."""
    grey = _grey(frame)
    found = robbers(grey, box)
    if not found:
        return []
    far = max(150, round(14 * max(o.size for o in found)))
    near = (max(box[0], int(min(o.x for o in found)) - far), max(box[1], int(min(o.y for o in found)) - far),
            min(box[2], int(max(o.x for o in found)) + far), min(box[3], int(max(o.y for o in found)) + far))  # fmt: skip
    friends = officers(grey, near)  # the doubtful ones hold back a shot too
    return _held_back(grey, found, friends)


def _held_back(grey: np.ndarray, found: list[Figure], friends: list[Figure]) -> list[Figure]:
    """Robbers right beside a friend lose their "sure"; the free ones are asked once more whether half an officer looks out behind them."""
    free = [o for o in found if o.sure and not any(_beside(p, o) for p in friends)]
    if free:
        friends = friends + [p for o in free for p in _half_hidden(grey, o) or _looks_out(grey, o)]
    return [replace(o, sure=o.sure and not any(_beside(p, o) for p in friends)) for o in found] + friends


def robots(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 400)) -> list[Figure]:
    """Saloon: robots with a red scarf between the two halves of a blue jacket, and a grey face above it.

    By day only: at night the lanterns turn the blue into yellow, then nothing is found.
    """
    part, x0, y0 = _cut(_picture(frame), box, 110)
    if not part.size:
        return []
    b, g, r = (c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(part, (3, 3), 0)))
    blue = ((b > r) & (b >= 0.95 * g) & (b >= 18)).astype(np.float32)
    red = ((r > 1.35 * np.maximum(b, g)) & (r > 22)).astype(np.uint8)
    n, _, stats, middle = cv2.connectedComponentsWithStats(red, connectivity=4)

    def share(a: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
        part = a[max(0, round(y0)):max(0, round(y1)), max(0, round(x0)):max(0, round(x1))]
        return float(part.mean()) if part.size else 0.0

    out = []
    for i in range(1, n):
        w, h, area = (int(v) for v in stats[i][2:5])
        x, y = (float(v) for v in middle[i])
        if not (3 <= w <= 26 and 3 <= h <= 26 and 0.5 < w / h < 2.4 and area > 0.45 * w * h) or not (box[0] <= x + x0 < box[2] and box[1] <= y + y0 < box[3]):
            continue
        s = 0.5 * (w + math.sqrt(area))  # the scarf; the jacket is about four times as wide
        sides = [share(blue, x - 2.1 * s, y + 0.3 * s, x - 0.7 * s, y + 2.2 * s), share(blue, x + 0.7 * s, y + 0.3 * s, x + 2.1 * s, y + 2.2 * s)]
        beside = max(share(blue, x - 4.2 * s, y, x - 3 * s, y + 2 * s), share(blue, x + 3 * s, y, x + 4.2 * s, y + 2 * s))
        fy = y - 1.0 * s
        face = [share(c, x - 0.35 * s, fy - 0.35 * s, x + 0.35 * s, fy + 0.35 * s) for c in (b, g, r)]
        grey = face[1] > 1.3 * share(g, x - 0.3 * s, y - 0.2 * s, x + 0.3 * s, y + 0.2 * s) and face[0] > 0.7 * face[2]
        if min(sides) < 0.3 or beside > 0.3 or _hidden(x + x0, fy + y0):
            continue
        out.append(Figure(x + x0, fy + y0, 0.6 * s, min(1.0, min(sides) + (0.4 if grey else 0.0)), grey and min(sides) >= 0.36))
    return sorted(out, key=lambda o: (not o.sure, -o.fit))


READERS: dict[str, Callable] = {"robbers": cops_and_robbers, "zombies": zombies, "robots": robots, "aliens": aliens}


def _foe(o: Figure | Head) -> bool:
    return getattr(o, "foe", True)


class Follower:
    """The figures of one range in a live picture. It looks around the ones it knows, and at everything twice a second or when one is lost.

    ``kind``: ``robbers`` (with the officers beside them), ``zombies``, ``robots`` or ``aliens``.
    """

    WHOLE = 0.5  # s between two looks at everything: in between a new robber or officer elsewhere is not seen
    DOUBT = 0.5  # s that an officer seen behind a robber counts, even when the next picture does not show them: when in doubt, no shot
    REACH = 45.0  # how far a head can have moved since the last picture, in points of 1024

    def __init__(self, kind: str = "robbers") -> None:
        self.kind, self.read = kind, READERS[kind]
        self.known: list[Figure | Head] = []
        self.behind: list[tuple[Figure, float]] = []  # hidden officers, and when they were seen
        self.whole_at = -math.inf

    def look(self, frame: np.ndarray, now: float, turned: tuple[float, float] = (0.0, 0.0)) -> list[Figure | Head]:
        """``turned``: how far everything has moved in the picture since the last one, when the caller knows it."""
        f = _grey(frame) if self.kind == "robbers" else _picture(frame)
        self.behind = [(replace(o, x=o.x + turned[0], y=o.y + turned[1]), t) for o, t in self.behind if 0 <= now - t < self.DOUBT]
        if self.known and 0 <= now - self.whole_at < self.WHOLE:
            out: list[Figure | Head] = []
            for old in self.known:
                part = self._near(f, old, old.x + turned[0], old.y + turned[1])
                if part is None:
                    break
                out += [p for p in part if not any(_foe(p) == _foe(o) and math.hypot(p.x - o.x, p.y - o.y) < 2 * p.size for o in out)]
            else:
                if self.kind == "robbers":
                    out = _held_back(f, self._still_sure([o for o in out if o.foe], turned), [o for o in out if not o.foe])
                    out = self._in_doubt(out, now)
                self.known = [o for o in out if _foe(o) and o.sure]
                if self.known:
                    return out
        out = self.read(f)
        if self.kind == "robbers" and self.known:
            again = self._still_sure([o for o in out if o.foe], turned)
            if again != [o for o in out if o.foe]:
                out = _held_back(f, again, [o for o in out if not o.foe])
        if self.kind == "robbers":
            out = self._in_doubt(out, now)
        self.known, self.whole_at = [o for o in out if _foe(o) and o.sure], now
        return out

    def _in_doubt(self, out: list[Figure], now: float) -> list[Figure]:
        """Robbers in front of whom an officer was seen just now are not sure either."""
        before = [o for o, _ in self.behind if not any(p.hidden and math.hypot(p.x - o.x, p.y - o.y) < 2 * o.size for p in out)]
        self.behind = [(o, t) for o, t in self.behind if o in before] + [(o, now) for o in out if o.hidden]
        return [replace(o, sure=False) if o.foe and o.sure and any(_beside(p, o) for p in before) else o for o in out] + before

    def _still_sure(self, found: list[Figure], turned: tuple[float, float]) -> list[Figure]:
        """Far robbers lie right at the limit and would change with every small shift of the picture. Who was sure stays it for a little less."""
        def same(o: Figure) -> bool:
            return any(math.hypot(o.x - k.x - turned[0], o.y - k.y - turned[1]) < 1.5 * k.size and 0.8 < o.size / k.size < 1.25 for k in self.known)

        return [replace(o, sure=True) if not o.sure and o.fit >= STAYS and same(o) else o for o in found]

    def _near(self, f: np.ndarray, old: Figure | Head, x: float, y: float) -> list[Figure | Head] | None:
        def box(left: float, up: float, down: float) -> tuple[int, int, int, int]:
            return (max(0, int(x - left - self.REACH)), max(60, int(y - up - self.REACH)),
                    min(W, int(x + left + self.REACH)), min(470, int(y + down + self.REACH)))  # fmt: skip

        s = old.size
        left, top, right, low = box(1.5 * s, s, 2 * s)
        if right - left < 3 * s or low - top < 3 * s:
            return None  # turned out of the picture
        if self.kind != "robbers":
            around = box(1.5 * s, 1.5 * s, 4 * s if self.kind == "robots" else 2 * s)  # a robot is found by the scarf below the head
            found = [o for o in self.read(f, around) if math.hypot(o.x - x, o.y - y) <= self.REACH + s]
            return found and [min(found, key=lambda o: (not o.sure, math.hypot(o.x - x, o.y - y)))] or None
        heights = tuple(h for h in SHIRTS if 0.8 < h / (5 * s) < 1.25)
        found = [o for o in robbers(f, box(3 * s, s, 8 * s), heights) if math.hypot(o.x - x, o.y - y) <= self.REACH + s]
        if not found:
            return None
        return [min(found, key=lambda o: (not o.sure, math.hypot(o.x - x, o.y - y)))] + officers(f, box(12 * s, 14 * s, 12 * s))
