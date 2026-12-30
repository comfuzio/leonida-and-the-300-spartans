"""Shooting ranges: find the real targets of Rodgers Ranch. The reader before this one looked for a guessed kind of target (rings on
the chest), and pictures from the game have none of those. Each range has its own cut-out figures, so each needs its own description:

* ``aliens``: a head like a drop, light round the edge, with two large dark eyes that lean towards the nose. It is green in
  every light but nearly white in slow motion, so the shape decides, and the colour only has to be one of the two.
* ``animals`` (the hunting range): a black cut-out with a thin light edge, and a red spot on it that is the bullseye.

The shapes are drawn here; no picture of the game is needed. Places are pixels of a picture ``W`` wide.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, lru_cache

import cv2
import numpy as np

W, H = 1024, 576
LOOK = 6.5  # pixels: the size of the pattern in the first look
FACES = (6.5, 8, 9.5, 11.5, 14, 17, 20.5)  # half the width of the inner face, which is what is matched
WIDE = 1.9  # half the width of the whole head, as a part of that
FIRST, MAYBE, SURE = 0.50, 0.64, 0.78  # how well the shape fits
PALE = 0.84  # the same in slow motion, where nearly everything light has the right colour
MOST = 60
HUD = ((0, 420, 245, 576), (880, 405, 1024, 576), (0, 0, 205, 40), (930, 0, 1024, 60))  # what lies over the picture


WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))  # threads: the game's stream needs the computer too


@cache
def pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(WORKERS, thread_name_prefix="range")


@dataclass(frozen=True)
class Head:
    x: float  # between the eyes
    y: float
    size: float  # half the width of the head
    fit: float
    sure: bool


@lru_cache(maxsize=256)
def face(size: float) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """-> the drawn head, what of it counts, and where the point between the eyes is."""
    k = 8
    w, up, down = round(1.25 * size), round(1.35 * size), round(1.45 * size)
    page, mask = np.full(((up + down + 1) * k, (2 * w + 1) * k), 105, np.uint8), np.zeros(((up + down + 1) * k, (2 * w + 1) * k), np.uint8)
    c, s = np.array([(w + 0.5) * k, (up + 0.5) * k]), size * k

    def drop(grow: float) -> np.ndarray:
        """Round above, narrow at the chin."""
        a = np.linspace(0, 2 * math.pi, 90)
        x, y = np.sin(a), -np.cos(a)
        x = x * (1 - 0.42 * np.maximum(y, 0) ** 1.3)
        y = np.where(y > 0, y * 1.29, y * 1.02) - 0.08
        return np.round(c + np.stack([x * (1 + grow) * s, y * (1 + grow) * s], 1)).astype(np.int32)
    cv2.fillPoly(mask, [drop(0.10)], 255)
    cv2.fillPoly(page, [drop(0.10)], 225)
    cv2.fillPoly(page, [drop(0.02)], 211)
    cv2.fillPoly(page, [drop(-0.05)], 224)
    for side in (-1, 1):
        middle = c + np.array([side * 0.63 * s, 0.60 * s])
        cv2.ellipse(page, (round(middle[0]), round(middle[1])), (round(0.706 * s), round(0.305 * s)), -side * 60, 0, 360, 0, -1)
    n = (2 * w + 1, up + down + 1)
    return cv2.resize(page, n, interpolation=cv2.INTER_AREA), cv2.resize(mask, n, interpolation=cv2.INTER_AREA), (w, up)


def _match(g: np.ndarray, size: float) -> tuple[np.ndarray, tuple[int, int]]:
    page, mask, at = face(size)
    if g.shape[0] < page.shape[0] or g.shape[1] < page.shape[1]:
        return np.full((1, 1), -1.0, np.float32), at
    fit = cv2.matchTemplate(g, page.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=(mask > 127).astype(np.float32))
    return np.where(np.isfinite(fit) & (np.abs(fit) <= 1.001), fit, -1.0), at


@lru_cache(maxsize=1)
def _inner() -> tuple[np.ndarray, tuple[int, int]]:
    """Forehead and eyes: all of it lies on the face, so it needs no mask."""
    page, _, (cx, cy) = face(LOOK)
    a, up, down = round(0.95 * LOOK), round(0.55 * LOOK), round(1.0 * LOOK)
    return page[cy - up:cy + down + 1, cx - a:cx + a + 1], (a, up)


def _checked(f: np.ndarray, x: float, y: float, size: float) -> bool:
    """An even yellow-green forehead, nearly white in slow motion, and two darker eyes. Skin and wood are redder, the sky is bluer."""
    def spot(dx: float, dy: float, r: float) -> np.ndarray:
        x0, y0, q = x + dx * size, y + dy * size, max(1.0 if size > 9 else 0.5, r * size)
        return f[max(0, round(y0 - q)):round(y0 + q) + 1, max(0, round(x0 - q)):round(x0 + q) + 1].reshape(-1, 3).astype(np.float32)
    skin, eyes = [spot(dx, 0.0, 0.12) for dx in (-0.45, 0.45)] + [spot(0, 0.45, 0.1)], [spot(d * 0.63, 0.62, 0.14) for d in (-1, 1)]
    if any(len(p) == 0 for p in skin + eyes):
        return False
    # On a small face the eyes are only a pixel away from the forehead, so there the middle values are compared.
    even = np.concatenate(skin)[:, 1] if size > 9 else np.array([np.median(p[:, 1]) for p in skin])
    skin = np.concatenate(skin)
    b, g, r = (float(v) for v in np.median(skin, 0))
    for side in (-1, 1):  # beside the round top there is no face; where two parts of a bent arm meet there is
        beside = spot(side * 1.45, -1.75, 0.12)
        if len(beside) and np.abs(np.median(beside, 0) - (b, g, r)).max() < 0.08 * g + 3:
            return False
    eye = max(float(np.median(e[:, 1])) for e in eyes)
    pale = min(g, r) > 200
    return (g >= 12 and eye < (0.84 if pale else 0.72) * g and float(even.std()) < 0.13 * g
            and 0.98 * r <= g <= 1.6 * r and g >= 1.1 * b)


def aliens(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Head]:
    """The heads in the picture, the surest first. ``box``: where to look (left, top, right, bottom); a small one is quicker."""
    f = frame if frame.shape[:2] == (H, W) else cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    g = f[y0:y1, x0:x1, 1]
    inner, (cx, cy) = _inner()

    def one(size: float) -> list[tuple[float, float, float, float]]:  # the picture gets smaller, not the pattern larger: that is much quicker
        k = LOOK / size
        small = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
        if small.shape[0] < inner.shape[0] or small.shape[1] < inner.shape[1]:
            return []
        fit = cv2.matchTemplate(small, inner, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero((fit > FIRST) & (fit >= cv2.dilate(fit, np.ones((5, 5), np.uint8))))
        return [(float(fit[y, x]), (x + cx + 0.5) / k, (y + cy + 0.5) / k, size) for y, x in zip(ys, xs)]

    maybe = [c for part in pool().map(one, FACES) for c in part]
    out: list[Head] = []
    for _, x, y, size in sorted(maybe, reverse=True)[:MOST]:
        if any(math.hypot(o.x - x0 - x, o.y - y0 - y) < 1.2 * o.size for o in out):
            continue
        if not _checked(f, x + x0, y + y0, size):
            continue
        best = None
        for k in (0.86, 0.93, 1.0, 1.08, 1.16):
            s = round(size * k, 1)
            r = round(1.5 * s) + 5
            px, py = max(0, round(x) - r), max(0, round(y) - r)
            fit, (ax, ay) = _match(g[py:round(y) + r, px:round(x) + r].astype(np.float32), s)
            _, top, _, (mx, my) = cv2.minMaxLoc(fit)
            if best is None or top > best[0]:
                best = float(top), px + mx + ax + x0, py + my + ay + y0, s
        top, bx, by, s = best
        if top < MAYBE or any(a <= bx < c and b <= by < d for a, b, c, d in HUD):
            continue
        if _checked(f, bx, by, s):
            out.append(Head(bx, by + 0.45 * s, WIDE * s, top, top >= (PALE if f[by, bx].min() > 150 else SURE)))
    return sorted(out, key=lambda o: (not o.sure, -o.fit))


@dataclass(frozen=True)
class Spot:
    x: float
    y: float
    size: float  # half as wide as the spot
    sure: bool


RED, REDDER = 14, 1.75  # so much more red than green and blue: in grey levels, and as a factor
BLACK = 0.62  # what is round the spot is so much darker than its red


def animals(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Spot]:
    """The red spots on the black animals of the hunting range. Unlike red log ends, shorts and lamps they lie on black."""
    f = frame if frame.shape[:2] == (H, W) else cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    b, g, r = (f[y0:y1, x0:x1, i].astype(np.int32) for i in range(3))
    red = ((r - np.maximum(g, b) >= RED) & (r >= REDDER * np.maximum(g, b)) & (b >= g - 2 - 0.04 * r)).astype(np.uint8)
    # Brown, orange and everything in lamplight has less blue than green; the spot has as much.
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # the crosshair may lie on it
    n, marks, stats, middles = cv2.connectedComponentsWithStats(red, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not 4 <= w <= 60 or not 4 <= h <= 60 or not 0.45 < w / h < 2.4 or area < 0.5 * w * h:
            continue
        a = max(3, round(0.45 * max(w, h)))
        cut = slice(max(0, y - a), y + h + a), slice(max(0, x - a), x + w + a)
        ring = cv2.dilate((marks[cut] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        ring[y + round(0.7 * h) - cut[0].start:] = False  # below a small animal there is a log already
        level = float(np.median(r[marks == i]))
        strong = level > 1.95 * max(float(np.median(g[marks == i])), float(np.median(b[marks == i])))  # skin in the shade is weaker
        near = np.stack([b[cut][ring], g[cut][ring], r[cut][ring]], 1)
        if len(near) < 12:
            continue
        lightest = near.max(1)
        black = float((lightest < BLACK * level).mean())
        grey = float(np.median(near.max(1) - near.min(1)))
        cx, cy = middles[i][0] + x0, middles[i][1] + y0
        if black < 0.45 or any(p <= cx < q and s <= cy < t for p, s, q, t in HUD):
            continue
        out.append(Spot(float(cx), float(cy), max(w, h) / 2, strong and black > 0.75 and grey < 22 and level > 34 and max(w, h) >= 6))
    return sorted(out, key=lambda o: (not o.sure, -o.size))
