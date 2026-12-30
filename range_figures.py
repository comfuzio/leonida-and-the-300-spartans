"""Shooting ranges: the figures of the other ranges of Rodgers Ranch, besides the aliens and animals of range_targets.py.

* ``zombies``: five different characters with yellow-green skin, a thin light line round the whole figure, and any hat or hair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from range_targets import HUD, H, W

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


def _picture(frame: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == (H, W):
        return frame
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)


def _hidden(x: float, y: float) -> bool:
    return any(a <= x < c and b <= y < d for a, b, c, d in HUD)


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


def zombies(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Figure]:
    f = _picture(frame)
    b, g, r = (cv2.GaussianBlur(f, (3, 3), 0)[..., i].astype(np.float32) for i in range(3))
    bright = max(60.0, float(np.percentile(f[60:470:3, ::3].max(2), 95)))  # so that evening light counts too
    strong = np.minimum(g, r) - b  # how yellow-green: 88 to 112 on real zombies, plants and hay stay under 60 of 215
    skin = ((strong >= SKIN * bright) & (g >= 0.9 * r) & (g <= 1.15 * r)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, middle = cv2.connectedComponentsWithStats(skin, connectivity=8)
    parts = [(float(middle[i][0]), float(middle[i][1]), *(int(v) for v in stats[i][2:5])) for i in range(1, n) if stats[i][4] >= 6]
    light = np.where(f.min(2) > 0.66 * f.max(2), f.min(2), 0.5 * f.min(2)).astype(np.float32)  # white counts, not leaves
    out: list[Figure] = []
    for x, y, w, h, area in sorted(parts, key=lambda p: p[1]):  # from the top: what hangs under a head is an arm or a leg
        if not (box[0] <= x < box[2] and box[1] <= y < box[3]) or not (3 <= w <= 34 and 3 <= h <= 44 and area > 0.35 * w * h):
            continue
        if any(abs(o.x - x) < 3 * o.size and -o.size < y - o.y < 9 * o.size for o in out):
            continue
        around = [v for v in _line_round(light, x, y, 4, 22, 0.55 * float(g[int(y), int(x)])) if v is not None]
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
SHIRTS = [round(16 * 1.12 ** i, 1) for i in range(16)]  # heights to look for: 16 to 88


def shirt(height: float) -> np.ndarray:
    """The striped shirt from the front, drawn by us: stripes that bend a little down at both sides."""
    k = 8
    h, w = round(height * k), round(height * 0.62 * k)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    bend = 0.05 * h * (2 * x / w - 1) ** 2
    wave = np.sin(2 * math.pi * BANDS * (y - bend) / h)
    return cv2.resize(np.clip(wave * 3, -1, 1) * 100 + 120, (max(6, round(w / k)), round(h / k)), interpolation=cv2.INTER_AREA).astype(np.float32)


def _closer(grey: np.ndarray, x: float, y: float, height: float) -> tuple[float, float, float, float]:
    """Measures one place again in full detail: in the shrunk picture a stripe is only three points wide."""
    best = (0.0, x, y, height)
    for h in (0.92 * height, 0.96 * height, height, 1.04 * height, 1.09 * height):
        k = max(1.0, 36.0 / h)
        pattern = shirt(h * k)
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


def stripes(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470), least: float = 0.45) -> list[tuple[float, float, float, float]]:
    """Places that look like the shirt: (fit, x, y of the middle, height)."""
    x0, y0, x1, y1 = box
    grey = cv2.cvtColor(_picture(frame), cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1].astype(np.float32)
    pattern = shirt(LOOK)
    found = []
    for height in SHIRTS:
        k = LOOK / height
        small = cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if small.shape[0] <= pattern.shape[0] or small.shape[1] <= pattern.shape[1]:
            continue
        spread = cv2.blur(small * small, pattern.shape[::-1]) - cv2.blur(small, pattern.shape[::-1]) ** 2
        a, b = pattern.shape[0] // 2, pattern.shape[1] // 2
        m = np.nan_to_num(cv2.matchTemplate(small, pattern, cv2.TM_CCOEFF_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
        m[spread[a:a + m.shape[0], b:b + m.shape[1]] < 9] = 0.0  # a flat black area fits anything
        top = (m >= least) & (m == cv2.dilate(m, np.ones((5, 7), np.uint8)))
        for v, u in zip(*np.nonzero(top)):
            found.append((float(m[v, u]), x0 + (u + pattern.shape[1] / 2) / k, y0 + (v + pattern.shape[0] / 2) / k, height))
    found.sort(reverse=True)

    def apart(places: list) -> list:
        out: list[tuple[float, float, float, float]] = []
        for c in places:
            if not any(abs(o[1] - c[1]) < 0.4 * max(o[3], c[3]) and abs(o[2] - c[2]) < 0.8 * max(o[3], c[3]) for o in out):
                out.append(c)
        return out

    whole = cv2.copyMakeBorder(grey, y0, 0, x0, 0, cv2.BORDER_REPLICATE)
    return apart(sorted((_closer(whole, *c[1:]) for c in apart(found[:60])[:12]), reverse=True))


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


def robbers(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Figure]:
    f = _picture(frame)
    grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return [Figure(x, y - 0.95 * h, 0.2 * h, fit, fit >= 0.65) for fit, x, y, h in stripes(f, box) if not _hidden(x, y) and _striped(grey, x, y, h)]


TALL = 23.0  # the height of the drawn police officer (cap to belt) in the shrunk picture
FRIEND = 0.58  # lower than for robbers: a wrong friend costs one shot, a missed one costs points
OFFICERS = [round(22 * 1.13 ** i, 1) for i in range(12)]  # 22 to 84
_BODY = [(525, 58), (570, 58), (604, 70), (626, 110), (640, 160), (612, 200), (606, 238), (490, 238), (486, 200), (458, 160), (470, 110), (494, 70)]
_EDGES = ((26, 517, 577), (80, 488, 611), (100, 475, 621), (120, 467, 630), (145, 460, 637), (180, 471, 627))  # height, line left, line right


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


def _outlined(grey: np.ndarray, x: float, y: float, tall: float) -> float:
    """How much of the light line round head and body is there, with dark cloth inside: 0 to 1."""
    k = tall / 252
    hits = 0
    for v, left, right in _EDGES:
        row = grey[min(H - 1, max(0, round(y + (v - 26) * k)))]
        inside = float(np.median(row[max(0, int(x - 30 * k)):int(x + 30 * k) + 1]))
        for edge, way in ((left, -1), (right, 1)):
            at = [int(np.clip(round(x + (edge - 547 + way * d) * k), 0, W - 1)) for d in range(-34, 35, 4)]
            p = row[at]
            top = int(p[4:14].argmax()) + 4
            hits += bool(p[top] > 1.2 * inside + 5 and p[top] > 1.12 * p[:top].min() + 3 and p[top] > 1.04 * p[top + 1:].min() + 2)
    return hits / (2 * len(_EDGES))


def officers(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470), least: float = FRIEND) -> list[Figure]:
    """Police officers between the robbers: friends, a hit costs points. ``size`` and the middle are those of the head."""
    f = _picture(frame)
    x0, y0, x1, y1 = box
    whole = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grey = whole[y0:y1, x0:x1]
    pattern, mask = officer(TALL)
    h, w = pattern.shape
    found = []
    for tall in OFFICERS:
        k = TALL / tall
        small = cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if small.shape[0] <= h or small.shape[1] <= w:
            continue
        m = np.nan_to_num(cv2.matchTemplate(small, pattern, cv2.TM_CCOEFF_NORMED, mask=mask), nan=0.0, posinf=0.0, neginf=0.0)
        spread = cv2.blur(small * small, (w, h)) - cv2.blur(small, (w, h)) ** 2
        m[spread[h // 2:h // 2 + m.shape[0], w // 2:w // 2 + m.shape[1]] < 9] = 0.0
        for v, u in zip(*np.nonzero((m >= least) & (m == cv2.dilate(m, np.ones((7, 7), np.uint8))))):
            found.append((float(m[v, u]), x0 + (u + w * 97 / 200) / k, y0 + (v + h * 38 / 252) / k, tall))
    found.sort(reverse=True)
    out: list[Figure] = []
    for fit, x, y, tall in found[:60]:
        if _hidden(x, y) or any(math.hypot(o.x - x, o.y - y) < 3 * o.size for o in out):
            continue
        line = max(_outlined(whole, x + a, y, tall * b) for a in (-1.5, 0, 1.5) for b in (0.94, 1.0, 1.06))
        if line >= 0.5:
            out.append(Figure(x, y, 0.13 * tall, fit, fit >= 0.68 or (fit >= 0.61 and line >= 0.7), foe=False))
    return out


def _covers(friend: Figure, x: float, y: float) -> bool:
    """Is this point on the officer, or closer than about one head to them?"""
    s, dx, dy = friend.size, abs(x - friend.x), y - friend.y
    return dx < 2.4 * s and -2.4 * s < dy < 2 * s or dx < 3.9 * s and 1.0 * s <= dy < 14 * s


def cops_and_robbers(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 470)) -> list[Figure]:
    """Robbers to shoot at, and the officers near them. A robber whose head is on or beside an officer is never sure."""
    found = robbers(frame, box)
    if not found:
        return []
    far = max(150, round(14 * max(o.size for o in found)))
    near = (max(box[0], int(min(o.x for o in found)) - far), max(box[1], int(min(o.y for o in found)) - far),
            min(box[2], int(max(o.x for o in found)) + far), min(box[3], int(max(o.y for o in found)) + far))  # fmt: skip
    friends = officers(frame, near)  # the doubtful ones hold back a shot too
    return [replace(o, sure=o.sure and not any(_covers(p, o.x, o.y) for p in friends)) for o in found] + friends


def robots(frame: np.ndarray, box: tuple[int, int, int, int] = (0, 60, W, 400)) -> list[Figure]:
    """Saloon: robots with a red scarf between the two halves of a blue jacket, and a grey face above it.

    By day only: at night the lanterns turn the blue into yellow, then nothing is found.
    """
    f = _picture(frame)
    b, g, r = (cv2.GaussianBlur(f, (3, 3), 0)[..., i].astype(np.float32) for i in range(3))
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
        if not (3 <= w <= 26 and 3 <= h <= 26 and 0.5 < w / h < 2.4 and area > 0.45 * w * h) or not (box[0] <= x < box[2] and box[1] <= y < box[3]):
            continue
        s = 0.5 * (w + math.sqrt(area))  # the scarf; the jacket is about four times as wide
        sides = [share(blue, x - 2.1 * s, y + 0.3 * s, x - 0.7 * s, y + 2.2 * s), share(blue, x + 0.7 * s, y + 0.3 * s, x + 2.1 * s, y + 2.2 * s)]
        beside = max(share(blue, x - 4.2 * s, y, x - 3 * s, y + 2 * s), share(blue, x + 3 * s, y, x + 4.2 * s, y + 2 * s))
        fy = y - 1.0 * s
        face = [share(c, x - 0.35 * s, fy - 0.35 * s, x + 0.35 * s, fy + 0.35 * s) for c in (b, g, r)]
        grey = face[1] > 1.3 * share(g, x - 0.3 * s, y - 0.2 * s, x + 0.3 * s, y + 0.2 * s) and face[0] > 0.7 * face[2]
        if min(sides) < 0.3 or beside > 0.3 or _hidden(x, fy):
            continue
        out.append(Figure(x, fy, 0.6 * s, min(1.0, min(sides) + (0.4 if grey else 0.0)), grey and min(sides) >= 0.36))
    return sorted(out, key=lambda o: (not o.sure, -o.fit))
