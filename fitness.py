"""Reading the Fitness app on the character's phone in GTA VI, without AI calls, although the phone is held at a tilt.

The app keeps strength, cardio and focus: a level ("Level 1/4"), a ring with a mark for the goal, and for strength
and cardio a bar for the workout window. The phone's screen is found as a tilted rectangle and straightened, then
each value is read on its own. Whatever is not sure is None ("unknown"): a wrong number is worse than none.

NOT YET COMPARED WITH THE GAME. Written guides (December 2026) say: three rows, strength, cardio, focus, from top to
bottom; "Level 1/4" (one of them also saw 5/5); a "Workout window" bar for strength and cardio, none for focus. All
else is assumed and tried on drawn pictures only. To check on a real picture, most important first:
 1. ORDER: the rows stand one below the other in this order, each with a ring of the same size at the left (ROW_*).
 2. The ring fills clockwise from the top, and its filled part is more colourful than the empty one (VIVID, DULL).
 3. The goal is a narrow white (on a dark screen) or black (on a light one) mark across the ring (MARK_*).
 4. The bar fills from the left, colourful too, and shows the time that is left: empty means closed (OPEN).
 5. The level stands right of the ring as digit, slash, digit (TOPS: which highest levels there are).
 6. Most of the phone's outline can be seen (a thumb over one edge did no harm), and it is held upright,
    tilted by less than 45 degrees.
On 400 random drawn screens (720p and 1080p, 11 fonts) no value was read wrongly; 9 of 100 levels and 3 of 100 other
values were unknown (tests/drawn_fitness.py measures it).
Not needed: exact places, sizes, colours, the font, dark or light, what the words say and in which language.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

ORDER = ("strength", "cardio", "focus")  # from top to bottom
NO_WINDOW = ("focus",)  # can be trained at any time
TOPS = (4, 5)  # highest levels that are believed: a misread digit is mostly another one
OPEN = 0.03  # a workout window with more than this left is open
DONE = 0.03  # this close to the goal is there

FIND_H = 720  # the phone is looked for in a picture this high
FLAT = (480, 990)  # the straightened screen
PHONE_AREA = (0.03, 0.6)  # of the picture
PHONE_RATIO = (1.3, 3.4)  # height to width, also when it is turned away
TRIES = 6  # rectangles that are looked at more closely

RING_SIZE = (0.10, 0.45)  # diameter as a part of the screen's width
ROW_SHIFT, ROW_SIZE, ROW_STEP = 0.25, 0.2, 0.2  # how much the three rings may differ, in diameters; and the distances
VIVID, DULL = 60, 30  # highest minus lowest colour channel: surely filled, surely empty
STEP = 32  # difference between the filled and the empty part
MARK_STEP = 45  # how much whiter (or blacker) than the ring the mark is
MARK_PURE = 100  # and how white (or black) it is by itself, 0..255: the empty part of a ring has 55 to 95
MARK_WIDE = 0.09  # of the ring, at most
START = 0.035  # how far from the top or the left end the filled part may begin

LIKE, CLEAR = 0.80, 0.06  # a digit is this much like its template, and so much more than like any other


@dataclass
class Value:
    level: tuple[int, int] | None = None  # (1, 4) for "1/4"
    ring: float | None = None  # how full, 0..1
    goal: float | None = None  # where the mark is, 0..1 clockwise from the top
    window: float | None = None  # how full the bar of the workout window is, 0..1

    @property
    def window_open(self) -> bool | None:
        return None if self.window is None else self.window > OPEN


@dataclass
class Fitness:
    strength: Value = field(default_factory=Value)
    cardio: Value = field(default_factory=Value)
    focus: Value = field(default_factory=Value)

    @property
    def seen(self) -> bool:
        """The app is on the screen: at least one level was read."""
        return any(getattr(self, k).level for k in ORDER)


def next_exercise(f: Fitness) -> str | None:
    """The kind of exercise that is furthest below its goal and can be done now. None: all done, or not known."""
    best, most = None, DONE
    for kind in ORDER:
        v: Value = getattr(f, kind)
        can = v.window_open if v.window is not None or kind not in NO_WINDOW else True
        if can and v.ring is not None and v.goal is not None and v.goal - v.ring > most:
            best, most = kind, v.goal - v.ring
    return best


# --- the phone ---

def _corners(quad: np.ndarray) -> np.ndarray:
    """Top left, top right, bottom right, bottom left of a phone tilted by less than 45 degrees."""
    mid = quad.mean(0)
    q = quad[np.argsort(np.arctan2(*(quad - mid).T[::-1]))]  # clockwise on the screen
    tops = [q[k][1] + q[(k + 1) % 4][1] for k in range(4)]
    return np.roll(q, -int(np.argmin(tops)), axis=0)


def find_phones(frame: np.ndarray) -> list[np.ndarray]:
    """Upright tilted rectangles that can be a phone or its screen (corners in the frame), the largest first."""
    k = FIND_H / frame.shape[0]
    small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    h, w = small.shape[:2]
    masks = [cv2.dilate(cv2.Canny(small, *lim), np.ones((3, 3), np.uint8)) for lim in ((25, 60), (60, 140))]
    masks += [cv2.inRange(small, (0, 0, 0), (t,) * 3) for t in (32, 60)]
    masks += [cv2.inRange(small, (t,) * 3, (255,) * 3) for t in (170, 215)]
    found: list[tuple[float, np.ndarray]] = []
    for mask in masks:
        for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            _, _, bw, bh = cv2.boundingRect(c)
            if bh < 0.25 * h or not PHONE_AREA[0] < bw * bh / (w * h) < 2 * PHONE_AREA[1]:
                continue
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull)
            if not PHONE_AREA[0] < area / (w * h) < PHONE_AREA[1]:
                continue
            quad = _sides(hull, area)
            if quad is None or any(np.abs(quad - q).max() < 5 for _, q in found):
                continue
            found.append((area, quad))
    found.sort(key=lambda x: -x[0])
    return [q / k for _, q in found[:TRIES]]


def _sides(hull: np.ndarray, area: float) -> np.ndarray | None:
    """The four sides round the hull; rounded corners are left out. None: it is no upright rectangle."""
    quad = cv2.approxPolyN(hull, 4, ensure_convex=True).reshape(-1, 2).astype(np.float32)
    if len(quad) != 4 or area < 0.9 * cv2.contourArea(quad):
        return None
    q = _corners(quad)
    top, right, low, left = (float(np.hypot(*(q[(i + 1) % 4] - q[i]))) for i in range(4))
    if min(top, low) < 20 or min(top, low) < 0.6 * max(top, low) or min(left, right) < 0.6 * max(left, right):
        return None
    return q if PHONE_RATIO[0] < (left + right) / (top + low) < PHONE_RATIO[1] else None


def straighten(frame: np.ndarray, quad: np.ndarray) -> np.ndarray:
    w, h = FLAT
    m = cv2.getPerspectiveTransform(np.float32(quad), np.float32([(0, 0), (w, 0), (w, h), (0, h)]))
    return cv2.warpPerspective(frame, m, FLAT, flags=cv2.INTER_CUBIC)


# --- the rings ---

def _backgrounds(flat: np.ndarray) -> list[np.ndarray]:
    """The most frequent colours of the screen: behind everything, and of a card behind the rows."""
    px = cv2.resize(flat, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.int16)
    found = []
    for _ in range(3):
        if len(px) < 300:
            break
        key = (px >> 3) @ np.array([1, 32, 1024])
        mode = px[key == np.bincount(key).argmax()].mean(0)
        found.append(mode)
        px = px[np.abs(px - mode).max(1) > 9]
    return found


def find_rings(flat: np.ndarray) -> list[tuple[float, float, float, float]] | None:
    """The three rings from top to bottom: middle and the two radii (across, down)."""
    w = flat.shape[1]
    small = cv2.GaussianBlur(flat, (5, 5), 0)
    rings: list[tuple[float, float, float, float]] = []
    for back in _backgrounds(flat):
        off = np.abs(small.astype(np.int16) - back.astype(np.int16)).max(2).astype(np.uint8)
        for limit in (14, 24, 36):
            mask = cv2.morphologyEx(cv2.inRange(off, limit, 255), cv2.MORPH_OPEN, _DOT)  # without the ends of the mark
            for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
                x, y, bw, bh = cv2.boundingRect(c)
                if not (RING_SIZE[0] * w < bw < RING_SIZE[1] * w and 0.7 < bw / bh < 1.4) or x + bw / 2 > 0.6 * w:
                    continue
                e = _ellipse(c.reshape(-1, 2).astype(np.float32))
                if e and not any(np.abs(np.subtract(e, r)).sum() < 4 for r in rings):
                    rings.append(e)
    best, least = None, 1e9
    rings.sort(key=lambda r: r[1])
    for a, b, c in _threes(rings):
        d = 2 * (a[2] + b[2] + c[2]) / 3
        up, low = b[1] - a[1], c[1] - b[1]
        size = max(max(a[k], b[k], c[k]) / min(a[k], b[k], c[k]) - 1 for k in (2, 3))
        shift = (max(a[0], b[0], c[0]) - min(a[0], b[0], c[0])) / d
        step = abs(up - low) / d
        if up > d and d < low < 4 * d and size < ROW_SIZE and shift < ROW_SHIFT and step < ROW_STEP:
            bad = size + shift + step - 1.2 * d / w  # of a ring's two edges the outer one is wanted
            if bad < least:
                best, least = [a, b, c], bad
    return best


def _threes(rings):
    """Each three of about the same size, one below the other."""
    def fits(a, b) -> bool:
        return b[1] - a[1] > 1.6 * a[2] and abs(a[0] - b[0]) < a[2] and abs(a[2] - b[2]) < 0.3 * a[2]
    for i, a in enumerate(rings):
        for k, b in enumerate(rings[i + 1:], i + 1):
            if fits(a, b):
                for c in rings[k + 1:]:
                    if fits(b, c):
                        yield a, b, c


_DOT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _ellipse(pts: np.ndarray) -> tuple[float, float, float, float] | None:
    """An upright ellipse through the points, not misled by a few outside; None: it is something else."""
    for limit in (0.12, 0.05):
        lo, hi = pts.min(0), pts.max(0)
        mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1)
        u = (pts - mid) / half
        fit = np.linalg.lstsq(np.column_stack([u ** 2, u]), np.ones(len(u), np.float32), rcond=None)[0]
        a, b, c, d = (float(v) for v in fit)
        if a <= 0 or b <= 0:
            return None
        ux, uy = -c / (2 * a), -d / (2 * b)
        size = 1 + a * ux * ux + b * uy * uy
        rx, ry = math.sqrt(size / a), math.sqrt(size / b)
        far = np.abs(np.hypot((u[:, 0] - ux) / rx, (u[:, 1] - uy) / ry) - 1)
        good = far < limit
        if good.mean() < 0.85:
            return None
        x, y, rx, ry = mid[0] + ux * half[0], mid[1] + uy * half[1], rx * half[0], ry * half[1]
        pts = pts[good]
    angles = np.arctan2(pts[:, 1] - y, pts[:, 0] - x)
    if len(np.unique((angles * 12 / math.pi).astype(int))) < 21:  # round all the way, not a bow
        return None
    return float(x), float(y), float(rx), float(ry)


N = 240  # steps round the ring


def _round(flat: np.ndarray, ring) -> tuple[np.ndarray, np.ndarray] | None:
    """The colour of the ring at N places, clockwise from the top, and the colour behind it."""
    x, y, rx, ry = ring
    a = np.arange(N) * 2 * math.pi / N
    q = np.arange(0.5, 1.26, 0.025)[:, None]  # from the middle outwards
    polar = cv2.remap(flat, np.float32(x + q * rx * np.sin(a)), np.float32(y - q * ry * np.cos(a)),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    back = np.median(polar[-4:].reshape(-1, 3), 0)
    off = np.median(np.abs(polar - back).max(2), 1)  # for each distance from the middle
    peak = 14 + int(np.argmax(off[14:21]))  # 0.85 to 1.0
    if off[peak] < 12:
        return None
    top = low = peak
    while low > 0 and off[low - 1] > 0.6 * off[peak]:
        low -= 1
    while top < len(off) - 1 and off[top + 1] > 0.6 * off[peak]:
        top += 1
    if low == 0 or top > 24:  # a disc, or something larger
        return None
    cut = (top - low) // 4
    return np.median(polar[low + cut:top + 1 - cut], 0), back


def _mark(ring: np.ndarray, back: np.ndarray) -> tuple[float | None, np.ndarray]:
    """Where the goal mark is, and which places on the ring it hides."""
    s = ring.min(1) if back.mean() < 128 else 255 - ring.max(1)  # white, or black: only the mark is high here
    s = (s + np.roll(s, 1) + np.roll(s, -1)) / 3
    wide = int(MARK_WIDE * N)
    around = np.array([np.median(np.take(s, range(i - wide, i + wide + 1), mode="wrap")) for i in range(N)])
    up = s - around
    peak = int(np.argmax(up))
    hidden = np.zeros(N, bool)
    if up[peak] < MARK_STEP or s[peak] < MARK_PURE:
        return None, hidden
    on = up > 0.4 * up[peak]
    a = b = 0
    while on[(peak + b + 1) % N] and b < N // 2:
        b += 1
    while on[(peak - a - 1) % N] and a < N // 2:
        a += 1
    places = np.arange(peak - a, peak + b + 1)
    hidden[np.arange(peak - a - 2, peak + b + 3) % N] = True
    others = up.copy()
    others[np.arange(peak - a - 4, peak + b + 5) % N] = 0
    if len(places) > wide or others.max() > 0.5 * up[peak]:
        return None, hidden
    weight = up[places % N]
    return float((places * weight).sum() / weight.sum() / N % 1.0), hidden


def _filled(colours: np.ndarray, hidden: np.ndarray, closed: bool) -> float | None:
    """How much of a ring (closed) or bar is filled. It has to be one piece from the start on."""
    n = len(colours)
    vivid = colours.max(1) - colours.min(1)
    seen = vivid[~hidden]
    if len(seen) < 0.7 * n:
        return None
    low, high = np.percentile(seen, (1.5, 98.5))
    if low > VIVID and low > 0.5 * high:
        return 1.0
    if high - low < STEP:
        return 0.0 if high < DULL else None
    if high < VIVID:
        return None
    level = (low + high) / 2
    if ((np.abs(seen - level) < 0.2 * (high - low)).mean()) > 0.12:  # no clear step between two colours
        return None
    at = np.flatnonzero(~hidden)
    value = np.interp(np.arange(n), at, vivid[at], period=n if closed else None)
    on = value > level
    before = np.roll(on, 1) if closed else np.concatenate([[False], on[:-1]])
    begins, ends = np.flatnonzero(on & ~before), np.flatnonzero(~on & before)
    if len(begins) != 1 or len(ends) > 1:
        return None
    begin = int(begins[0])
    if closed and begin > n / 2:
        begin -= n
    if abs(begin) > START * n:
        return None
    end = int(ends[0]) if len(ends) else n
    if closed and end < START * n and on.mean() > 0.5:
        end += n
    return float(min(max(end / n, 0.0), 1.0))


# --- the bar and the level ---

def _boxes(mask: np.ndarray) -> tuple[list[tuple[int, int, int, int, int]], np.ndarray]:
    """x, y, width, height and number of each piece, from left to right; the number of the piece at each pixel."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return sorted((*(int(v) for v in stats[i, :4]), i) for i in range(1, n)), labels


def _bar(part: np.ndarray, back: np.ndarray, d: float) -> tuple[float | None, list[tuple[int, int, int, int]]]:
    """How full the one long bar in this part of the screen is, and where bars are."""
    off = np.abs(part.astype(np.float32) - back).max(2)
    bars = []
    long = np.ones((1, max(3, int(0.6 * d))), np.uint8)
    for limit in (18, 24, 30):
        mask = cv2.morphologyEx(cv2.inRange(off, limit, 256), cv2.MORPH_OPEN, long)  # without the text
        for x, y, w, h, i in _boxes(mask)[0]:
            if w > 1.5 * d and h < 0.35 * d and w > 7 * h and h > 2 and 2 < x and x + w < part.shape[1] - 1:
                if np.count_nonzero(mask[y:y + h, x:x + w]) > 0.72 * w * h and _same(off, x, y, w, h):
                    bars.append((x, y, w, h))
        if bars:
            break
    if len(bars) != 1:
        return None, bars
    x, y, w, h = bars[0]
    a = off[y:y + h, x:x + w]
    # the bar may still lean a little: its middle in each column
    ys = np.arange(h)[:, None]
    mid = (np.minimum(a, 40) * ys).sum(0) / np.maximum(np.minimum(a, 40).sum(0), 1)
    line = np.polyval(np.polyfit(np.arange(w), mid, 1), np.arange(w))
    cols = np.arange(w)
    rows = np.clip(np.stack([np.round(line + k) for k in (-1, 0, 1)]).astype(int) + y, 0, part.shape[0] - 1)
    colours = np.median(part[rows, x + cols].astype(np.float32), 0)
    cut = max(2, w // 100)  # the ends are blurred
    return _filled(colours[cut:w - cut], np.zeros(w - 2 * cut, bool), False), bars


def _same(off: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """Above and below is the row's own background: it is a bar and not the edge of a card."""
    sides = off[max(0, y - h // 2 - 4):max(1, y - 3), x:x + w], off[y + h + 3:y + h + h // 2 + 4, x:x + w]
    return all(s.size and np.median(s) < 10 for s in sides)


GLYPH = (20, 28)


def _glyph(grey: np.ndarray) -> np.ndarray:
    """A character in the middle of a small picture of fixed height, ready to be compared. All but the narrow ones
    are made equally wide: fonts differ in that."""
    h, w = grey.shape
    k = (GLYPH[1] - 4) / h
    wide = GLYPH[0] - 4 if w > 0.45 * h else max(1, round(w * k))
    small = cv2.resize(grey.astype(np.float32), (wide, GLYPH[1] - 4), interpolation=cv2.INTER_AREA)
    out = np.zeros((GLYPH[1], GLYPH[0]), np.float32)
    y, x = (GLYPH[1] - small.shape[0]) // 2, (GLYPH[0] - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    out = cv2.GaussianBlur(out, (3, 3), 0)
    out -= out.mean()
    return (out / (np.linalg.norm(out) + 1e-6)).ravel()


def _strokes(digit: int, thick: int) -> list[np.ndarray]:
    """A one without a foot, a round three, a wide four, a six and a nine with a bent back: most screen fonts have them, OpenCV's
    own do not."""
    drawn = []
    for wide in ((16, 24, 32) if digit == 1 else (25, 29)):
        im = np.zeros((120, 120), np.uint8)
        if digit == 1:
            stem = 70 - thick // 2
            cv2.rectangle(im, (stem, 20), (stem + thick, 99), 255, -1)
            left = stem - wide + 6
            flag = [(stem + thick - 2, 20), (left, 36), (left, 36 + thick), (stem + 4, 30 + thick)]
            cv2.fillPoly(im, [np.int32(flag)], 255, cv2.LINE_AA)
        elif digit == 4:
            right, bar = 40 + 2 * (wide - 10), 80 if wide == 25 else 76
            cv2.polylines(im, [np.int32([(right + 12, bar), (28, bar), (right - 8, 22)])], False, 255, thick, cv2.LINE_AA)
            cv2.line(im, (right, 60 if wide == 25 else 22), (right, 98), 255, thick, cv2.LINE_AA)
        elif digit in (6, 9):
            cv2.ellipse(im, (60, 76), (wide, 24), 0, 0, 360, 255, thick, cv2.LINE_AA)
            cv2.ellipse(im, (60, 60), (wide, 40), 0, 90, 310, 255, thick, cv2.LINE_AA)
            im = cv2.rotate(im, cv2.ROTATE_180) if digit == 9 else im
        else:
            cv2.ellipse(im, (58, 40), (wide - 4, 19), 0, -165, 80, 255, thick, cv2.LINE_AA)
            cv2.ellipse(im, (58, 79), (wide, 21), 0, -80, 165, 255, thick, cv2.LINE_AA)
            cv2.line(im, (50, 59), (62, 59), 255, thick, cv2.LINE_AA)
        drawn.append(im)
    return drawn


def _templates() -> tuple[np.ndarray, np.ndarray]:
    """All ten digits in a few of OpenCV's own fonts: six to nine too, so that they are not taken for others."""
    face = cv2.FontFace("sans")
    glyphs, digits = [], []
    for digit in range(10):
        drawn = [im for thick in (8, 12, 17) for im in _strokes(digit, thick)] if digit in (1, 3, 4, 6, 9) else []
        for weight in (300, 400, 600, 800):
            im = np.zeros((120, 120), np.uint8)
            cv2.putText(im, str(digit), (30, 95), 255, face, 80, weight)
            drawn.append(im)
        for font, thick in ((cv2.FONT_HERSHEY_SIMPLEX, 6), (cv2.FONT_HERSHEY_SIMPLEX, 10), (cv2.FONT_HERSHEY_DUPLEX, 6)):
            im = np.zeros((120, 120), np.uint8)
            cv2.putText(im, str(digit), (30, 95), font, 2.8, 255, thick, cv2.LINE_AA)
            drawn.append(im)
        for im in drawn:
            x, y, w, h = cv2.boundingRect(im)
            glyphs.append(_glyph(im[y:y + h, x:x + w]))
            digits.append(digit)
    return np.array(glyphs), np.array(digits)


_KNOWN: list[tuple[np.ndarray, np.ndarray]] = []  # drawn when they are first needed


def _digit(grey: np.ndarray) -> int | None:
    if not _KNOWN:
        _KNOWN.append(_templates())
    glyphs, digits = _KNOWN[0]
    like = glyphs @ _glyph(grey)
    best = int(digits[int(np.argmax(like))])
    if like.max() < LIKE or like.max() - like[digits != best].max() < CLEAR:
        return None
    return best


def _is_slash(mask: np.ndarray) -> bool:
    ys, xs = np.nonzero(mask)
    if len(ys) < 8 or np.ptp(ys) < 5:
        return False
    slope, start = np.polyfit(ys, xs, 1)
    thick = len(ys) / (np.ptp(ys) + 1)
    return -0.8 < slope < -0.12 and np.abs(xs - slope * ys - start).mean() < 0.4 * thick


def _level(part: np.ndarray, back: np.ndarray, bars) -> tuple[int, int] | None:
    """The one "n/m" in this part of the screen."""
    off = np.abs(part.astype(np.float32) - back).max(2)
    for x, y, w, h in bars:
        off[max(0, y - 3):y + h + 3] = 0
    off = cv2.resize(off, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    off = np.maximum(off + 1.5 * (off - cv2.GaussianBlur(off, (0, 0), 5)), 0)  # blurred characters touch each other
    top = float(np.percentile(off, 99))
    if top < 60:
        return None
    found = set()
    for share in (0.28, 0.38, 0.5, 0.62, 0.75):
        pieces, labels = _boxes(cv2.inRange(off, share * top, 1e4))
        if len(pieces) > 400:  # noise
            continue
        boxes = [b for b in pieces if 10 <= b[3] <= 0.5 * off.shape[0]]
        for x, y, w, h, i in boxes:
            if w > h:
                continue
            near = [b for b in boxes if b[4] != i and min(b[1] + b[3], y + h) - max(b[1], y) > 0.6 * min(h, b[3])
                    and 0.55 * h < b[3] < 1.5 * h]
            left = [b for b in near if b[0] + b[2] / 2 < x + w / 2 and x - b[0] - b[2] < 0.6 * h]
            right = [b for b in near if b[0] + b[2] / 2 > x + w / 2 and b[0] - x - w < 0.6 * h]
            if not left or not right or abs(left[-1][3] - right[0][3]) > 0.2 * h:
                continue
            if not _is_slash(labels[y:y + h, x:x + w] == i):
                continue
            a, b = left[-1], right[0]
            if any(0 < c[0] - b[0] - b[2] < 0.28 * h or 0 < a[0] - c[0] - c[2] < 0.28 * h for c in near):
                continue  # more characters belong to it: a date, or a number with two digits ("12/4" can slip through)
            pair = []
            for bx, by, bw, bh, j in (a, b):
                own = labels[by:by + bh, bx:bx + bw]
                grey = off[by:by + bh, bx:bx + bw]
                grey = np.minimum(grey / np.percentile(grey[own == j], 80), 1)
                pair.append(_digit(np.where((own == 0) | (own == j), grey, 0)))
            found.add(tuple(pair))
    found = {p for p in found if None not in p}
    if len(found) != 1:
        return None
    n, m = found.pop()
    return (n, m) if m in TOPS and n <= m else None


# --- all together ---

def _row(flat: np.ndarray, ring, step: float) -> Value:
    v = Value()
    colours = _round(flat, ring)
    if colours is None:
        return v
    around, back = colours
    v.goal, hidden = _mark(around, back)
    v.ring = _filled(around, hidden, True)
    x, y, rx, _ = ring
    part = flat[max(0, int(y - 0.48 * step)):int(y + 0.48 * step), int(x + 1.15 * rx):int(0.99 * flat.shape[1])]
    if part.shape[1] > 2 * rx:
        v.window, bars = _bar(part, back, 2 * rx)
        v.level = _level(part, back, bars)
    return v


def read(frame: np.ndarray) -> Fitness:
    """What the Fitness app shows. Everything is unknown when the app is not on the screen."""
    for quad in find_phones(frame):
        flat = straighten(frame, quad)
        rings = find_rings(flat)
        if rings:
            step = (rings[2][1] - rings[0][1]) / 2
            f = Fitness(*(_row(flat, r, step) for r in rings))
            if f.seen:
                return f
    return Fitness()
