"""Fast local reflexes: minimap GPS-route tracking, steering law and stuck detection.

Runs every frame (15-30 FPS) with no network calls. All geometry is expressed as
fractions of the frame so it survives any capture resolution; tune
``MinimapConfig`` for your HUD layout/safe-zone setting.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from functools import lru_cache

import cv2
import numpy as np

from capture import width_16_9

TUNED_AT = 24.0  # pictures per second when the steering below was tuned; it works the same at any other rate

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

# Named route/pin colours (OpenCV HSV, H 0-179). Game profiles pick from these, so a new game is
# configured with names ("purple", "yellow") instead of raw numbers.
ROUTE_COLORS: dict[str, HsvRange] = {
    "teal": ((78, 120, 120), (95, 255, 255)),  # GTA VI waypoint route; Cyberpunk gig routes
    "purple": ((128, 70, 90), (165, 255, 255)),  # GTA V player-waypoint route
    "yellow": ((18, 110, 140), (36, 255, 255)),  # mission / quest routes (GTA V, VI, Cyberpunk)
}


def color_ranges(names) -> dict[str, HsvRange]:
    """HSV ranges for the named colours (unknown names are ignored)."""
    return {n: ROUTE_COLORS[n] for n in names if n in ROUTE_COLORS}


@dataclass(frozen=True)
class MinimapLayout:
    """One size the game draws its minimap at (GTA VI: depends on the player's minimap setting)."""

    roi: tuple[float, float, float, float]
    center: tuple[float, float]


@dataclass
class MinimapConfig:
    # Minimap bounding box as fractions of the frame (x0, y0, x1, y1).
    # Measured on GTA VI (PS4, default HUD) from the cropped video area.
    roi: tuple[float, float, float, float] = (0.017, 0.758, 0.234, 0.970)
    # OpenCV HSV ranges (H 0-179). GTA VI draws the waypoint route teal/cyan;
    # purple/yellow kept for mission routes / other HUD themes.
    hsv_ranges: dict[str, HsvRange] = field(default_factory=lambda: color_ranges(("teal", "purple", "yellow")))
    # Only route pixels in this annulus (fractions of the minimap half-size) steer us:
    # the inner radius skips the player arrow, the outer limits look-ahead.
    inner_radius: float = 0.12
    outer_radius: float = 1.30  # GTA VI's minimap is wide and the arrow sits near the bottom
    # Player-arrow position inside the minimap (fractions of its box).
    center: tuple[float, float] = (0.495, 0.76)
    min_pixels: int = 25
    # Steer toward the point this far along the route (fractions of the minimap half-size). Further
    # ahead cuts across bends, over the pavement.
    look_ahead: float = 0.6
    # ... but never so far that the straight way there leaves the route by more than this (same unit;
    # 0.05 is about 2 m on GTA VI's big minimap): in a bend, and beside the line, the aim comes closer.
    aim_off: float = 0.05
    aim_nearest: float = 0.3
    # A route is a line: pieces shorter than this (fraction of the frame height) are map icons, the
    # ring around the destination, or scenery. GTA VI's icons are ~0.025-0.035.
    min_length: float = 0.045
    # Other sizes this game draws the minimap at. With any set, the tracker looks for the player
    # arrow (white on a black disc, always at ``center``) to tell which size is on screen, or that
    # the game is hiding the minimap; ``roi``/``center`` above is the first candidate.
    alternatives: tuple[MinimapLayout, ...] = ()
    hide_after_s: float = 0.4  # so long without the arrow before the minimap counts as hidden


@dataclass
class GpsReading:
    found: bool
    angle: float  # radians, 0 = straight ahead (minimap up), + = right
    error: float  # normalised steering error in [-1, 1]
    pixels: int
    roi_px: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels
    center_px: tuple[int, int]
    color: str | None = None
    mask: np.ndarray | None = None
    # Where the vehicle points on the minimap (same scale as ``angle``). The map turns with the
    # camera, which lags behind the vehicle in turns. None = the game's arrow could not be read.
    heading: float | None = None
    # The next sharp turn on the visible route: how sharp (radians, + = right; 0 = none in sight) and how
    # far along the route (fractions of the minimap half-size; about 40 m each on GTA VI's big minimap).
    turn: float = 0.0
    turn_at: float = math.inf
    # The route's points in pixels from the player's arrow, AIM_STEP apart, and what is needed to aim at them.
    way: tuple[tuple[float, float], ...] = ()
    half: float = 1.0  # the minimap's half-size in pixels
    aim_off: float = 3.0  # pixels

    def after(self, lead: float) -> "GpsReading":
        """The same route as it will look when the vehicle has followed it for another ``lead`` (minimap
        half-sizes). The picture is late: by the time the stick moves, the vehicle is there already. It keeps
        its distance from the line on the way, and turns as much as the road does."""
        lead = min(lead, MOST_LEAD)
        steps = lead / AIM_STEP
        if not self.found or lead <= 0.0 or len(self.way) <= BEND + 1:
            return self
        way, last = self.way, len(self.way) - 1

        def at(i: float) -> tuple[float, float]:
            a, part = min(int(i), last), i % 1
            b = min(a + 1, last)
            return way[a][0] * (1 - part) + way[b][0] * part, way[a][1] * (1 - part) + way[b][1] * part

        def direction(i: float) -> float:
            (x0, y0), (x1, y1) = at(i), at(min(i + BEND, last))
            return math.atan2(x1 - x0, y0 - y1)

        (x0, y0), (x1, y1) = way[0], at(steps)
        bend = math.remainder(direction(steps) - direction(0), math.tau)
        px, py, c, s = x1 - x0, y1 - y0, math.cos(bend), math.sin(bend)
        first = round(steps)
        most = len(way) - round(MOST_LEAD / AIM_STEP)  # as far beyond the vehicle as without a delay
        x, y = aim_point([((x - px) * c + (y - py) * s, (y - py) * c - (x - px) * s)
                          for x, y in way[first:first + max(1, most)]], (0.0, 0.0), self.aim_off)
        angle = math.atan2(x, -y)
        return replace(self, angle=angle, error=max(-1.0, min(1.0, angle / (math.pi / 2))),
                       turn_at=max(0.0, self.turn_at - lead))

    def for_vehicle(self) -> "GpsReading":
        """The same route with the error measured from the vehicle's nose instead of the camera."""
        if not self.found or self.heading is None:
            return self
        turn = math.remainder(self.angle - self.heading, math.tau)
        return replace(self, error=max(-1.0, min(1.0, turn / (math.pi / 2))))


BEND = 6  # steps over which the road's direction is measured
AIM_STEP, MOST_LEAD = 0.05, 0.3  # minimap half-sizes; 0.3 is 0.4 s at 100 km/h on GTA VI's big minimap
TURN_STEP, TURN_REACH = 0.15, 1.65  # the route is measured every step up to there (minimap half-sizes)
SHARP_TURN = math.radians(45)  # gentler bends need no braking


def next_turn(points: list[tuple[float, float]], first: float = 0.3, step: float = TURN_STEP) -> tuple[float, float]:
    """(turn, distance) of the first sharp turn on a route given as points ``step`` apart, the first one
    ``first`` ahead of the player; (0, inf) when there is none."""
    if len(points) < 3 or points[0] == points[2]:  # the line starts far from the player: parked beside the road
        return 0.0, math.inf
    # Directions over two steps: over one, a bump in the line's edge looks like a bend.
    way = [(first + (i + 1) * step, math.atan2(b[0] - a[0], a[1] - b[1]))
           for i, (a, b) in enumerate(zip(points, points[2:])) if math.dist(a, b) > 2]
    for i, (at, _) in enumerate(way):
        bends = [math.remainder(w - way[0][1], math.tau) for _, w in way[i:i + 3]]
        if abs(bends[0]) >= SHARP_TURN:
            return max(bends, key=abs), at
    return 0.0, math.inf


def aim_point(way: list[tuple[float, float]], player: tuple[float, float], off: float) -> tuple[float, float]:
    """The furthest of these route points (nearest first) that can be reached in a straight line without
    leaving the route by more than ``off``. A point past a bend would lead across the pavement."""
    best = way[0]
    for i in range(1, len(way)):
        dx, dy = way[i][0] - player[0], way[i][1] - player[1]
        length = math.hypot(dx, dy)
        if length < 1 or any(abs((x - player[0]) * dy - (y - player[1]) * dx) > off * length for x, y in way[:i]):
            break
        best = way[i]
    return best


@lru_cache(maxsize=8)
def _wide_layouts(layouts: tuple[MinimapLayout, ...], part: float) -> tuple[MinimapLayout, ...]:
    """Where the minimap can be in an ultrawide picture, of which 16:9 would be this ``part``: in the corner, or
    where 16:9 has it. Nobody knows, so the player arrow has to tell."""
    return tuple(MinimapLayout((left + lay.roi[0] * part, lay.roi[1], left + lay.roi[2] * part, lay.roi[3]), lay.center)
                 for left in (0.0, (1.0 - part) / 2) for lay in layouts)


def _washed_out(gray: np.ndarray) -> tuple[float, float] | None:
    """(black, white) of a part of the picture with a HUD arrow in it, when neither is what it should be: HDR
    that is shown without being converted. None for a normal picture: the arrow and its disc are black and white."""
    lo, hi, _, _ = cv2.minMaxLoc(gray)
    return (lo, hi) if lo > 36 and 60 < hi - lo and hi < 225 else None


def _restored(picture: np.ndarray, levels: tuple[float, float] | None) -> np.ndarray:
    """The picture with its black and white where they belong, so that the measured colours hold again."""
    if levels is None:
        return picture
    lo, hi = levels
    return cv2.LUT(picture, np.uint8(np.clip(15 + (np.arange(256) - lo) * min(1.7, 235 / (hi - lo)), 0, 255)))


_RING = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)


def _gray_around(frame: np.ndarray, layouts: tuple[MinimapLayout, ...]) -> np.ndarray:
    """A grey picture as large as the frame, but only filled in where the minimap can be: the rest is not
    needed and takes most of the time."""
    h, w = frame.shape[:2]
    gray = np.zeros((h, w), np.uint8)
    for lay in layouts:
        x0, y0, x1, y1 = lay.roi
        room = 0.15 * (y1 - y0) * h + 4  # an arrow at the edge of the box
        ax, bx = max(0, int(x0 * w - room)), min(w, int(x1 * w + room))
        ay, by = max(0, int(y0 * h - room)), min(h, int(y1 * h + room))
        if ax < bx and ay < by:
            gray[ay:by, ax:bx] = cv2.cvtColor(frame[ay:by, ax:bx], cv2.COLOR_BGR2GRAY)
    return gray


def _arrow_score(gray: np.ndarray, lay: MinimapLayout) -> int:
    """``_disc_score`` at the spot this layout puts the player arrow."""
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = lay.roi
    # radius: inside the disc, outside the arrow: it must not reach the street around the disc
    return _disc_score(gray, (x0 + lay.center[0] * (x1 - x0)) * w, (y0 + lay.center[1] * (y1 - y0)) * h,
                       0.033 * (y1 - y0) * h)


def _disc_score(gray: np.ndarray, cx: float, cy: float, radius: float) -> int:
    """Contrast (grey levels) between an arrow and the disc around it: white on black, or black on
    white (GTA VI inverts it at times). Works for any heading: only the centre and a ring count."""
    h, w = gray.shape[:2]
    pad = int(radius) + 3
    if not (pad < cx < w - pad - 1 and pad < cy < h - pad - 1):
        return 0
    core = max(1, round(radius / 2.2))
    # All nine places at once: one call for each of them takes three times as long.
    px = (round(cx) + np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1]))[:, None]
    py = (round(cy) + np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1]))[:, None]
    rings = gray[np.rint(py + radius * np.sin(_RING)).astype(int), np.rint(px + radius * np.cos(_RING)).astype(int)]
    low, high = np.percentile(rings, (20, 80), axis=1).astype(int)
    yy, xx = np.mgrid[-core:core + 1, -core:core + 1].reshape(2, 1, -1)
    centres = gray[py + yy, px + xx].astype(int)
    return max(0, int((centres.max(axis=1) - high).max()), int((low - centres.min(axis=1)).max()))


_ARROW_N = 96  # side of the arrow picture below
_ARROW_UNIT = 24.0  # its scale: pixels per sqrt(arrow area)


def _arrow_picture() -> np.ndarray:
    """GTA VI's player arrow (a triangle with a notch in its tail) pointing up, area 1 in units of
    ``_ARROW_UNIT``, its centre of mass in the middle, blurred like the few pixels it has on screen."""
    pts = np.array([(0.0, -0.56), (0.47, 0.50), (0.0, 0.26), (-0.47, 0.50)]) * 100
    big = np.zeros((201, 201), np.uint8)
    cv2.fillPoly(big, [np.int32(np.rint(pts + 100))], 255)
    m = cv2.moments(big, binaryImage=True)
    k = _ARROW_UNIT / math.sqrt(m["m00"])
    mid = (_ARROW_N - 1) / 2
    move = np.array([[k, 0, mid - k * m["m10"] / m["m00"]], [0, k, mid - k * m["m01"] / m["m00"]]])
    pic = cv2.warpAffine(big, move, (_ARROW_N, _ARROW_N), flags=cv2.INTER_AREA).astype(np.float32) / 255
    return cv2.GaussianBlur(pic, (0, 0), 0.11 * _ARROW_UNIT)


_ARROW = _arrow_picture()
_ANGLES = np.deg2rad(np.arange(0, 360, 5)).astype(np.float32)


def _arrow_heading(gray: np.ndarray, lay: MinimapLayout, least: float = 0.8) -> float | None:
    """Which way the player arrow points: radians, 0 = minimap up, + = right. Compares the arrow with
    a picture of it at every angle; it is only ~6 pixels tall, too few to look for its tip."""
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = lay.roi
    box_h = (y1 - y0) * h
    cx = round((x0 + lay.center[0] * (x1 - x0)) * w)
    cy = round((y0 + lay.center[1] * (y1 - y0)) * h)
    r = max(6, round(0.085 * box_h))
    if not (r <= cx < w - r and r <= cy < h - r):
        return None
    patch = gray[cy - r:cy + r + 1, cx - r:cx + r + 1].astype(np.float32)
    n = 2 * r + 1
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    k = max(1, round(0.016 * box_h))
    core = patch[r - k:r + k + 1, r - k:r + k + 1]
    disc = patch[np.hypot(xx - r, yy - r) <= 0.05 * box_h]
    if core.mean() < np.median(disc):  # black arrow on a white disc
        patch, core, disc = 255 - patch, 255 - core, 255 - disc
    lo, hi = float(np.percentile(disc, 20)), float(core.max())
    if hi - lo < 60:
        return None
    ink = np.clip((patch - lo) / (hi - lo), 0.0, 1.0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0.5).astype(np.uint8), connectivity=8)
    ky, kx = np.unravel_index(int(np.argmax(core)), core.shape)
    i = int(labels[r - k + ky, r - k + kx])  # the shape in the middle of the disc
    if i == 0:
        return None
    bx, by, bw, bh, area = stats[i]
    if bx == 0 or by == 0 or bx + bw == n or by + bh == n or area < 8:
        return None  # joined to something else: an icon covers the arrow
    weight = np.where(cv2.dilate((labels == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, ink, 0.0)
    weight[weight < 0.25] = 0.0
    total = float(weight.sum())
    dx = xx - float((weight * xx).sum()) / total
    dy = yy - float((weight * yy).sum()) / total
    near = np.hypot(dx, dy) < 0.06 * box_h
    dx, dy, seen = dx[near], dy[near], weight[near]
    k = _ARROW_UNIT / math.sqrt(total)
    sin, cos = np.sin(_ANGLES)[:, None], np.cos(_ANGLES)[:, None]
    # every pixel turned back by every angle, then looked up in the picture
    u = np.rint((cos * dx + sin * dy) * k + (_ARROW_N - 1) / 2).astype(int).clip(0, _ARROW_N - 1)
    v = np.rint((cos * dy - sin * dx) * k + (_ARROW_N - 1) / 2).astype(int).clip(0, _ARROW_N - 1)
    want = _ARROW[v, u]
    want = want - want.mean(axis=1, keepdims=True)
    seen = seen - seen.mean()
    score = want @ seen / (np.linalg.norm(want, axis=1) * float(np.linalg.norm(seen)) + 1e-6)
    i = int(np.argmax(score))
    if score[i] < least:
        return None
    a, b, c = float(score[i - 1]), float(score[i]), float(score[(i + 1) % len(score)])
    bend = a - 2 * b + c
    fine = 0.5 * (a - c) / bend if bend < -1e-9 else 0.0  # between two steps
    return math.remainder(float(_ANGLES[i]) + fine * math.radians(5), math.tau)


ARROW_CONTRAST = 140  # _disc_score on real footage: ~210 with the arrow there, under 100 without
ARROW_WEAK = 100  # from here on it counts too if it has the arrow's shape: small and pointing sideways, or pale
ARROW_SURE = 0.9  # how much like it: drawn arrows 0.97 and more, round specks in the scenery up to 0.83


class _HudPresence:
    """Is this HUD part on screen? Judged by its arrow marker. An icon can cover the marker for a
    moment, so it takes ``hide_after_s`` without it; and if the marker was never found (unusual
    HUD), its absence proves nothing and the part counts as visible."""

    def __init__(self) -> None:
        self.hidden = False
        self.seen = False  # ever
        self._misses = 0
        self._seen_t = 0.0
        self.score = 0  # of the last picture

    def update(self, score: int, hide_after_s: float, now: float) -> bool:
        """Feed one frame's marker score; returns True when the marker is there now."""
        self.score = score
        if score >= ARROW_CONTRAST:
            self.seen, self._misses, self.hidden, self._seen_t = True, 0, False, now
            return True
        self._misses += 1
        # After a gap in the video one picture alone does not count.
        self.hidden = self.seen and self._misses >= 3 and now - self._seen_t >= hide_after_s
        return False


class GpsTracker:
    def __init__(self, cfg: MinimapConfig | None = None) -> None:
        self.cfg = cfg or MinimapConfig()
        self.layout = 0  # which of cfg.roi + cfg.alternatives is on screen
        self._presence = _HudPresence()
        self._heading: float | None = None  # of the arrow in the current frame
        self._levels: tuple[float, float] | None = None  # its black and white when it is washed out
        self._wide = False  # ultrawide: the arrow has to say in every picture where the minimap is
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._weights: np.ndarray | None = None

    @property
    def hidden(self) -> bool:
        """The game is not showing the minimap (dynamic minimap, autodrive, cutscene, menu)."""
        return self._presence.hidden

    @property
    def shown(self) -> bool:
        """The minimap is certainly on screen: its player arrow was found (``hidden`` is False too when
        the arrow was never found)."""
        return self._presence.seen and not self._presence.hidden

    def _pick_layout(self, frame: np.ndarray, now: float) -> MinimapLayout:
        self._heading = None
        self._levels, self._wide = None, False
        layouts = (MinimapLayout(self.cfg.roi, self.cfg.center), *self.cfg.alternatives)
        if len(layouts) == 1:
            return layouts[0]
        width = width_16_9(frame)
        if width != frame.shape[1]:
            self._wide, layouts = True, _wide_layouts(layouts, width / frame.shape[1])
        gray = _gray_around(frame, layouts)
        scores = [_arrow_score(gray, lay) for lay in layouts]
        best = int(np.argmax(scores))
        score = scores[best]
        if ARROW_WEAK <= score < ARROW_CONTRAST:
            self._heading = _arrow_heading(gray, layouts[best], ARROW_SURE)
            if self._heading is not None:
                score = ARROW_CONTRAST
        if self._presence.update(score, self.cfg.hide_after_s, now):
            if self._heading is None:
                self._heading = _arrow_heading(gray, layouts[best])
            if best != self.layout:
                self.layout, self._weights = best, None
        self.layout = min(self.layout, len(layouts) - 1)
        lay = layouts[self.layout]
        if self.shown:
            h, w = gray.shape
            self._levels = _washed_out(gray[int(lay.roi[1] * h):int(lay.roi[3] * h), int(lay.roi[0] * w):int(lay.roi[2] * w)])
        return lay

    def again(self, last: GpsReading) -> GpsReading:
        """No new picture has come: the last reading still holds, but the time without a minimap goes on."""
        if self.cfg.alternatives:
            self._presence.update(self._presence.score, self.cfg.hide_after_s, time.monotonic())
        return GpsReading(False, 0.0, 0.0, 0, last.roi_px, last.center_px) if self.hidden else last

    def _lines_only(self, mask: np.ndarray, min_len: float) -> np.ndarray:
        """Drop the pieces of ``mask`` that are too short to be a route (icons, leaves)."""
        # Join pieces split by an icon's outline or by video compression before measuring them.
        joined = cv2.dilate(mask, self._kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        size = np.hypot(stats[:, cv2.CC_STAT_WIDTH] - 2, stats[:, cv2.CC_STAT_HEIGHT] - 2)
        keep = size >= min_len
        keep[0] = False
        return np.where(keep[labels], mask, 0).astype(np.uint8) if n > 1 else mask

    def _points_ahead(self, mask: np.ndarray, cx: int, cy: int, reaches: list[float]) -> list[tuple[float, float]]:
        """The points this many pixels (ascending) along the route, walking along the line from the player.
        Averaging the whole visible route instead would cut across bends and react to turns that come
        later. The route's end is the last point, however far it was meant to be.
        Each step only looks at the few pixels around the last one: on the whole minimap this walk took most of
        the time of a picture."""
        h, w = mask.shape[:2]
        road = cv2.dilate(mask, self._kernel)  # bridges one-pixel breaks
        ys, xs = np.nonzero(road)
        if xs.size == 0:
            return []
        d = np.hypot(xs - cx, ys - cy)
        i = int(np.argmin(d))
        gap = float(d[i])  # the line starts a little ahead of the arrow
        x0, y0 = int(xs[i]), int(ys[i])  # the box that ``edge`` lies in
        edge = np.full((1, 1), 255, np.uint8)
        road[y0, x0] = 0  # what was walked over is taken out
        steps, points = 0.0, []
        for reach in reaches:
            while steps < reach - gap:
                left, up = min(1, x0), min(1, y0)
                right, down = min(1, w - x0 - edge.shape[1]), min(1, h - y0 - edge.shape[0])
                here = road[y0 - up:y0 + edge.shape[0] + down, x0 - left:x0 + edge.shape[1] + right]
                new = cv2.bitwise_and(cv2.dilate(cv2.copyMakeBorder(edge, up, down, left, right, cv2.BORDER_CONSTANT,
                                                                    value=0), self._kernel), here)
                bx, by, bw, bh = cv2.boundingRect(new)
                if not bw:  # the visible route ends here: aim at its end
                    return [*points, self._middle(edge, x0, y0)]
                here[new > 0] = 0
                edge = new[by:by + bh, bx:bx + bw]
                x0, y0 = x0 - left + bx, y0 - up + by
                steps += 1.0
            points.append(self._middle(edge, x0, y0))
        return points

    @staticmethod
    def _middle(edge: np.ndarray, x0: int = 0, y0: int = 0) -> tuple[float, float]:
        """``x0``, ``y0``: where the piece ``edge`` starts."""
        ey, ex = np.nonzero(edge)
        # Near a fork or with the player mid-line the front has two ends: take the one further ahead.
        n, labels = cv2.connectedComponents(edge, connectivity=8)
        if n > 2:
            of = labels[ey, ex]
            k = min(range(1, n), key=lambda c: float(ey[of == c].mean()))
            ey, ex = ey[of == k], ex[of == k]
        return float((ex + x0).mean()), float((ey + y0).mean())

    def _annulus_weights(self, h: int, w: int, center: tuple[float, float]) -> np.ndarray:
        if self._weights is not None and self._weights.shape == (h, w):
            return self._weights
        cx, cy = center[0] * w, center[1] * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot(xx - cx, yy - cy) / (0.5 * min(h, w))
        weights = ((r >= self.cfg.inner_radius) & (r <= self.cfg.outer_radius)).astype(np.float32)
        # Prefer nearer pixels slightly: they describe the next turn, not the one after.
        weights *= 1.0 / (0.35 + r)
        self._weights = weights
        return weights

    def analyze(self, frame: np.ndarray, now: float | None = None) -> GpsReading:
        fh, fw = frame.shape[:2]
        lay = self._pick_layout(frame, time.monotonic() if now is None else now)
        x0, y0, x1, y1 = lay.roi
        rx0, ry0, rx1, ry1 = int(x0 * fw), int(y0 * fh), int(x1 * fw), int(y1 * fh)
        roi = frame[ry0:ry1, rx0:rx1]
        h, w = roi.shape[:2]
        cx, cy = int(lay.center[0] * w), int(lay.center[1] * h)
        center_px = (rx0 + cx, ry0 + cy)
        empty = GpsReading(False, 0.0, 0.0, 0, (rx0, ry0, rx1, ry1), center_px)
        if h < 8 or w < 8 or self.hidden or self._wide and self._heading is None:
            return empty

        hsv = cv2.cvtColor(_restored(roi, self._levels), cv2.COLOR_BGR2HSV)
        weights = self._annulus_weights(h, w, lay.center)
        # "name~1" ranges belong to "name" (a sampled colour whose hue wraps around red).
        masks: dict[str, np.ndarray] = {}
        for name, (lo, hi) in self.cfg.hsv_ranges.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            base = name.split("~")[0]
            masks[base] = m if base not in masks else cv2.bitwise_or(masks[base], m)
        best: tuple[int, str, np.ndarray] | None = None
        for name, m in masks.items():
            m = self._lines_only(cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel), self.cfg.min_length * fh)
            n = int(np.count_nonzero(m & (weights > 0).astype(np.uint8) * 255))
            if best is None or n > best[0]:
                best = (n, name, m)
        if best is None:  # no colours configured
            return empty
        n, color, mask = best
        if n < self.cfg.min_pixels:
            return GpsReading(False, 0.0, 0.0, n, empty.roi_px, center_px, None, mask)

        route = np.where(weights > 0, mask, 0).astype(np.uint8)
        half = 0.5 * min(h, w)
        near, far = min(self.cfg.aim_nearest, self.cfg.look_ahead), self.cfg.look_ahead
        steps = max(1, round((far - near) / AIM_STEP))
        more = round(MOST_LEAD / AIM_STEP)  # for ``GpsReading.after``
        way = self._points_ahead(route, cx, cy,
                                 [half * (near + (far - near) * i / steps) for i in range(steps + 1 + more)])
        off = max(3.0, self.cfg.aim_off * half)
        px, py = aim_point(way[:steps + 1], (cx, cy), off) if way else (cx, cy - 1)
        reaches = [half * (0.3 + TURN_STEP * i) for i in range(round((TURN_REACH - 0.3) / TURN_STEP) + 1)]
        k = 2 if h >= 150 else 1  # half the size is plenty for this, and about 8 times faster
        small = mask if k == 1 else np.where(cv2.resize(mask, (w // k, h // k), interpolation=cv2.INTER_AREA) > 90,
                                             np.uint8(255), np.uint8(0))
        turn, turn_at = next_turn(self._points_ahead(small, cx // k, cy // k, [v / k for v in reaches]))
        mx, my = px - cx, py - cy
        angle = math.atan2(mx, -my)  # 0 = up, +right
        error = max(-1.0, min(1.0, angle / (math.pi / 2)))
        return GpsReading(True, angle, error, n, empty.roi_px, center_px, color, mask, self._heading,
                          turn, turn_at, tuple((x - cx, y - cy) for x, y in way), half, off)


@dataclass
class CompassConfig:
    """Top-of-screen compass strip with the waypoint pin (GTA VI default HUD)."""

    enabled: bool = True  # False for games without a compass bar (GTA V, Cyberpunk 2077)
    roi: tuple[float, float, float, float] = (0.33, 0.0, 0.67, 0.11)  # search area, frame fractions
    center_x: float = 0.5  # player heading marker, frame fraction
    half_span: float = 0.15  # half the strip width, frame fraction -> error of +/-1
    hsv_ranges: dict[str, HsvRange] = field(default_factory=lambda: color_ranges(("teal", "yellow")))  # waypoint, mission
    min_area: float = 0.000012  # blob area as a fraction of the frame (~7 px at 1024x576)
    pin_y: tuple[float, float] = (0.045, 0.07)  # pins sit on one row: anything above/below is scenery
    heading: tuple[float, float] = (0.5, 0.034)  # the arrow in the middle of the bar, frame fractions
    hide_after_s: float = 0.4  # so long without that arrow before the bar counts as hidden
    ring: float = 0.055  # width (fraction of the frame height) of the selected pin with its ring
    # GTA VI: the destination is a drop with a hole (or any icon inside a ring). Other teal icons are the
    # player's own car and home. Close by, the drop leaves the bar and stands in the picture itself.
    drop_pin: bool = True
    focal: float = 0.584  # of the picture's width: about 81 degrees, measured on a PS5


@dataclass
class CompassReading:
    found: bool
    error: float  # -1 (target far left / behind-left) .. +1 (far right)
    marker_px: tuple[int, int] | None
    roi_px: tuple[int, int, int, int]
    center_x_px: int
    color: str | None = None


def _drop_shape() -> np.ndarray:
    m = np.zeros((40, 36), np.uint8)
    cv2.circle(m, (18, 17), 17, 255, -1)
    cv2.fillPoly(m, [np.array([(4, 26), (32, 26), (18, 39)], np.int32)], 255)
    cv2.circle(m, (18, 17), 7, 0, -1)
    return m > 0


_DROP = _drop_shape()
_DROP_LIKE = 0.62  # overlap with that shape: real pins 0.65-0.86, car and home icons at most 0.53


def _drops(mask: np.ndarray, frame_h: int) -> list[tuple[float, float, float, float]]:
    """(x, y, area, likeness) of every destination drop in a teal mask."""
    out = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lo, hi = 0.012 * frame_h, 0.03 * frame_h  # the drop is 0.016 wide and 0.018 high
    for i in np.flatnonzero((stats[:, 2] > lo) & (stats[:, 2] < hi) & (stats[:, 3] > 1.2 * lo) & (stats[:, 3] < hi)):
        if i == 0:
            continue
        x, y, w, h, area = stats[i].tolist()
        blob = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        blob = cv2.resize(blob, _DROP.shape[::-1], interpolation=cv2.INTER_LINEAR) > 127
        like = float((blob & _DROP).sum() / (blob | _DROP).sum())
        if like >= _DROP_LIKE and blob[14:20, 15:21].mean() < 0.4:  # the hole
            out.append((x + w / 2, y + h / 2, float(area), like))
    return out


def _is_ring(mask: np.ndarray, x: float, y: float, frame_h: int) -> bool:
    """Is there a ring of arcs around this point, with a gap between it and the icon inside?"""
    r = 0.03 * frame_h
    x0, y0 = max(0, int(x - r)), max(0, int(y - r))
    ys, xs = np.nonzero(mask[y0:int(y + r) + 1, x0:int(x + r) + 1])
    if xs.size < 8:
        return False
    dx, dy = xs + x0 + 0.5 - x, ys + y0 + 0.5 - y
    dist = np.hypot(dx, dy) / frame_h
    arcs = (dist > 0.016) & (dist < 0.028)
    sides = [((dx * a > 0) & (dy * b > 0) & arcs).sum() for a in (-1, 1) for b in (-1, 1)]
    return min(sides) >= 2 and arcs.mean() > 0.4


class CompassTracker:
    def __init__(self, cfg: CompassConfig | None = None) -> None:
        self.cfg = cfg or CompassConfig()
        self._presence = _HudPresence()

    @staticmethod
    def _pins(blobs: np.ndarray, width: float) -> list[tuple[float, float, float]]:
        """(x, y, area) per pin. The selected pin is an icon inside a ring of four arcs, which are
        separate blobs: blobs that fit in one ring are one pin, centred on their common box (and not
        on whichever arc is biggest)."""
        groups: list[list[float]] = []  # x0, y0, x1, y1, area
        for x, y, w, h, area in sorted(blobs.tolist()):
            g = groups[-1] if groups else None
            if g and max(g[2], x + w) - g[0] <= width and max(g[3], y + h) - min(g[1], y) <= width:
                groups[-1] = [g[0], min(g[1], y), max(g[2], x + w), max(g[3], y + h), g[4] + area]
            else:
                groups.append([x, y, x + w, y + h, area])
        return [((g[0] + g[2]) / 2, (g[1] + g[3]) / 2, g[4]) for g in groups]

    def analyze(self, frame: np.ndarray, now: float | None = None) -> CompassReading:
        fh, fw = frame.shape[:2]
        x0, y0, x1, y1 = self.cfg.roi
        # The bar is in the middle, as large as in 16:9. About a game that somebody else described, nothing is known.
        wide = width_16_9(frame) if self.cfg.drop_pin else fw
        left = (fw - wide) / 2
        rx0, ry0, rx1, ry1 = int(left + x0 * wide), int(y0 * fh), int(left + x1 * wide), int(y1 * fh)
        cx = int(left + self.cfg.center_x * wide)
        empty = CompassReading(False, 0.0, None, (rx0, ry0, rx1, ry1), cx)
        roi = frame[ry0:ry1, rx0:rx1]
        if not self.cfg.enabled or roi.size == 0:
            return empty
        band = cv2.cvtColor(frame[:max(ry1, 1)], cv2.COLOR_BGR2GRAY)
        hx, hy = self.cfg.heading
        score = _disc_score(band, left + hx * wide, hy * fh, 0.0078 * fh)
        levels = _washed_out(band[ry0:ry1, rx0:rx1])
        if levels is not None and score >= ARROW_WEAK:
            score = int(score * 235 / (levels[1] - levels[0]))
        self._presence.update(score, self.cfg.hide_after_s, time.monotonic() if now is None else now)
        if self._presence.hidden or wide != fw and not self._presence.seen:
            return empty
        if not self._presence.seen:
            levels = None
        hsv = cv2.cvtColor(_restored(roi, levels), cv2.COLOR_BGR2HSV)
        min_area = self.cfg.min_area * fw * fh
        best: tuple[float, float, float, str] | None = None  # area, x, y, colour
        for name, (lo, hi) in self.cfg.hsv_ranges.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            pins = self._pins(stats[1:n], self.cfg.ring * fh)
            if self.cfg.drop_pin and name == "teal":
                pins = [p for p in pins if _is_ring(m, p[0], p[1], fh)] + [d[:3] for d in _drops(m, fh)]
            for x, y, area in pins:
                if (area >= min_area and self.cfg.pin_y[0] <= (ry0 + y) / fh <= self.cfg.pin_y[1]
                        and (best is None or area > best[0])):
                    best = (area, x, y, name)
        if self.cfg.drop_pin and (best is None or best[3] != "teal"):
            near = self._in_picture(frame, empty, levels)
            if near is not None:
                return near
        if best is None:
            return empty
        _, mx, my, color = best
        mx_px, my_px = int(rx0 + mx), int(ry0 + my)
        err = max(-1.0, min(1.0, (mx_px - cx) / (self.cfg.half_span * wide)))
        return CompassReading(True, err, (mx_px, my_px), empty.roi_px, cx, color)

    def again(self, last: CompassReading) -> CompassReading:
        """See GpsTracker."""
        if self.cfg.enabled:
            self._presence.update(self._presence.score, self.cfg.hide_after_s, time.monotonic())
        return CompassReading(False, 0.0, None, last.roi_px, last.center_x_px) if self._presence.hidden else last

    def _in_picture(self, frame: np.ndarray, empty: CompassReading,
                    levels: tuple[float, float] | None = None) -> CompassReading | None:
        """The destination's drop in the picture, with the distance below it. When the destination is out
        of view, the drop waits at the left or right edge."""
        if "teal" not in self.cfg.hsv_ranges or not self._presence.seen:
            return None
        fh, fw = frame.shape[:2]
        scale = min(1.0, 1280 / fw)
        img = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        top = int(0.10 * h)  # below the bar, above the minimap
        view = img[top:int(0.75 * h)]
        lo, hi = self.cfg.hsv_ranges["teal"]
        hsv = cv2.cvtColor(_restored(view, levels), cv2.COLOR_BGR2HSV)
        found = None
        for x, y, _, like in _drops(cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)), h):
            at_edge = min(x, w - x) < 0.03 * w
            if not at_edge:
                text = hsv[int(y + 0.017 * h):int(y + 0.042 * h), max(0, int(x - 0.02 * h)):int(x + 0.02 * h)]
                if ((text[..., 1] < 70) & (text[..., 2] > 150)).sum() < 6e-5 * h * h:
                    continue
            if found is None or like > found[2]:
                found = (x, y, like, at_edge)
        if found is None:
            return None
        x, y, _, at_edge = found
        side = x / w - self.cfg.center_x
        # The bar shows about 83 degrees to each side; bring the angle in the picture to that scale.
        err = math.copysign(1.0, side) if at_edge else math.degrees(math.atan(side * fw / width_16_9(frame) / self.cfg.focal)) / 83
        return CompassReading(True, err, (int(x / scale), int((y + top) / scale)), empty.roi_px, empty.center_x_px, "teal")


def steering_source(route: GpsReading, compass: CompassReading, prefer_compass: bool = False):
    """Pick what to steer by: the minimap route follows roads, the compass gives the straight
    bearing to the target. Driving prefers the route; on foot (or route lost) the compass."""
    first, second = (compass, route) if prefer_compass else (route, compass)
    if first.found:
        return first
    if second.found:
        return second
    return route


@dataclass
class ReflexOutput:
    steer: float
    throttle: float
    brake: float


def destination_close(frame: np.ndarray, reading: GpsReading) -> bool:
    """Is the destination's drop right beside the player on the minimap (about 35 m or less in a car)?"""
    x0, y0, _, _ = reading.roi_px
    cx, cy = reading.center_px
    tip = 0.01 * frame.shape[0]  # the place is where the drop points, below its middle
    return any(math.hypot(x0 + x - cx, y0 + y + tip - cy) < 0.065 * frame.shape[0]
               for x, y in _minimap_drops(frame, reading))


def destination_on_minimap(frame: np.ndarray, reading: GpsReading) -> bool:
    """Is the destination within the minimap? A place further away has its drop on the minimap's edge."""
    x0, y0, x1, y1 = reading.roi_px
    edge = 0.022 * frame.shape[0]
    return any(edge < x < x1 - x0 - edge and edge < y < y1 - y0 - edge for x, y in _minimap_drops(frame, reading))


def _minimap_drops(frame: np.ndarray, reading: GpsReading) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = reading.roi_px
    chart = frame[y0:y1, x0:x1]
    if chart.size == 0:
        return []
    chart = _restored(chart, _washed_out(cv2.cvtColor(chart, cv2.COLOR_BGR2GRAY)))
    lo, hi = ROUTE_COLORS["teal"]
    mask = cv2.inRange(cv2.cvtColor(chart, cv2.COLOR_BGR2HSV), np.array(lo, np.uint8), np.array(hi, np.uint8))
    return [(x, y) for x, y, *_ in _drops(mask, frame.shape[0])]


class TurnAround:
    """Turns a vehicle whose route starts behind it. The minimap shows next to nothing below the player's arrow,
    so there is no line to follow; the destination's marker tells the side. The vehicle turns to one side until
    the route is back or the marker is ahead, although the marker can jump to the other edge on the way."""

    WAIT = 0.7  # the route line can be misread for a moment
    AHEAD = 0.35  # marker this close to the middle: done (the edge of the picture is about 0.5)
    BEHIND = 0.6
    ON_ROUTE = 0.7  # the line is back, but at the side (1 = 90 degrees) it is soon lost again: turn on
    LIMIT = 25.0
    REST = 20.0  # after giving up
    REVERSES = 4  # against kerbs and fences, without asking the AI

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.side = 0.0  # 0 = not turning
        self.gave_up = False
        self.reverses = 0
        self._no_route: float | None = None
        self._since = 0.0
        self._rest_until = float("-inf")

    @property
    def active(self) -> bool:
        return self.side != 0.0

    def update(self, route: float | None, compass: CompassReading, now: float) -> ReflexOutput | None:
        """What to press while turning; None = nothing to turn for, drive as usual. ``route``: the steering
        error of the route line, None without a line. ``gave_up`` is True once when it took too long."""
        self.gave_up = False
        if route is not None and (not self.active or abs(route) < self.ON_ROUTE):
            self._no_route, self.side, self.reverses = None, 0.0, 0
            return None
        if self._no_route is None:
            self._no_route = now
        if not self.active:
            if (now - self._no_route < self.WAIT or now < self._rest_until or not compass.found
                    or abs(compass.error) < self.BEHIND):
                return None
            self.side, self._since, self.reverses = math.copysign(1.0, compass.error), now, 0
        elif route is None and compass.found and abs(compass.error) < self.AHEAD:
            self.side = 0.0
            return None
        elif now - self._since > self.LIMIT:
            self.side, self.gave_up, self._rest_until = 0.0, True, now + self.REST
            return None
        t = now - self._since
        if t < 0.6:
            return ReflexOutput(self.side, 0.0, 0.35)  # slow down first
        # One firm press starts the engine of a parked car, 0.35 keeps it rolling.
        return ReflexOutput(self.side, 0.7 if t < 1.1 else 0.35, 0.0)


class SteeringController:
    """PD steering with EMA smoothing; throttle backs off in sharp turns. ``dead_zone``: games ignore
    the first part of the stick's travel, so small corrections start just past it. ``smooth``: how much of
    the way the stick goes in 1/24 s, however many pictures come in that time."""

    RATE_S = 0.03  # the rate of change needs two readings at least so far apart

    def __init__(self, kp: float = 1.4, kd: float = 5.0, smooth: float = 0.35,
                 cruise: float = 0.65, min_throttle: float = 0.25, search_throttle: float = 0.2,
                 brake_s: float = 1.2, dead_zone: float = 0.15, turn_from: float = 1.2) -> None:
        self.kp, self.kd, self.smooth = kp, kd, smooth
        self.cruise, self.min_throttle, self.search_throttle = cruise, min_throttle, search_throttle
        self.dead_zone = dead_zone
        self.brake_s = brake_s  # longest braking for one sharp turn
        self.turn_from = turn_from  # ease off the gas when a sharp turn is this close (see GpsReading.turn_at)
        self._turns: deque[tuple[float, float]] = deque()  # (time, distance of the turn), the last second
        self._turn_brake_until = 0.0
        self._seen: deque[tuple[float, float, float, float]] = deque()  # (time, turn_at, turn, error), the last second
        self._start_t = float("-inf")  # last firm press that starts the engine of a parked vehicle
        self._push = 0.0  # a little more gas after it, until the vehicle rolls
        self._brake_since: float | None = None
        self._errs: deque[tuple[float, float]] = deque()  # (time, error) lately; empty: no rate of change yet
        self._prev_t = time.monotonic()
        self._steer = 0.0

    def reset(self) -> None:
        self._errs.clear()
        self._steer = 0.0
        self._brake_since = None
        self._turns.clear()
        self._turn_brake_until = 0.0
        self._seen.clear()
        self._start_t = float("-inf")
        self._push = 0.0
        self._prev_t = time.monotonic()

    def update(self, reading: GpsReading, speed_scale: float = 1.0) -> ReflexOutput:
        now = time.monotonic()
        dt, self._prev_t = now - self._prev_t, now
        rounds = dt * TUNED_AT if 0.0 < dt < 0.25 else 1.0  # longer: it was not steering in between
        if not reading.found:
            # Lost the line: straighten out and coast slowly so the planner can re-assess.
            self._steer *= 0.8 ** rounds
            self._errs.clear()
            self._seen.clear()
            return ReflexOutput(self._stick(), self.search_throttle * speed_scale, 0.0)
        err = reading.error
        # How fast the error changes, over about 1/24 s: between two pictures that follow each other more
        # closely, the jitter of the reading would count for more than the change.
        while len(self._errs) > 1 and now - self._errs[1][0] >= self.RATE_S:
            self._errs.popleft()
        d = (err - self._errs[0][1]) / max(self.RATE_S, now - self._errs[0][0]) if self._errs else 0.0
        self._errs.append((now, err))
        raw = max(-1.0, min(1.0, self.kp * err + self.kd * d * 0.05))
        self._steer += (1.0 - (1.0 - self.smooth) ** rounds) * (raw - self._steer)
        a = abs(err)
        # The floor holds at any speed setting: less gas than this does not move a parked vehicle.
        throttle = max(self.min_throttle, self.cruise * (1.0 - 0.7 * a) * speed_scale) if speed_scale > 0 else 0.0
        # U-turn-ish: scrub speed, but only for a moment. Parked with the route behind (the camera
        # often faces the vehicle after getting in), braking for as long as the error stays would
        # hold the vehicle still forever.
        if a <= 0.85:
            self._brake_since = None
        elif self._brake_since is None:
            self._brake_since = now
        brake = 0.35 if self._brake_since is not None and now - self._brake_since < self.brake_s else 0.0
        slow, turn_brake = self._before_turn(getattr(reading, "turn", 0.0), getattr(reading, "turn_at", math.inf), now)
        if speed_scale > 0:
            throttle = max(self.min_throttle, throttle * slow)
            if not brake and not turn_brake:
                throttle = self._start_engine(reading, throttle, now)
        if turn_brake:
            throttle, brake = 0.0, max(brake, turn_brake)
        return ReflexOutput(self._stick(), min(1.0, throttle), brake)

    def _start_engine(self, reading: GpsReading, throttle: float, now: float) -> float:
        """The gas, with one firm press for a vehicle that stands. The engine of a parked car in GTA VI is off
        and starts only from about 0.6; gentle gas (a turn ahead, a low speed) leaves it standing. After that
        0.3 is enough. A vehicle stands while nothing about the route changes. On a straight road that is also
        true while it drives, so there it gets the press only once."""
        at = min(getattr(reading, "turn_at", math.inf), 9.0)
        self._seen.append((now, at, getattr(reading, "turn", 0.0), reading.error))
        while now - self._seen[0][0] > 1.0:
            self._seen.popleft()
        changes = [max(v) - min(v) for v in list(zip(*self._seen))[1:]]
        if changes[0] > 0.2:
            self._push = 0.0  # it rolls
        still = now - self._seen[0][0] > 0.8 and all(c < most for c, most in zip(changes, (0.05, 0.06, 0.03)))
        first = self._start_t == float("-inf")
        if still and throttle < 0.6 and (first or at <= self.turn_from and now - self._start_t > 4.0):
            self._start_t, self._push = now, 0.06
        if now - self._start_t < 0.5:
            return max(throttle, 0.7)
        return throttle + self._push if at <= self.turn_from else throttle

    def _before_turn(self, turn: float, at: float, now: float) -> tuple[float, float]:
        """(factor for the gas, brake) for a sharp turn ``at`` ahead. The gas never goes below the least
        that moves a parked vehicle, and the brake needs a turn that comes closer quickly: a vehicle that
        stands or crawls in front of a turn is not held there."""
        if at > self.turn_from:
            self._turns.clear()
            return 1.0, 0.0
        if self._turns and abs(at - self._turns[-1][1]) > 0.5:
            self._turns.clear()  # another turn, or a misread line
        self._turns.append((now, at))
        while now - self._turns[0][0] > 1.0:
            self._turns.popleft()
        was = self._turns[0][1]
        if was - at >= 0.29 and at > 0.3 and now > self._turn_brake_until + 1.5:
            self._turn_brake_until = now + 0.5
        sharp = min(1.0, abs(turn) / (math.pi / 2))
        return 1.0 - 0.6 * sharp, 0.3 * sharp if now < self._turn_brake_until else 0.0

    def _stick(self) -> float:
        a = abs(self._steer)
        # Rises quickly over the first few percent instead of jumping, so noise around zero stays small.
        push = self.dead_zone * min(1.0, a / 0.05) + (1.0 - self.dead_zone) * a
        return math.copysign(push, self._steer)


def _map_motion(old: np.ndarray, new: np.ndarray, arrow: tuple[float, float]):
    """How the map turned and moved between two gray minimaps (2x3 matrix); None if that cannot be told."""
    mask = np.zeros(old.shape, np.uint8)
    mask[4:-8, 4:-4] = 255  # not the panel's edge ...
    cv2.circle(mask, (round(arrow[0]), round(arrow[1])), 9, 0, -1)  # ... nor the arrow: they never move
    points = cv2.goodFeaturesToTrack(old, 60, 0.01, 6, mask=mask)
    if points is None or len(points) < 8:
        return None
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, winSize=(21, 21), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 8:
        return None
    fit, inliers = cv2.estimateAffinePartial2D(points[ok], moved[ok], method=cv2.RANSAC,
                                               ransacReprojThreshold=2.0, maxIters=300)
    if fit is None or inliers.sum() < 8 or inliers.mean() < 0.35:
        return None
    return fit


class RouteAhead:
    """The route as it will look when the stick moves the car (``GpsReading.after``). The difference is smoothed
    over ``SMOOTH_S``: straight from the picture it makes the stick restless."""

    SMOOTH_S = 0.1

    def __init__(self) -> None:
        self._shift, self._t = 0.0, float("-inf")

    def see(self, reading: GpsReading, lead: float, now: float) -> GpsReading:
        """``lead``: how far the vehicle gets during the delay, in half-sizes of the minimap."""
        if not reading.found or lead <= 0.0:
            self._shift, self._t = 0.0, now
            return reading
        later = reading.after(lead)
        if now - self._t > 0.5:  # a new route
            self._shift = 0.0
        self._shift += (1 - math.exp(-max(0.0, min(0.5, now - self._t)) / self.SMOOTH_S)) * (
            math.remainder(later.angle - reading.angle, math.tau) - self._shift)
        self._t = now
        # The whole angle, also beyond 90 degrees: ``for_vehicle`` subtracts the vehicle's heading from it.
        angle = math.remainder(reading.angle + self._shift, math.tau)
        return replace(later, error=max(-1.0, min(1.0, angle / (math.pi / 2))), angle=angle)


class MapSpeed:
    """The vehicle's own speed, read from how the minimap slides under the player arrow: below 1 when it
    stands, 5 to 50 on the road (recorded in GTA VI). ``None`` = not known (no minimap, a sharp turn)."""

    SIZE, LAG_S = (224, 124), 0.3

    def __init__(self) -> None:
        self._maps: deque[tuple[float, np.ndarray]] = deque()

    def reset(self) -> None:
        self._maps.clear()

    def update(self, now: float, frame: np.ndarray, roi: tuple[int, int, int, int],
               arrow: tuple[int, int]) -> float | None:
        x0, y0, x1, y1 = roi
        w, h = self.SIZE
        gray = cv2.resize(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), self.SIZE,
                          interpolation=cv2.INTER_AREA)
        self._maps.append((now, gray))
        while len(self._maps) > 1 and now - self._maps[1][0] >= self.LAG_S:
            self._maps.popleft()
        then, old = self._maps[0]
        if now - then < self.LAG_S:
            return None
        at = ((arrow[0] - x0) * w / (x1 - x0), (arrow[1] - y0) * h / (y1 - y0))
        fit = _map_motion(old, gray, at)
        return None if fit is None else float(np.hypot(*(fit @ np.array([*at, 1.0]) - at))) / (now - then)


class StuckDetector:
    """Flags 'stuck' when nothing moves for ``window_s`` while we push throttle.

    Pictures are compared over ``lag_s``, not with the one just before: at 24 fps, slow driving on a dark
    road changes less between two frames than noise does. A minimap that stands still is enough on its own,
    because the scene sways while the wheels spin against a wall.

    A motorbike that pushes against a fence rocks, and its minimap turns with it, by as much as slow driving
    changes it. So the turning is taken out: ``_stood_still`` looks at how far the vehicle itself got."""

    # Recorded in GTA VI: against a fence or garage door the shift stays below 1 px in a second, and the old
    # minimap, turned the same way, matches the new one (2 grey levels; 4 and more while driving, where a
    # straight road offers little to track). Most readings of the last HOLD_S must say so. A vehicle that has
    # not moved since the gas came on gets START_S: a parked one has to start its engine first.
    STILL_PX, STILL_MATCH, HOLD_S, START_S = 1.0, 3.5, 1.0, 2.5
    _CHART = (224, 124)  # size the minimap is tracked at

    def __init__(self, threshold: float = 2.2, window_s: float = 2.5, lag_s: float = 1.0,
                 map_threshold: float = 1.0) -> None:
        self.threshold, self.map_threshold = threshold, map_threshold
        self.window_s, self.lag_s = window_s, lag_s
        self._past: deque[tuple[float, np.ndarray, np.ndarray | None]] = deque()  # small pictures, last lag_s
        self._hist: deque[tuple[float, float]] = deque()  # (time, change / threshold); below 1 = still
        self.last_diff = 0.0  # scene change over lag_s
        self._charts: deque[tuple[float, np.ndarray]] = deque()  # minimaps while pushing, ~10 per second
        self._still: deque[tuple[float, bool]] = deque()  # (time, got nowhere in the last lag_s)
        self._moved = False  # since the gas came on

    @property
    def moving(self) -> bool:
        """The gas is on and the vehicle gets somewhere, read from the minimap over the last second."""
        lately = [still for t, still in self._still if self._still[-1][0] - t <= self.HOLD_S]
        return len(lately) >= 5 and sum(lately) < 0.2 * len(lately)

    def _forget_charts(self) -> None:
        self._charts.clear()
        self._still.clear()
        self._moved = False

    def reset(self) -> None:
        self._forget_charts()
        self._past.clear()
        self._hist.clear()

    @staticmethod
    def _small(picture: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)

    @classmethod
    def _stood_still(cls, old: np.ndarray, new: np.ndarray, arrow: tuple[float, float]) -> bool:
        """Did the map only turn around the player arrow, without moving under it?"""
        fit = _map_motion(old, new, arrow)
        if fit is None:
            return False
        if np.hypot(*(fit @ np.array([*arrow, 1.0]) - arrow)) >= cls.STILL_PX:
            return False
        turned = cv2.warpAffine(old, fit, old.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        a, b = (cv2.GaussianBlur(p, (5, 5), 0)[8:-10, 8:-8].astype(np.float32) for p in (turned, new))
        return float(np.mean(np.abs((a - a.mean()) - (b - b.mean())))) < cls.STILL_MATCH

    def _going_nowhere(self, now: float, frame: np.ndarray, pushing: bool,
                       minimap: tuple[int, int, int, int] | None, arrow: tuple[int, int] | None) -> bool:
        """The gas is on, but the vehicle does not get anywhere."""
        if not pushing or minimap is None or arrow is None:
            self._forget_charts()
            return False
        if not self._charts or now - self._charts[-1][0] >= 0.09:
            x0, y0, x1, y1 = minimap
            w, h = self._CHART
            chart = cv2.resize(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (w, h),
                               interpolation=cv2.INTER_AREA)
            self._charts.append((now, chart))
            while len(self._charts) > 1 and now - self._charts[1][0] >= self.lag_s:
                self._charts.popleft()
            then, old = self._charts[0]
            if now - then >= self.lag_s:
                at = ((arrow[0] - x0) * w / (x1 - x0), (arrow[1] - y0) * h / (y1 - y0))
                self._still.append((now, self._stood_still(old, chart, at)))
                while now - self._still[0][0] > max(self.HOLD_S, self.START_S) + 0.1:
                    self._still.popleft()
        if not self._still:
            return False
        lately = [still for t, still in self._still if now - t <= self.HOLD_S]
        if now - self._still[0][0] >= self.HOLD_S and sum(lately) < 0.2 * len(lately):
            self._moved = True
        hold = self.HOLD_S if self._moved else self.START_S
        window = [still for t, still in self._still if now - t <= hold]
        return now - self._still[0][0] >= hold and sum(window) >= 0.8 * len(window) > 0

    def update(self, frame: np.ndarray, pushing: bool, minimap: tuple[int, int, int, int] | None = None,
               arrow: tuple[int, int] | None = None) -> bool:
        """``minimap``: its box in pixels while it is visible; ``arrow``: the player's place in the frame."""
        fh, fw = frame.shape[:2]
        # Centre band only: ignores HUD animation and the sky.
        scene = self._small(frame[int(fh * 0.2): int(fh * 0.75), int(fw * 0.2): int(fw * 0.8)], (64, 36))
        chart = None
        if minimap is not None:
            x0, y0, x1, y1 = minimap
            chart = self._small(frame[y0:y1, x0:x1], (54, 30))
        now = time.monotonic()
        nowhere = self._going_nowhere(now, frame, pushing, minimap, arrow)
        self._past.append((now, scene, chart))
        while len(self._past) > 1 and now - self._past[1][0] >= self.lag_s:
            self._past.popleft()
        then, old_scene, old_chart = self._past[0]
        if now - then < self.lag_s:
            return nowhere
        self.last_diff = float(np.mean(np.abs(scene - old_scene)))
        change = self.last_diff / self.threshold
        if chart is not None and old_chart is not None:
            change = min(change, float(np.mean(np.abs(chart - old_chart))) / self.map_threshold)
        self._hist.append((now, change if pushing else 1e9))
        while self._hist and now - self._hist[0][0] > self.window_s:
            self._hist.popleft()
        if not self._hist or now - self._hist[0][0] < self.window_s * 0.8:
            return nowhere
        return nowhere or max(d for _, d in self._hist) < 1.0


def draw_overlay(frame: np.ndarray, reading: GpsReading, compass: CompassReading | None = None) -> np.ndarray:
    """Minimal annotated copy for the GUI video view: minimap box, detected route, steering
    vector, compass marker. Text and controller state are drawn by the Qt widgets."""
    out = frame.copy()
    if compass is not None:
        half =int(abs(compass.center_x_px - compass.roi_px[0]))
        col = (191, 212, 45) if compass.found else (110, 110, 110)
        cv2.line(out, (compass.center_x_px - half, compass.roi_px[3]), (compass.center_x_px + half,
                 compass.roi_px[3]), col, 1, cv2.LINE_AA)
        cv2.line(out, (compass.center_x_px, compass.roi_px[3] - 6), (compass.center_x_px, compass.roi_px[3] + 6),
                 (255, 255, 255), 2, cv2.LINE_AA)
        if compass.found and compass.marker_px:
            mx, my = compass.marker_px
            cv2.circle(out, (mx, my), 11, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(out, (mx, my), 11, (100, 230, 255), 2, cv2.LINE_AA)
            cv2.arrowedLine(out, (compass.center_x_px, compass.roi_px[3]), (mx, compass.roi_px[3]),
                            (100, 230, 255), 2, cv2.LINE_AA, tipLength=0.3)
    x0, y0, x1, y1 = reading.roi_px
    accent = (191, 212, 45) if reading.found else (68, 68, 239)  # BGR teal / red
    if reading.mask is not None and reading.mask.shape[:2] == (y1 - y0, x1 - x0):
        roi = out[y0:y1, x0:x1]
        tint = roi.copy()
        tint[reading.mask > 0] = (246, 92, 255)
        cv2.addWeighted(tint, 0.55, roi, 0.45, 0, dst=roi)
    # Corner brackets instead of a full box.
    L = max(8, (x1 - x0) // 8)
    for (cx_, cy_, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(out, (cx_, cy_), (cx_ + dx * L, cy_), accent, 2, cv2.LINE_AA)
        cv2.line(out, (cx_, cy_), (cx_, cy_ + dy * L), accent, 2, cv2.LINE_AA)
    cx, cy = reading.center_px
    if reading.found:
        length = 0.42 * (y1 - y0) * 1.6
        ex = int(cx + length * math.sin(reading.angle))
        ey = int(cy - length * math.cos(reading.angle))
        cv2.arrowedLine(out, (cx, cy), (ex, ey), (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(out, (cx, cy), (ex, ey), (100, 230, 255), 2, cv2.LINE_AA, tipLength=0.25)
    cv2.circle(out, (cx, cy), 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return out
