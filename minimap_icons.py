"""Two icons on GTA VI's minimap that say where to go on foot: the ring round a destination that has an icon of its own
(a marker in the open is a drop, see vision_gps.py), and the waiting cab.

Both were measured in pictures of the game and are drawn here. They are about 16 pixels wide at 1080p, so they are looked
for in the corner that capture.py keeps sharp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from capture import CORNER, sharp_corner, width_16_9

HIGH = 1080  # the corner is looked at as if the whole picture were this high
TEAL = (68, 40, 95), (97, 255, 255)  # paler than the drop
RINGS = (0.0113, 0.0150, 0.0176, 0.0196)  # radius as a part of the picture's height; the small one is far away
RING = 0.45  # how complete it is; real ones have 0.63 to 0.85, the rest of those pictures nothing
CAB, CAB_STEP = 0.62, 40  # likeness (real ones 0.66 to 0.85) and how much brighter its body is than its outline
WHITE, PALE = 195, 40  # least value and most saturation of its body: the player's own cars are grey or teal
FLAT = 0.65  # the minimap is seen from behind, so what is ahead looks nearer than it is


@dataclass(frozen=True)
class Spot:
    """Where an icon is, seen from the player's arrow, in pixels at 1080p."""
    dx: float
    dy: float  # down
    inside: bool  # on the minimap and not on its edge, where everything waits that is further away

    @property
    def far(self) -> float:
        return math.hypot(self.dx, self.dy / FLAT)

    @property
    def side(self) -> float:
        """The angle from straight ahead, + = right."""
        return math.atan2(self.dx, -self.dy / FLAT)


def _corner(frame: np.ndarray, reading) -> tuple[np.ndarray, tuple[float, float], tuple[float, float, float, float]]:
    """The corner at 1080p; in it the player's arrow and the minimap's box."""
    h, w = frame.shape[:2]
    pic = sharp_corner(frame)
    size = round((CORNER[2] - CORNER[0]) * HIGH * 16 / 9), round((CORNER[3] - CORNER[1]) * HIGH)
    if (pic.shape[1], pic.shape[0]) != size:
        pic = cv2.resize(pic, size, interpolation=cv2.INTER_AREA if pic.shape[0] > size[1] else cv2.INTER_CUBIC)

    def at(x: float, y: float) -> tuple[float, float]:
        return (x / w - CORNER[0]) * size[0] / (CORNER[2] - CORNER[0]), (y / h - CORNER[1]) * size[1] / (CORNER[3] - CORNER[1])
    return pic, at(*reading.center_px), (*at(*reading.roi_px[:2]), *at(*reading.roi_px[2:]))


def _spot(x: float, y: float, arrow, box) -> Spot | None:
    """None: it is not on this minimap."""
    x0, y0, x1, y1 = box
    if not (x0 - 14 < x < x1 + 14 and y0 - 14 < y < y1 + 14):
        return None
    edge = 14
    return Spot(x - arrow[0], y - arrow[1], x0 + edge < x < x1 - edge and y0 + edge < y < y1 - edge)


@lru_cache(maxsize=None)
def _arcs(radius: float) -> tuple[np.ndarray, ...]:
    """The four arcs, the gaps inside and outside of them, and those from one arc to the next."""
    n = int(radius * 1.5) + 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    d, angle = np.hypot(xx, yy), np.degrees(np.arctan2(yy, xx))
    ring = np.abs(d - radius) <= max(0.8, 0.0022 * HIGH)
    parts = [ring & (np.abs((angle - mid + 180) % 360 - 180) < 26) for mid in (0, 90, 180, -90)]
    parts += [(d > a * radius) & (d < b * radius) for a, b in ((0.60, 0.80), (1.25, 1.45))]
    parts.append(ring & (np.abs(angle % 90 - 45) < 9))
    return tuple((p / p.sum()).astype(np.float32) for p in parts)


def destination_ring(frame: np.ndarray, reading) -> Spot | None:
    """The destination when the map has an icon for it."""
    if width_16_9(frame) != frame.shape[1]:  # nobody has seen the minimap of an ultrawide picture yet
        return None
    pic, arrow, box = _corner(frame, reading)
    mask = (cv2.inRange(cv2.cvtColor(pic, cv2.COLOR_BGR2HSV), *TEAL) > 0).astype(np.float32)
    x0, y0, x1, y1 = (max(0, round(v) + d) for v, d in zip(box, (-40, -40, 40, 40)))
    mask, arrow = mask[y0:y1, x0:x1], (arrow[0] - x0, arrow[1] - y0)
    box = box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0
    if mask.sum() < 20:
        return None
    best, spot = RING, None
    for r in RINGS:
        f = [cv2.filter2D(mask, -1, k, borderType=cv2.BORDER_CONSTANT) for k in _arcs(r * HIGH)]
        score = np.minimum.reduce(f[:4]) - 0.7 * np.maximum.reduce(f[4:])
        y, x = np.unravel_index(score.argmax(), score.shape)
        if score[y, x] > best and (s := _spot(float(x), float(y), arrow, box)) is not None:
            best, spot = float(score[y, x]), s
    return spot


@lru_cache(maxsize=None)
def _cab(size: float) -> tuple[np.ndarray, np.ndarray]:
    """The icon, 0..1, and which of its pixels count."""
    k = 16
    pic, mask = np.full((19 * k, 20 * k), 0.45, np.float32), np.zeros((19 * k, 20 * k), np.float32)

    def shape(points, value: float, line: int = 0) -> None:
        pts = [np.int32([(round(x * k), round(y * k)) for x, y in points])]
        for a, v in ((pic, value), (mask, 1.0)):
            if line:
                cv2.polylines(a, pts, True, v, line * k)
            cv2.fillPoly(a, pts, v)
    body = [(4.8, 5.5), (15.2, 5.5), (16.6, 9.1), (18, 11.5), (18, 17.9), (15, 17.9), (14.2, 16.7), (5.8, 16.7), (5, 17.9),
            (2, 17.9), (2, 11.5), (3.4, 9.1)]
    sign = [(6.6, 5.5), (6.8, 2.7), (8.2, 1.3), (11.8, 1.3), (13.2, 2.7), (13.4, 5.5)]
    shape(sign, 0.15, 3)
    shape(sign, 0.5)
    shape(body, 0.15, 3)
    shape(body, 1.0)
    shape([(4.6, 8.9), (5.6, 6.1), (14.4, 6.1), (15.4, 8.9)], 0.1)  # the windscreen
    for a, b in ((2.8, 5), (8, 12), (15, 17.2)):  # the lights and the grille
        shape([(a, 12.1), (b, 12.1), (b, 13.5), (a, 13.5)], 0.25)
    mask[:5 * k, k:19 * k] = 1  # beside the sign there is nothing: that tells it from another car
    small = round(20 * size), round(19 * size)
    return (cv2.resize(pic, small, interpolation=cv2.INTER_AREA),
            (cv2.resize(mask, small, interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32))


def cab(frame: np.ndarray, reading) -> Spot | None:
    """The cab that was booked: a white car with a sign on its roof."""
    if width_16_9(frame) != frame.shape[1]:
        return None
    pic, arrow, box = _corner(frame, reading)
    room = 10  # it may stick out of the picture's edge
    pic = cv2.copyMakeBorder(pic, room, room, room, room, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best, spot = CAB, None
    for size in (0.95, 1.0, 1.06):
        t, m = _cab(size)
        h, w = t.shape
        like = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED, mask=m)
        like[~np.isfinite(like)] = 0.0
        for _ in range(4):
            y, x = np.unravel_index(like.argmax(), like.shape)
            if like[y, x] <= best:
                break
            part, body, line = pic[y:y + h, x:x + w], (t > 0.85) & (m > 0), (t < 0.25) & (m > 0)
            hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
            s = _spot(x + w / 2 - room, y + h / 2 - room, arrow, box)
            if (s is not None and np.percentile(hsv[..., 2][body], 70) >= WHITE and np.median(hsv[..., 1][body]) <= PALE
                    and hsv[..., 2][body].mean() - hsv[..., 2][line].mean() >= CAB_STEP):
                best, spot = float(like[y, x]), s
                break
            like[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = 0.0
    return spot
