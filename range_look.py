"""Shooting range, sixth part: from a picture to what the aiming loop has to know. Groundwork: the app does not use it yet.

``Look`` joins the readers: the figures (range_figures.Follower), how far the view turned (range_place.moved) and the display
(range_hud). range_aim.Sharpshooter gets degrees from the crosshair, and never sees a picture. This knows no controller.

A reader finds heads. Where the body is follows from ``BODY``, measured by eye on real pictures of each range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import range_hud
from range_figures import CHEST, Follower
from range_place import moved as turned_between
from range_targets import H, W
from shooting_range import Seen

AIM_FOCAL = 1.243  # of the camera while aiming, in picture widths: 0.045 degrees for a point in the middle of 1024
# So far below the head is the middle of the chest, and half as wide is what is certainly body: in halves of a head's width.
BODY = {"aliens": (1.7, 0.9), "zombies": (2.2, 1.3), "robbers": (CHEST, 1.5), "robots": (3.5, 1.7)}
HEAD = 0.75  # the part of the head that is certainly head


@dataclass(frozen=True)
class Glance:
    """One picture."""

    seen: list[Seen]
    moved: tuple[float, float] | None = None  # degrees since the last picture; None: cannot tell
    points: int | None = None  # None: not read
    on_range: bool = True
    bullets: int | None = None  # left in the magazine; None: not read


class Look:
    GONE_S = 5.0  # so long without the display of a range: it is over
    STUBBORN = 4  # so often in a row something else is read: then it is true

    def __init__(self, kind: str, focal: float = AIM_FOCAL) -> None:
        self.follower, self.kind, self.focal = Follower(kind), kind, focal
        self._last: np.ndarray | None = None
        self._hud: range_hud.Hud | None = None
        self._other: list[range_hud.Hud] = []
        self._hud_at: float | None = None

    def look(self, frame: np.ndarray, now: float) -> Glance:
        """``now``: when the picture was there. Every new picture once, in their order."""
        way = turned_between(self._last, frame, self.focal) if self._last is not None else None
        self._last = frame
        k = self.focal * W
        shift = (-k * math.tan(math.radians(way[0])), k * math.tan(math.radians(way[1]))) if way else (0.0, 0.0)
        found = self.follower.look(frame, now, shift)
        hud = self._believed(range_hud.read(frame), now)
        return Glance([self._seen(o) for o in found], way, hud and hud.points, now - self._hud_at < self.GONE_S, hud and hud.bullets)

    def _seen(self, o) -> Seen:
        down, wide = BODY[self.kind]
        foe = getattr(o, "foe", True)

        def degrees(x: float, y: float) -> tuple[float, float]:
            k = self.focal * W
            return math.degrees(math.atan((x - W / 2) / k)), math.degrees(math.atan((H / 2 - y) / k))
        (x, y), (_, head) = degrees(o.x, o.y + down * o.size), degrees(o.x, o.y)
        point = math.degrees(1 / (self.focal * W))
        # A friend is a friend even when the reader is not sure; a target has to be sure.
        return Seen(x, y, wide * o.size * point, False if not foe else True if o.sure else None, head - y, HEAD * o.size * point)

    def _believed(self, hud: range_hud.Hud | None, now: float) -> range_hud.Hud | None:
        if self._hud_at is None:
            self._hud_at = now
        if hud is None:
            return None
        self._hud_at = now
        if not range_hud.plausible(self._hud, hud):
            self._other = [h for h in self._other if range_hud.plausible(h, hud)] + [hud]
            if len(self._other) < self.STUBBORN:
                return None
        self._hud, self._other = hud, []
        return hud
