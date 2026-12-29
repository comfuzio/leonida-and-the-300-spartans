"""The cheaper ways to do the same work give the same answers, and work nobody needs is left out."""

from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import vision_gps as v
from test_traffic import make


def slow_walk(mask, cx, cy, reaches):
    """The walk along the route as simply as possible: on the whole minimap, one step after the other."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    road = cv2.dilate(mask, kernel)
    ys, xs = np.nonzero(road)
    if not xs.size:
        return []
    d = np.hypot(xs - cx, ys - cy)
    i = int(np.argmin(d))
    seen = np.zeros_like(road)
    seen[ys[i], xs[i]] = 255
    edge, steps, out = seen, 0, []
    for reach in reaches:
        while steps < reach - d[i]:
            grown = cv2.bitwise_and(cv2.dilate(seen, kernel), road)
            new = cv2.subtract(grown, seen)
            if not new.any():
                return [*out, v.GpsTracker._middle(edge)]
            seen, edge, steps = grown, new, steps + 1
        out.append(v.GpsTracker._middle(edge))
    return out


def test_the_quick_walk_finds_the_same_points():
    rng, gps = np.random.default_rng(5), v.GpsTracker()
    for _ in range(300):
        h, w = int(rng.integers(40, 200)), int(rng.integers(40, 260))
        mask = np.zeros((h, w), np.uint8)
        points = np.stack([rng.integers(-10, w + 10, 5), rng.integers(-10, h + 10, 5)], 1).astype(np.int32)
        cv2.polylines(mask, [points], False, 255, int(rng.integers(1, 7)))
        mask[rng.random((h, w)) < rng.choice([0, 0.02, 0.2])] = 0
        reaches, before = np.linspace(0.2, 1.0, 12) * h, mask.copy()
        a, b = gps._points_ahead(mask, w // 2, int(h * 0.76), reaches), slow_walk(mask, w // 2, int(h * 0.76), reaches)
        assert (mask == before).all() and len(a) == len(b)
        # x can differ when two ends of the line are equally high: either is as good
        assert [y for _, y in a] == pytest.approx([y for _, y in b])
        assert sum(abs(p[0] - q[0]) > 1e-6 for p, q in zip(a, b)) <= 1


@pytest.mark.parametrize("roi", ((0.0, 0.7, 0.2, 1.0), (0.8, 0.0, 1.0, 0.25), (0.017, 0.758, 0.234, 0.97)))
def test_only_the_minimap_is_turned_grey(roi):
    frame = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8)
    lay = v.MinimapLayout(roi, (0.5, 0.7))
    whole, part = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), v._gray_around(frame, (lay,))
    assert part.shape == whole.shape and v._arrow_score(part, lay) == v._arrow_score(whole, lay)
    x0, y0, x1, y1 = (int(a * b) for a, b in zip(roi, (640, 360, 640, 360)))
    assert (part[y0:y1, x0:x1] == whole[y0:y1, x0:x1]).all()


@pytest.mark.parametrize("action, found, share", (("follow_gps", True, 0.5), ("follow_gps", False, 1), ("sprint", True, 1)))
def test_the_compass_is_read_when_it_is_needed(monkeypatch, action, found, share):
    a, *_ = make(monkeypatch, [])
    a.action = action
    assert np.mean([a._needs_compass(NS(found=found)) for _ in range(20)]) == share


def test_nothing_is_drawn_for_a_window_nobody_sees(monkeypatch):
    a, *_ = make(monkeypatch, [])
    a.brain.usage = NS(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    pictures, numbers, seen = [], [], [True]
    a.cb.frame, a.cb.stats, a.cb.watched = pictures.append, numbers.append, lambda: seen[0]
    frame = np.zeros((90, 160, 3), np.uint8)
    args = (frame, v.GpsReading(False, 0.0, 0.0, 0, (0, 60, 40, 90), (20, 80)),
            v.CompassReading(False, 0.0, None, (50, 0, 110, 10), 80), 24.0, "wait")
    a._show(*args)
    seen[0] = False
    a._show(*args)
    assert len(pictures) == 1 and len(numbers) == 2  # the numbers go on
