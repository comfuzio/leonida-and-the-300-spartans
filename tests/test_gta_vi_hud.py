"""GTA VI's HUD as measured on real PS5 footage: two minimap sizes, a minimap that hides, map icons that
are not a route, and the ringed compass pin. Frames are drawn here; the sizes and colours are real."""

import cv2
import numpy as np
import pytest

from profiles import GAME_PROFILES
from vision_gps import CompassTracker, GpsTracker

W, H = 1024, 576
TEAL = (215, 190, 10)  # BGR
GAME = GAME_PROFILES["gta_vi"]
BIG, SMALL = (GAME.minimap_roi, GAME.minimap_center), GAME.minimap_alternatives[0]


def _scene(seed=1):
    """Sunlit dry grass: noisy, with plenty of route-like yellow specks."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (30, 60, 70), np.uint8)
    for x, y in zip(rng.integers(0, W, 900), rng.integers(0, H, 900)):
        cv2.circle(img, (int(x), int(y)), 3, (30, 190, 220), -1)
    return img


def _disc(img, x, y, r, inverted=False):
    fg, bg = ((0, 0, 0), (255, 255, 255)) if inverted else ((255, 255, 255), (15, 15, 15))
    cv2.circle(img, (x, y), r, bg, -1)
    cv2.circle(img, (x, y), max(1, r // 3), fg, -1)


def _minimap(img, layout, route=(), inverted=False):
    """Draw the panel, then ``route`` (points relative to the player), then the arrow."""
    (x0, y0, x1, y1), (ax, ay) = layout
    p0, p1 = (round(x0 * W), round(y0 * H)), (round(x1 * W), round(y1 * H))
    cv2.rectangle(img, p0, p1, (110, 125, 115), -1)
    cx, cy = round(p0[0] + ax * (p1[0] - p0[0])), round(p0[1] + ay * (p1[1] - p0[1]))
    if len(route):
        cv2.polylines(img, [np.array([(cx + x, cy + y) for x, y in route], np.int32)], False, TEAL, 5)
    _disc(img, cx, cy, 6 if layout is BIG else 5, inverted)
    return cx, cy


def _compass(img, pin_x=None):
    _disc(img, W // 2, 20, 6)
    if pin_x is not None:
        for start in (-25, 65, 155, 245):  # four arcs around the icon
            cv2.ellipse(img, (pin_x, 33), (12, 12), 0, start, start + 50, TEAL, 2)
        cv2.circle(img, (pin_x, 33), 7, (120, 110, 235), -1)


def _tracker():
    return GpsTracker(GAME.vision()[0])


@pytest.mark.parametrize("layout", [BIG, SMALL], ids=["always visible", "dynamic"])
@pytest.mark.parametrize("inverted", [False, True])
def test_route_is_read_in_both_minimap_sizes(layout, inverted):
    for side in (-1, 1):
        img = _scene()
        cx, cy = _minimap(img, layout, [(0, -12), (side * 5, -25), (side * 35, -35)], inverted)
        r = _tracker().analyze(img)
        assert r.found and r.color == "teal" and r.error * side > 0.1
        assert abs(r.center_px[0] - cx) <= 1 and abs(r.center_px[1] - cy) <= 1


def test_map_icons_and_scenery_are_not_a_route():
    img = _scene()
    cx, cy = _minimap(img, SMALL)
    cv2.rectangle(img, (cx + 60, cy - 8), (cx + 72, cy + 4), TEAL, -1)  # safehouse icon
    cv2.ellipse(img, (cx, cy - 60), (12, 12), 0, 65, 115, TEAL, 3)  # arc of the destination's ring
    assert not _tracker().analyze(img).found


def test_hidden_minimap_gives_no_route_until_it_returns():
    gps = _tracker()
    shown = _scene()
    _minimap(shown, SMALL, [(0, -12), (0, -50)])
    assert gps.analyze(shown).found
    fence = _scene()
    cv2.line(fence, (40, 450), (170, 550), (40, 220, 240), 6)  # a long yellow line where the map was
    found = [gps.analyze(fence).found for _ in range(gps.cfg.hide_after + 5)]
    assert gps.hidden and not any(found[gps.cfg.hide_after - 1:])
    assert gps.analyze(shown).found and not gps.hidden


def test_an_icon_over_the_arrow_for_a_moment_changes_nothing():
    gps = _tracker()
    img = _scene()
    cx, cy = _minimap(img, SMALL, [(0, -12), (0, -50)])
    gps.analyze(img)
    cv2.circle(img, (cx, cy), 8, (120, 110, 235), -1)
    for _ in range(gps.cfg.hide_after - 1):
        assert gps.analyze(img).found
    assert gps.layout == 1


def test_steering_follows_the_line_not_the_average_of_the_whole_route():
    # The road leaves to the right, then loops back over the top far to the left.
    img = _scene()
    _minimap(img, BIG, [(12, 0), (70, 5), (70, -60), (-100, -60)])
    assert _tracker().analyze(img).error > 0.5


def test_compass_aims_at_the_middle_of_the_ring():
    for x in (400, 512, 630):
        img = np.full((H, W, 3), 60, np.uint8)
        _compass(img, x)
        r = CompassTracker(GAME.vision()[1]).analyze(img)
        assert r.found and abs(r.marker_px[0] - x) <= 2


def test_compass_ignores_scenery_while_the_hud_is_hidden():
    compass = CompassTracker(GAME.vision()[1])
    img = np.full((H, W, 3), 60, np.uint8)
    _compass(img, 600)
    assert compass.analyze(img).found
    leaf = np.full((H, W, 3), 60, np.uint8)
    cv2.circle(leaf, (450, 33), 6, (40, 220, 240), -1)
    found = [compass.analyze(leaf).found for _ in range(compass.cfg.hide_after + 3)]
    assert not any(found[compass.cfg.hide_after - 1:])


def test_boxes_saved_by_older_versions_still_get_both_sizes_but_custom_ones_do_not():
    old_default = (0.017, 0.758, 0.234, 0.970)
    assert GAME.vision(old_default)[0].alternatives and GAME.vision(old_default)[0].roi == GAME.minimap_roi
    assert not GAME.vision((0.05, 0.70, 0.30, 0.95))[0].alternatives
