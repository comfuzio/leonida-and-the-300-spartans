"""GTA VI's HUD as measured on real PS5 footage: two minimap sizes, a minimap that hides, map icons that
are not a route, and the ringed compass pin. Frames are drawn here; the sizes and colours are real."""

import math
import time

import cv2
import numpy as np
import pytest

from capture import detect_video_rect
from profiles import GAME_PROFILES
from vision_gps import CompassTracker, GpsReading, GpsTracker, SteeringController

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


def _arrow(img, cx, cy, deg, inverted=False):
    """The real marker: a ~6 px notched triangle on a disc, drawn large and shrunk like the game does."""
    k, n = 16, 17
    fg, bg = ((0,) * 3, (255,) * 3) if inverted else ((255,) * 3, (40,) * 3)
    big = np.full((n * k, n * k, 3), 110, np.uint8)
    mid = n * k // 2
    cv2.circle(big, (mid, mid), int(5.5 * k), bg, -1)
    a = math.radians(deg)
    pts = [(0, -3.4), (2.9, 3.1), (0, 1.6), (-2.9, 3.1)]
    turned = [(mid + k * (x * math.cos(a) - y * math.sin(a)), mid + k * (x * math.sin(a) + y * math.cos(a)))
              for x, y in pts]
    cv2.fillPoly(big, [np.int32(turned)], fg)
    h = n // 2
    img[cy - h:cy + h + 1, cx - h:cx + h + 1] = cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("layout", [BIG, SMALL], ids=["always visible", "dynamic"])
@pytest.mark.parametrize("inverted", [False, True])
def test_vehicle_direction_is_read_from_the_arrow(layout, inverted):
    for deg in range(-170, 181, 35):
        img = _scene()
        cx, cy = _minimap(img, layout, [(0, -12), (0, -50)])
        _arrow(img, cx, cy, deg, inverted)
        r = _tracker().analyze(img)
        assert r.found and r.heading is not None
        assert abs(math.remainder(r.heading - math.radians(deg), math.tau)) < math.radians(12), deg


def test_driving_error_counts_from_the_vehicle_not_the_camera():
    # The route goes right on the map, and the vehicle already points that way: nothing to correct.
    r = GpsReading(True, math.radians(50), 0.55, 99, (0, 0, 1, 1), (0, 0), heading=math.radians(50))
    assert abs(r.for_vehicle().error) < 0.01 and r.error == 0.55
    across = GpsReading(True, math.radians(170), 1.0, 99, (0, 0, 1, 1), (0, 0), heading=math.radians(-170))
    assert across.for_vehicle().error == pytest.approx(-20 / 90)  # the short way round
    unread = GpsReading(True, 0.5, 0.3, 99, (0, 0, 1, 1), (0, 0))
    assert unread.for_vehicle() is unread


def test_parked_with_the_route_behind_it_still_sets_off(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    steer = SteeringController()
    behind = GpsReading(True, math.pi, 1.0, 99, (0, 0, 1, 1), (0, 0))
    first = steer.update(behind, 0.5)
    assert first.brake > 0  # a moving vehicle still slows down for the turn
    for _ in range(60):
        now[0] += 0.05
        out = steer.update(behind, 0.5)
    assert out.brake == 0 and out.throttle > 0.2  # above 0.2 the stuck detector watches too
    steer.update(GpsReading(True, 0.0, 0.0, 99, (0, 0, 1, 1), (0, 0)), 0.5)
    assert steer.update(behind, 0.5).brake > 0  # the next sharp turn brakes again


def _night():
    """Dark street: only the middle is lit, the HUD sits in the dark part."""
    rng = np.random.default_rng(3)
    img = rng.integers(4, 12, (H, W, 3)).astype(np.uint8)
    img[200:540, 330:900] = 70
    _minimap(img, BIG)
    return img


def test_dark_scenery_is_not_cut_off_as_a_border():
    assert detect_video_rect(_night()) == (0.0, 0.0, 1.0, 1.0)


def test_game_picture_is_still_found_inside_a_viewer_window():
    window = np.full((1000, 1600, 3), 31, np.uint8)
    window[80:755, 200:1400] = cv2.resize(_scene(), (1200, 675))
    cv2.putText(window, "Viewer", (60, 950), 0, 1, (230, 230, 230), 2)
    got = detect_video_rect(window)
    assert got == pytest.approx((200 / 1600, 0.08, 1400 / 1600, 0.755), abs=0.01)
