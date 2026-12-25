"""GTA VI's HUD as measured on real PS5 footage: two minimap sizes, a minimap that hides, map icons that
are not a route, and the ringed compass pin. Frames are drawn here; the sizes and colours are real."""

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from capture import detect_video_rect
from profiles import GAME_PROFILES
from vision_gps import CompassTracker, GpsReading, GpsTracker, SteeringController, StuckDetector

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
        cx, cy = _minimap(img, layout, [(0, -8), (side * 5, -14), (side * 35, -24)], inverted)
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


@pytest.mark.parametrize("layout", [BIG, SMALL], ids=["always visible", "dynamic"])
def test_minimap_is_seen_on_pale_streets(layout):
    """Real pictures: the disc is only a little wider than the arrow, and pale sand or concrete around it
    must not be mistaken for a hidden minimap."""
    gps = _tracker()
    img = np.full((H, W, 3), (200, 210, 220), np.uint8)
    cx, cy = _minimap(img, layout, [(0, -12), (0, -50)])
    # the pale street right up to the edge of the disc
    mask = np.zeros((H, W), np.uint8)
    cv2.circle(mask, (cx, cy), 11, 255, -1)
    cv2.circle(mask, (cx, cy), 5 if layout is BIG else 4, 0, -1)
    img[mask > 0] = (200, 210, 220)
    cv2.line(img, (cx, cy - 12), (cx, cy - 50), TEAL, 5)
    for _ in range(gps.cfg.hide_after + 5):
        r = gps.analyze(img)
    assert gps.shown and r.found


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


def _real(bar, near=None, at=(0, 0)):
    """A dark picture with a real compass bar (0, 1: home and a contact, no destination; 2: a destination
    187 m away) and, if wanted, a real marker with its distance (0-2) around ``at``."""
    strip = cv2.imread(str(Path(__file__).parent / "fixtures" / "gta_vi_destination.png"))
    img = np.full((H, W, 3), 12, np.uint8)
    img[8:52, 340:684] = strip[bar * 44:bar * 44 + 44]
    if near is not None:
        img[at[1] - 20:at[1] + 40, at[0] - 50:at[0] + 50] = strip[132:192, near * 100:near * 100 + 100]
    return img


def _read(img, size=(W, H)):
    return CompassTracker(GAME.vision()[1]).analyze(cv2.resize(img, size, interpolation=cv2.INTER_CUBIC))


SIZES = [(1024, 576), (1280, 720), (1920, 1080), (2560, 1440)]


@pytest.mark.parametrize("size", SIZES)
def test_the_own_home_on_the_compass_is_not_the_destination(size):
    assert not _read(_real(0), size).found and not _read(_real(1), size).found
    r = _read(_real(2), size)
    assert r.found and r.error == pytest.approx(-0.96, abs=0.03)


@pytest.mark.parametrize("size", SIZES)
def test_the_destination_close_by_is_read_from_the_picture(size):
    for near in range(3):
        for x, err in ((200, -0.33), (512, 0.0), (770, 0.28)):
            r = _read(_real(0, near, (x, 224)), size)
            assert r.found and r.error == pytest.approx(err, abs=0.05)
            assert abs(r.marker_px[0] / size[0] - x / W) < 0.005


def test_a_destination_out_of_view_waits_at_the_edge():
    marker = _real(0, 0, (512, 224))[204:236, 500:524]
    for x, err in ((6, -1.0), (994, 1.0)):
        img = _real(0)
        img[204:236, x:x + 24] = marker
        assert _read(img).error == err


def test_teal_things_in_the_picture_are_not_the_destination():
    img = _real(0)
    cv2.circle(img, (300, 200), 6, TEAL, -1)  # no hole
    cv2.rectangle(img, (600, 200), (611, 212), TEAL, -1)
    img[215:225, 290:310] = 255
    assert not _read(img).found
    hidden = _real(0, 0, (512, 224))
    hidden[:60] = 12  # no compass: a menu, the map or a film
    assert not _read(hidden).found  # never seen yet
    compass = CompassTracker(GAME.vision()[1])
    assert compass.analyze(_real(0, 0, (512, 224))).found
    found = [compass.analyze(hidden).found for _ in range(compass.cfg.hide_after + 2)]
    assert not found[-1]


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


def _at(error):
    return GpsReading(True, error * math.pi / 2, error, 99, (0, 0, 1, 1), (0, 0))


def test_small_corrections_get_past_the_stick_dead_zone(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    steer = SteeringController()
    for _ in range(40):
        now[0] += 0.04
        out = steer.update(_at(-0.1), 0.6)
    assert -0.35 < out.steer < -0.2
    for _ in range(40):
        now[0] += 0.04
        out = steer.update(_at(0.0), 0.6)
    assert abs(out.steer) < 0.01  # straight ahead stays straight


def test_steering_lets_go_while_the_vehicle_is_still_turning(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    held, turning = SteeringController(), SteeringController()
    for i in range(10):
        now[0] += 0.04
        a = held.update(_at(0.3), 0.6)
        now[0] += 1e-9
        b = turning.update(_at(0.6 - 0.033 * i), 0.6)
    assert b.steer < a.steer - 0.1  # same error now, but already swinging back


def test_finding_the_route_again_does_not_kick_the_stick(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    steer = SteeringController()
    steer.update(_at(0.0), 0.6)
    now[0] += 0.04
    steer.update(GpsReading(False, 0.0, 0.0, 0, (0, 0, 1, 1), (0, 0)), 0.6)
    now[0] += 0.04
    assert steer.update(_at(0.2), 0.6).steer < 0.3


def _watch(monkeypatch, scene_at, map_at, minimap=True, seconds=6.0, fps=24):
    """Feed the stuck detector generated video; returns when it first says stuck (None: never)."""
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    stuck, box = StuckDetector(), (20, 440, 240, 560)
    for i in range(int(seconds * fps)):
        t = i / fps
        now[0] = 100.0 + t
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = scene_at(t)[..., None]
        img[440:560, 20:240] = map_at(t)[..., None]
        if stuck.update(img, True, box if minimap else None):
            return t
    return None


_WIDE = cv2.resize(np.random.default_rng(5).integers(60, 110, (36, 120)).astype(np.uint8), (2400, 576))


def _drift(speed, size, top=0):
    h, w = size
    return lambda t: _WIDE[top: top + h, int(speed * t): int(speed * t) + w]


def test_slow_driving_in_the_dark_is_not_stuck(monkeypatch):
    dark = np.full((H, W), 12, np.uint8)
    dim = lambda t: (_drift(25, (H, W))(t) // 4)  # noqa: E731
    assert _watch(monkeypatch, dim, _drift(20, (120, 220))) is None
    assert _watch(monkeypatch, lambda t: dark, lambda t: _WIDE[:120, :220]) is not None


def test_spinning_against_a_wall_is_stuck_although_the_camera_sways(monkeypatch):
    sway = lambda t: _WIDE[:, 300 + int(40 * math.sin(5 * t)):][:, :W]  # noqa: E731
    still = lambda t: _WIDE[:120, :220]  # noqa: E731
    at = _watch(monkeypatch, sway, still)
    assert at is not None and at < 4.5
    assert _watch(monkeypatch, sway, still, minimap=False) is None  # the scene alone cannot tell


def _streets():
    """A made-up town map, larger than the minimap."""
    rng = np.random.default_rng(7)
    town = np.full((900, 900), 200, np.uint8)
    for x, y, w, h in zip(rng.integers(0, 880, 500), rng.integers(0, 880, 500), rng.integers(8, 40, 500),
                          rng.integers(8, 40, 500)):
        cv2.rectangle(town, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(120, 235)), -1)
    return cv2.GaussianBlur(town, (3, 3), 0)


_TOWN, _BOX, _ARROW = _streets(), (20, 440, 240, 560), (130, 530)


def _first_stuck(monkeypatch, way, turn, seconds, gas=lambda t: True):
    """Drive over the town map: ``way(t)`` px forward, turned by ``turn(t)`` degrees, in front of a scene
    that never keeps still. Returns when the detector first says stuck."""
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    stuck, (x0, y0, x1, y1) = StuckDetector(), _BOX
    for i in range(int(seconds * 20)):
        t = i / 20
        now[0] = 100.0 + t
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = _WIDE[:, 300 + int(60 * math.sin(5 * t)):][:, :W, None]
        turned = cv2.getRotationMatrix2D((450, 600 - way(t)), turn(t), 1.0)
        turned[:, 2] += _ARROW[0] - x0 - 450, _ARROW[1] - y0 - 600 + way(t)
        img[y0:y1, x0:x1] = cv2.warpAffine(_TOWN, turned, (x1 - x0, y1 - y0))[..., None]
        cv2.circle(img, _ARROW, 6, (15, 15, 15), -1)
        if stuck.update(img, gas(t), _BOX, _ARROW):
            return t
    return None


def test_rocking_against_a_fence_is_noticed_within_seconds(monkeypatch):
    """Real ride: half a minute of spinning wheels, because the minimap turned with the rocking bike."""
    rock = lambda t: 6 * math.sin(3 * t)  # noqa: E731
    drive_4s = lambda t: 12 * min(t, 4.0)  # noqa: E731
    at = _first_stuck(monkeypatch, drive_4s, rock, 12)
    assert at is not None and 5 < at < 6.8
    assert _first_stuck(monkeypatch, lambda t: 4 * t, rock, 20) is None  # slow, but it gets somewhere
    assert _first_stuck(monkeypatch, lambda t: 12 * t, rock, 20) is None


def test_a_parked_bike_has_time_to_start(monkeypatch):
    start = lambda t: 10 * max(0.0, t - 2.5)  # noqa: E731
    assert _first_stuck(monkeypatch, start, lambda t: 0, 12) is None
    at = _first_stuck(monkeypatch, lambda t: 0, lambda t: 0, 12)  # it never starts
    assert at is not None and at < 4
    assert _first_stuck(monkeypatch, lambda t: 0, lambda t: 0, 12, gas=lambda t: False) is None


def test_letting_go_of_the_gas_starts_the_watch_again(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    stuck, img = StuckDetector(), np.full((H, W, 3), 90, np.uint8)
    for i in range(20 * 20):  # waiting behind a car: short pushes only
        now[0] += 0.05
        assert not stuck.update(img, i % 40 < 30, _BOX, _ARROW)
