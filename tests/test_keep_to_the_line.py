"""A simulated car drives along a drawn minimap: the real route reading and the real steering, closed loop.
Speed, turning circle and the minimap's scale and tilt are measured from a drive on the PS5."""
import math
from collections import deque

import cv2
import numpy as np
import pytest

import vision_gps as v
from profiles import GAME_PROFILES

DT = 1 / 20


def bend(*parts, step=1.0):
    """A route from (metres, degrees turned over them) pieces; starts at (0, 0) going north."""
    x = y = way = 0.0
    out = [(x, y)]
    for length, turn in parts:
        n = max(1, round(length / step))
        for _ in range(n):
            way += math.radians(turn) / n
            x, y = x + step * math.sin(way), y + step * math.cos(way)
            out.append((x, y))
    return np.array(out)


def draw(cfg, route, x, y, way, near):
    """The minimap as GTA VI shows it: tilted, turned with the car, the line starting a little ahead."""
    f = np.full((576, 1024, 3), 40, np.uint8)
    x0, y0, x1, y1 = cfg.roi
    px0, py0, px1, py1 = int(x0 * 1024), int(y0 * 576), int(x1 * 1024), int(y1 * 576)
    cx, cy = px0 + cfg.center[0] * (px1 - px0), py0 + cfg.center[1] * (py1 - py0)
    d = route[near + 4:near + 110] - (x, y)
    side, ahead = d[:, 0] * math.cos(way) - d[:, 1] * math.sin(way), d[:, 0] * math.sin(way) + d[:, 1] * math.cos(way)
    ok = ahead > -25
    k = 2.2 / (1 + np.clip(ahead, -25, None) * 0.012)
    pts = np.stack([cx + side * k, cy - ahead * k * 0.65], 1)[ok]
    layer = f.copy()
    if len(pts) > 1:
        cv2.polylines(layer, [np.int32(np.rint(pts * 8))], False, (215, 235, 45), 9, cv2.LINE_AA, 3)
    f[py0:py1, px0:px1] = layer[py0:py1, px0:px1]
    cv2.circle(f, (round(cx), round(cy)), 6, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(f, (round(cx), round(cy)), 2, (255, 255, 255), -1, cv2.LINE_AA)
    return f


def drive(monkeypatch, route, seconds, side=0.0, speed_setting=0.7, dead_zone=None):
    """Returns the car's distance from the line (+ = right of it) at every step, and how far it got."""
    clock = [100.0]
    monkeypatch.setattr(v.time, "monotonic", lambda: clock[0])
    cfg, _ = GAME_PROFILES["gta_vi"].vision()
    gps = v.GpsTracker(cfg)
    ctl = v.SteeringController(dead_zone=GAME_PROFILES["gta_vi"].stick_dead_zone if dead_zone is None else dead_zone)
    x, y, way, speed, wheel, near = side, 0.0, 0.0, 3.0, 0.0, 0
    late, offs = deque([v.ReflexOutput(0, 0, 0)] * 3), []  # the picture is ~0.15 s old
    for _ in range(int(seconds / DT)):
        clock[0] += DT
        late.append(ctl.update(gps.analyze(draw(cfg, route, x, y, way, near)), speed_setting))
        o = late.popleft()
        wheel += 0.3 * (math.copysign(max(0.0, abs(o.steer) - 0.25) / 0.75, o.steer) - wheel)
        speed += ((22 * o.throttle if o.throttle >= 0.25 else 0) - (30 * o.brake) - speed) * 0.05
        speed = max(0.0, speed)
        way += max(-7 / max(speed, 1), min(7 / max(speed, 1), speed / 6.5 * wheel)) * DT
        x, y = x + speed * math.sin(way) * DT, y + speed * math.cos(way) * DT
        ahead = route[near:near + 12]
        near += int(np.argmin(np.hypot(*(ahead - (x, y)).T)))
        if near > len(route) - 12:
            break
        t = route[near + 1] - route[near]
        offs.append(((x - route[near][0]) * t[1] - (y - route[near][1]) * t[0]) / math.hypot(*t))
    return np.array(offs), near / len(route)


CURVE = bend((25, 0), (110, -45), (40, 0))
CORNER = bend((45, 0), (6, 90), (50, 0))


@pytest.mark.parametrize("side", [1, -1])
def test_does_not_cut_corners(monkeypatch, side):
    offs, got = drive(monkeypatch, CORNER * [side, 1], 25)
    assert got > 0.85  # all the way
    assert (offs * side).max() < 5 and (offs * side).min() > -5.5  # it was 8 to 9 m inside the corner


def test_comes_back_to_the_line_on_a_long_curve(monkeypatch):
    offs, got = drive(monkeypatch, CURVE, 25, side=4)
    assert got > 0.85
    assert np.abs(offs[len(offs) // 2:]).max() < 2.5


def test_stays_calm_on_a_straight_road(monkeypatch):
    offs, _ = drive(monkeypatch, bend((180, 0)), 15)
    assert np.abs(offs).max() < 1.5


def test_aim_point():
    straight = [(100, 100 - 5 * i) for i in range(1, 8)]
    assert v.aim_point(straight, (100, 100), 3) == straight[-1]
    corner = [(100, 90), (100, 80), (110, 80), (120, 80), (130, 80)]
    assert v.aim_point(corner, (100, 100), 3) == (100, 80)
    assert v.aim_point([(90, 85), (90, 70), (90, 40)], (100, 100), 3) == (90, 85)  # beside the line: back to it
    assert v.aim_point([(7, 7)], (100, 100), 3) == (7, 7)
