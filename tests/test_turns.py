"""Seeing a sharp turn on the route line, and slowing down for it. Drawn minimaps and a fake clock."""

import math
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import vision_gps as vg
from vision_gps import GpsReading, GpsTracker, MinimapConfig, SteeringController

HALF = 114  # half the minimap's height at 1080p


def analyze(*route):
    """``route``: points relative to the player, in minimap half-sizes (x right, y ahead)."""
    frame = np.full((1080, 1920, 3), 60, np.uint8)
    cfg = MinimapConfig()
    x0, y0, x1, y1 = (int(v * s) for v, s in zip(cfg.roi, (1920, 1080, 1920, 1080)))
    cx, cy = x0 + int(cfg.center[0] * (x1 - x0)), y0 + int(cfg.center[1] * (y1 - y0))
    pts = np.array([(cx + x * HALF, cy - y * HALF) for x, y in route], np.int32)
    colour = cv2.cvtColor(np.uint8([[[86, 190, 230]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    cv2.polylines(frame, [pts], False, colour, 11)
    r = GpsTracker(cfg).analyze(frame)
    assert r.found
    return r


def test_a_right_angle_is_seen_where_it_is():
    right = analyze((0, .1), (0, .9), (1.5, .9))
    assert math.degrees(right.turn) == pytest.approx(90, abs=12) and right.turn_at == pytest.approx(.9, abs=.2)
    left = analyze((0, .1), (0, .6), (-1.5, .6))
    assert math.degrees(left.turn) == pytest.approx(-90, abs=12) and left.turn_at < right.turn_at


@pytest.mark.parametrize("route", [
    ((0, .1), (0, 1.4)), ((0, .1), (.5, 1.4)), ((0, .1), (0, .4)),
    tuple((-.25 * y * y, y) for y in np.linspace(.1, 1.4, 12))])
def test_straight_roads_and_gentle_bends_are_no_turn(route):
    assert analyze(*route).turn == 0.0


def test_a_route_that_starts_beside_the_parked_vehicle_is_no_turn():
    assert analyze((.7, -.1), (1.0, -.1), (1.0, .6)).turn == 0.0


@pytest.fixture
def drive(monkeypatch):
    clock = NS(now=100.0)
    monkeypatch.setattr(vg, "time", NS(monotonic=lambda: clock.now))

    def run(speed, start=1.5, seconds=4.0, turn=math.pi / 2):
        """Towards a turn at ``speed`` half-sizes per second; [(distance, throttle, brake)]."""
        c, out, at = SteeringController(), [], start
        for _ in range(int(seconds * 24)):
            seen = round(at / .15) * .15
            r = GpsReading(True, 0.0, 0.0, 500, (0, 0, 1, 1), (0, 0), turn=turn if seen <= 1.5 else 0.0,
                           turn_at=seen if seen <= 1.5 else math.inf)
            o = c.update(r)
            out.append((at, o.throttle, o.brake))
            clock.now += 1 / 24
            at = max(.3, at - speed / 24)
        return out
    return run


def test_fast_towards_a_turn_less_gas_then_a_short_brake(drive):
    out = drive(speed=.6)
    assert out[0][1:] == (.65, 0.0)
    assert all(t < .3 for at, t, _ in out if at < 1.1)
    braked = [at for at, _, b in out if b]
    assert 8 <= len(braked) <= 14 and .5 < min(braked) and max(braked) < 1.2


@pytest.mark.parametrize("speed", [0.0, .1])
def test_parked_or_crawling_it_keeps_the_gas_and_never_brakes(drive, speed):
    out = drive(speed, start=.6, seconds=6)
    assert all(b == 0 and t >= .25 for _, t, b in out)


def test_no_turn_no_change(drive):
    assert all(o[1:] == (.65, 0.0) for o in drive(.6, turn=0.0, start=9))
