"""Steering and braking for where the vehicle will be when the late picture's answer reaches it. The driving is
simulated with the real aiming and steering; the route is given as points on GTA VI's tilted minimap."""

import math
from collections import deque
from types import SimpleNamespace as NS

import numpy as np
import pytest

import vision_gps as v
from agent import AgentConfig
from profiles import GAME_PROFILES, PLATFORM_PROFILES
from test_keep_to_the_line import bend
from test_traffic import OWN, make, seen

HALF, OFF = 61.0, 3.05  # pixels
CURVES = bend((40, 0), (60, 45), (60, -60), (60, 50), (60, -40), (120, 0))
CORNERS = bend((70, 0), (6, 90), (70, 0), (6, -90), (70, 0), (8, 60), (80, 0))


def reading(route, x, y, way, near, rng):
    d = route[near:near + 130] - (x, y)
    side, ahead = d[:, 0] * math.cos(way) - d[:, 1] * math.sin(way), d[:, 0] * math.sin(way) + d[:, 1] * math.cos(way)
    k = 2.2 / (1 + np.clip(ahead, -25, None) * 0.012)
    px, py = side * k, -ahead * k * 0.65
    dist = np.hypot(px[0], py[0]) + np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])

    def points(first, step, n):
        at = HALF * (first + step * np.arange(n))
        return [(float(np.interp(r, dist, px) + rng.normal(0, 0.35)), float(np.interp(r, dist, py) + rng.normal(0, 0.35)))
                for r in at]

    line = points(0.3, v.AIM_STEP, 13)
    ax, ay = v.aim_point(line[:7], (0, 0), OFF)
    angle = math.atan2(ax, -ay)
    return v.GpsReading(True, angle, max(-1, min(1, angle / (math.pi / 2))), 500, (0, 0, 1, 1), (0, 0), "teal", None,
                        0.0, *v.next_turn(points(0.3, 0.15, 10)), tuple(line), HALF, OFF)


def drive(monkeypatch, route, delay, known, seed, power, dt=1 / 60):
    """How far off the route it was (rms, metres), and how much the stick moved per second."""
    rng, now = np.random.default_rng(seed), [100.0]
    monkeypatch.setattr(v, "time", NS(monotonic=lambda: now[0]))
    ctl, soon = v.SteeringController(dead_zone=GAME_PROFILES["gta_vi"].stick_dead_zone), v.RouteAhead()
    x, y, way, speed, wheel, near = rng.uniform(-1.5, 1.5), 0.0, rng.uniform(-0.1, 0.1), rng.uniform(6, 10), 0.0, 0
    late, off, stick = deque([v.ReflexOutput(0, 0, 0)] * round(delay / dt)), [], []
    for _ in range(int(25 / dt)):
        now[0] += dt
        r = soon.see(reading(route, x, y, way, near, rng), speed * known * 2.2 * 0.65 / HALF, now[0])
        late.append(ctl.update(r.for_vehicle(), 0.7))
        o = late.popleft()
        wheel += (1 - 0.7 ** (dt / 0.05)) * (math.copysign(max(0.0, abs(o.steer) - 0.25) / 0.75, o.steer) - wheel)
        speed += ((22 * power * o.throttle if o.throttle >= 0.25 else 0) - 30 * o.brake - speed) * (1 - 0.95 ** (dt / 0.05))
        speed = max(0.0, speed)
        most = 7 / max(speed, 1)
        way += max(-most, min(most, speed / 6.5 * wheel)) * dt
        x, y = x + speed * math.sin(way) * dt, y + speed * math.cos(way) * dt
        near += int(np.argmin(np.hypot(*(route[near:near + 12] - (x, y)).T)))
        if near > len(route) - 12:
            break
        t = route[near + 1] - route[near]
        off.append(((x - route[near][0]) * t[1] - (y - route[near][1]) * t[0]) / math.hypot(*t))
        stick.append(o.steer)
    return np.sqrt(np.mean(np.square(off))), np.abs(np.diff(stick)).sum() / (len(stick) * dt)


@pytest.mark.parametrize("delay", (0.05, 0.10, 0.15))
@pytest.mark.parametrize("route, power", ((CURVES, 1.6), (CORNERS, 1.6)), ids=("curves", "corners"))
def test_it_swings_less_when_it_knows_the_delay(monkeypatch, route, power, delay):
    today, now = (np.mean([drive(monkeypatch, route, delay, known, seed, power) for seed in range(4)], 0)
                  for known in (0.0, delay))
    assert now[0] < today[0]
    assert now[1] < 1.1 * today[1]  # and not by a restless stick


def way(points):
    return v.GpsReading(True, 0.0, 0.0, 500, (0, 0, 1, 1), (0, 0), "teal", None, 0.0, 0.0, 2.0, tuple(points), HALF, OFF)


def test_a_straight_route_stays_as_it_is():
    r = way([(5.0, -HALF * (0.3 + 0.05 * i)) for i in range(13)])
    near = v.replace(r, error=r.after(1e-9).error)
    assert r.after(0.2).error == pytest.approx(near.error, abs=0.01) and r.after(0.2).turn_at == pytest.approx(1.8)


def test_without_a_route_or_a_delay_nothing_changes():
    r = way([(0.0, -20.0 - 3 * i) for i in range(13)])
    assert r.after(0.0) is r and v.replace(r, found=False).after(0.2).found is False
    assert v.replace(r, way=()).after(0.2).error == 0.0
    assert v.RouteAhead().see(r, 0.0, 1.0) is r


@pytest.mark.parametrize("delay", (0.0, 0.1))
def test_the_gap_to_the_car_in_front_counts_the_delay(monkeypatch, delay):
    a, *_ = make(monkeypatch, [])
    t, gap = 100.0, 40.0
    while not a.traffic.limit(1.0, 0.0, t)[1] and gap > 0:
        t, gap = t + 0.05, gap - 0.5  # 10 m/s nearer
        a.traffic.delay = delay
        a.traffic.see([OWN, seen(gap)], 0.0, t)
    assert gap == pytest.approx(32.0 + 10 * delay, abs=1.6)


def test_a_game_on_this_pc_has_no_stream_delay():
    assert PLATFORM_PROFILES["pc"].stream_delay_ms == 0 < PLATFORM_PROFILES["playstation"].stream_delay_ms
    assert AgentConfig().stream_delay_s == 0.0


def test_how_far_it_gets_comes_from_the_minimap(monkeypatch):
    a, *_ = make(monkeypatch, [])
    r = v.GpsReading(True, 0.0, 0.0, 99, (20, 40, 120, 90), (70, 70), "teal")
    speeds = [None, 24.8, None, None]
    a._road_speed = NS(update=lambda *_: speeds.pop(0), reset=lambda: None)
    a.gps = NS(shown=True)
    a.timing.latest["pad"] = (0.02, 0.03)
    frame = np.zeros((90, 160, 3), np.uint8)
    assert a._driven_since(frame, r, 50.0) == 0.0 and len(speeds) == 4  # no delay set: off
    a.cfg.stream_delay_s = 0.08
    assert a._driven_since(frame, r, 50.0) == 0.0 and a.traffic.delay == pytest.approx(0.1)
    far = a._driven_since(frame, r, 50.2)
    assert far == pytest.approx(0.1 * 24.8 / 124 * 50 / 25)
    assert a._driven_since(frame, r, 50.4) == far  # not known in a sharp turn: the last one holds
    assert a._driven_since(frame, r, 51.25) == 0.0  # but not for long
