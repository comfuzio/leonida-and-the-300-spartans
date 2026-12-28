"""The same scene at 24, 30 and 60 pictures a second must lead to nearly the same steering and the same patience."""

import math
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import foot
import vision_gps as v
from defence import Danger
from foot import TargetTracker
from profiles import GAME_PROFILES
from test_defence import RED, picture

RATES = (24, 30, 60)
FINE = 120  # steps a second of the pretended car; every rate above divides it


@pytest.fixture
def clock(monkeypatch):
    c = NS(now=100.0)
    monkeypatch.setattr(v, "time", NS(monotonic=lambda: c.now))
    return c


def at(error, found=True):
    return v.GpsReading(found, error * math.pi / 2, error, 99, (0, 0, 1, 1), (0, 0))


def sticks(clock, rate, error, seconds=3.0, jitter=0.0):
    """The stick, sampled 6 times a second (all rates have a picture then), for ``error(t)``."""
    clock.now, ctl, rng, out = 100.0, v.SteeringController(), np.random.default_rng(1), []
    for i in range(int(seconds * rate)):
        t = i / rate
        clock.now = 100.0 + t
        e = error(t)
        out.append(ctl.update(at(0.0 if e is None else e + rng.normal(0, jitter), e is not None), 0.7).steer)
    return np.array(out)


@pytest.mark.parametrize("error", [
    lambda t: min(0.4, max(0.0, t - 0.5)),  # a bend begins
    lambda t: 0.5 * math.sin(2 * t),  # a winding road
    lambda t: 0.4 if t < 1.0 else None,  # the line is lost
], ids=["bend", "winding", "lost"])
def test_the_stick_moves_the_same_way(clock, error):
    slow = sticks(clock, 24, error)[::4]
    for rate in (30, 60):
        assert np.abs(sticks(clock, rate, error)[::rate // 6] - slow).max() < 0.13


def test_a_jittery_reading_is_not_answered_with_more_nerves(clock):
    def nerves(rate):  # how far the stick is from its own calm course
        s = sticks(clock, rate, lambda t: 0.3, seconds=20, jitter=0.02)[rate:]
        return float(s.std())

    assert nerves(60) < 1.15 * nerves(24) and nerves(30) < 1.15 * nerves(24)


def ride(clock, rate, seconds=20.0):
    """Metres beside a winding road over time; the car, the picture's delay and the jitter are pretended."""
    clock.now, ctl, rng = 100.0, v.SteeringController(dead_zone=0.0), np.random.default_rng(2)
    side, way, wheel, stick, seen, out = 2.0, 0.0, 0.0, 0.0, [], []
    for i in range(int(seconds * FINE)):
        t = i / FINE
        road = 0.35 * math.sin(0.6 * t)
        seen.append((side, way - road))
        if i % (FINE // rate) == 0:
            clock.now = 100.0 + t
            off, turned = seen[max(0, len(seen) - 1 - round(0.1 * FINE))]
            stick = ctl.update(at(max(-1, min(1, -math.atan2(off, 15) - turned + rng.normal(0, 0.01)))), 0.7).steer
        wheel += (stick - wheel) * 6 / FINE
        way += 0.9 * wheel / FINE
        side += 14 * math.sin(way - road) / FINE
        out.append(side)
    return np.array(out)


def test_the_car_stays_as_close_to_the_road(clock):
    off = {rate: ride(clock, rate) for rate in RATES}
    assert np.abs(off[24][FINE * 5:]).max() < 3
    for rate in (30, 60):
        assert np.abs(off[rate] - off[24]).max() < 0.5


@pytest.mark.parametrize("rate", RATES)
def test_minimap_and_compass_count_as_hidden_after_the_same_time(rate):
    minimap, compass = GAME_PROFILES["gta_vi"].vision()
    shown = np.full((576, 1024, 3), 60, np.uint8)
    (x0, y0, x1, y1), (ax, ay) = minimap.roi, minimap.center
    for x, y in ((round((x0 + ax * (x1 - x0)) * 1024), round((y0 + ay * (y1 - y0)) * 576)), (512, 20)):
        cv2.circle(shown, (x, y), 6, (15, 15, 15), -1)
        cv2.circle(shown, (x, y), 2, (255, 255, 255), -1)
    empty = np.full((576, 1024, 3), 60, np.uint8)
    for tracker in (v.GpsTracker(minimap), v.CompassTracker(compass)):
        tracker.analyze(shown, 100.0)
        gone = next(i / rate for i in range(1, 200) if tracker.analyze(empty, 100.0 + i / rate) is None
                    or tracker._presence.hidden)
        assert gone == pytest.approx(10 / 24, abs=0.03)


def test_a_gap_in_the_video_does_not_hide_the_minimap():
    p = v._HudPresence()
    p.update(255, 0.4, 100.0)
    p.update(0, 0.4, 103.0)
    assert not p.hidden


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("misses", (4, 12))
def test_a_target_is_given_up_after_the_same_time(monkeypatch, rate, misses):
    c = NS(now=100.0)
    monkeypatch.setattr(foot, "time", NS(monotonic=lambda: c.now))
    img = np.full((360, 640, 3), 90, np.uint8)
    cv2.circle(img, (300, 150), 12, (40, 200, 240), -1)
    t = TargetTracker(img, 300 / 640, 150 / 360, max_misses=misses)
    assert t.update(img).found
    blank, n = np.full_like(img, 90), 0
    while not t.lost:
        n += 1
        c.now = 100.0 + n / rate
        t.update(blank)
    assert n / rate == pytest.approx(misses / 24, abs=0.03)


@pytest.mark.parametrize("rate", RATES)
def test_the_police_bar_has_to_stay_for_the_same_time(rate):
    d = Danger()
    seen = next(i / rate for i in range(100) if d.update(100.0 + i / rate, picture(bar=RED), False) == "police")
    assert seen == pytest.approx(2 / 24, abs=0.02)


@pytest.mark.parametrize("rate", RATES)
def test_stuck_is_noticed_after_the_same_time(clock, rate):
    stuck, img = v.StuckDetector(), np.random.default_rng(1).integers(0, 255, (576, 1024, 3), np.uint8)
    for i in range(10 * rate):
        clock.now = 100.0 + i / rate
        if stuck.update(img, True):
            break
    assert i / rate == pytest.approx(3.0, abs=0.1)
