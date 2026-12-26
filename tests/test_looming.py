"""A small 3D world: a road, something on it, and a camera that drives."""
import cv2
import numpy as np
import pytest

from looming import Looming
from traffic import OWN_FRONT_M, Box, Traffic

W, H, F, EYE, FAR = 960, 540, 1.03 * 960, 1.75, 0.43 * 540
RNG = np.random.default_rng(1)


def noise(h, w, cell):
    small = RNG.integers(40, 215, (max(2, h // cell), max(2, w // cell)), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


SKY, ROAD, THING = noise(H, W, 14), noise(4000, 400, 6), noise(300, 300, 12)


def picture(way, things):
    """``things``: (distance at the start, left, right, bottom, top) in metres; ``way``: metres driven."""
    out = SKY.copy()
    ys = np.arange(round(FAR) + 1, H)
    depth = EYE * F / (ys - FAR)
    x = (np.arange(W)[None] - W / 2) * depth[:, None] / F
    out[ys] = ROAD[((depth[:, None] + way) * 12).astype(int) % 4000, (x * 12 + 200).astype(int) % 400]
    for z, left, right, bottom, top in sorted(things, reverse=True):
        z -= way
        if z < 3:
            continue
        x0, x1 = (W / 2 + v * F / z for v in (left, right))
        y0, y1 = (FAR + (EYE - v) * F / z for v in (top, bottom))
        m = np.float32([[(x1 - x0) / 300, 0, x0], [0, (y1 - y0) / 300, y0]])
        shown = cv2.warpAffine(np.full((300, 300), 255, np.uint8), m, (W, H))
        out = np.where(shown > 127, cv2.warpAffine(THING, m, (W, H)), out)
    grain = RNG.normal(0, 2, out.shape)  # the video stream
    return cv2.cvtColor(np.clip(out + grain, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def drive(speed, things, seconds, moving=0.0):
    """[(distance of the first thing, growth per second)]"""
    eye, out = Looming(), []
    for i in range(int(seconds / 0.125)):
        t = i * 0.125
        now = [(z + moving * t, *rest) for z, *rest in things]
        out.append((now[0][0] - speed * t if now else 99.0, eye.see(picture(speed * t, now), 0.5, 0.51, t)))
    return out


@pytest.mark.parametrize("speed", (8, 15, 25))
def test_something_standing_in_the_way(speed):
    seen = [(z, rate) for z, rate in drive(speed, [(4.0 * speed, -1.3, 1.3, 0.3, 3.5)], 3.0) if z < 2.5 * speed]
    good = [rate == pytest.approx(speed / z, rel=0.3) for z, rate in seen]
    assert sum(good) > 0.75 * len(good), seen


@pytest.mark.parametrize("things, moving", [
    ([], 0.0),  # an empty road
    ([(20, -1.0, 1.0, 0.0, 1.9)], 15.0),  # a car that drives as fast
    ([(60, -8.0, 8.0, 5.5, 7.0)], 0.0),  # a sign gantry
    ([(40, 2.6, 4.6, 0.0, 2.0), (55, -5.6, -3.4, 0.0, 2.5)], 0.0),  # parked on both sides
])
def test_nothing_in_the_way(things, moving):
    assert max(rate for _, rate in drive(15, things, 3.5, moving)) < 0.3


def test_a_long_pause_starts_again():
    eye = Looming()
    for i in range(4):
        eye.see(picture(i * 2.0, [(30, -1.3, 1.3, 0.3, 3.5)]), 0.5, 0.51, i * 0.125)
    assert eye.see(picture(20.0, [(30, -1.3, 1.3, 0.3, 3.5)]), 0.5, 0.51, 5.0) == 0.0


@pytest.mark.parametrize("speed", (10, 16))
def test_it_brakes_before_an_unknown_thing(speed):
    """The whole way round, with a picture that is 0.15 s old, as over Remote Play."""
    eye, t, own = Looming(), Traffic(), Box("car", 0.9, 0.36, 0.51, 0.64, 0.88)
    way, now, seen, gas0 = 0.0, 0.0, [], 0.25 * speed / 6.0
    truck = [(70.0, -1.3, 1.3, 0.3, 3.5)]
    t._speed = 0.8 * speed
    touch = None
    for i in range(int(9 / 0.05)):
        now += 0.05
        seen.append((now, way))
        if i % 3 == 0 and len(seen) > 3:
            t0, w0 = seen[-4]
            t.see([own], 0.0, now)
            t.grows(eye.see(picture(w0, truck), 0.5, own.y0, t0), now)
        gas, brake = t.limit(gas0, 0.0, now)
        speed = max(0.0, speed + 0.05 * (6.0 * gas - 9.0 * brake - 0.25 * speed))
        way += 0.05 * speed
        if way > 70.0 - OWN_FRONT_M:
            touch = speed
            break
    assert touch is None or touch < 4.0  # walking pace at most
