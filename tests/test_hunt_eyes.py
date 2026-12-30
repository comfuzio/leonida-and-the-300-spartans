"""The red spots of focus (hunt_eyes.py). Everything is drawn: nobody has compared it with the game yet."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hunt_eyes import H, MANY, W, Spots  # noqa: E402

LIGHTS = {"day": lambda f: f, "dusk": lambda f: f * np.array([0.7, 0.55, 0.6]), "night": lambda f: f * np.array([0.42, 0.33, 0.3]),
          "low sun": lambda f: f * np.array([0.65, 0.85, 1.1]), "fog": lambda f: 0.6 * f + 70}


def slow(f):
    """Focus takes some colour away and makes the picture lighter (that is how it looked at the shooting ranges)."""
    grey = f.mean(2, keepdims=True)
    return (0.75 * f + 0.25 * grey) * 1.15


def ground(seed):
    r = np.random.default_rng(seed)
    f = np.full((H, W, 3), (60, 95, 85), np.float32)
    f += cv2.resize(r.normal(0, 18, (18, 32)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    f = np.ascontiguousarray(f)
    for _ in range(900):  # grass
        x, y, h = r.integers(0, W), r.integers(120, H), r.integers(6, 26)
        c = r.uniform(0.6, 1.35)
        cv2.line(f, (int(x), int(y)), (int(x + r.integers(-5, 6)), int(y - h)), (45 * c, 95 * c, 80 * c), 1, cv2.LINE_AA)
    return f


def beast(f, x, y, s=1.0):
    c = (62, 78, 98)
    cv2.ellipse(f, (x, y), (int(95 * s), int(42 * s)), 0, 0, 360, c, -1, cv2.LINE_AA)
    cv2.ellipse(f, (x + int(105 * s), y - int(45 * s)), (int(32 * s), int(20 * s)), 20, 0, 360, c, -1, cv2.LINE_AA)
    for dx in (-70, -50, 50, 70):
        cv2.line(f, (x + int(dx * s), y + int(20 * s)), (x + int(dx * s), y + int(95 * s)), (50, 62, 80), max(2, int(9 * s)), cv2.LINE_AA)
    for dx, dy in ((-40, -10), (0, 8), (40, -14), (-65, 5)):
        cv2.ellipse(f, (x + int(dx * s), y + int(dy * s)), (int(16 * s), int(6 * s)), 15, 0, 360, (52, 66, 84), -1, cv2.LINE_AA)


def spot(f, x, y, size, red=(45, 45, 215)):
    a = np.zeros((H, W), np.float32)
    cv2.circle(a, (x, y), size, 1.0, -1, cv2.LINE_AA)
    a = (0.85 * cv2.GaussianBlur(a, (0, 0), max(0.6, 0.12 * size)))[..., None]
    f[:] = f * (1 - a) + np.array(red, np.float32) * a


def finish(f, light, seed, shift=(0, 0)):
    f = np.roll(LIGHTS[light](f), shift, (1, 0)) + np.random.default_rng(seed).normal(0, 2.5, f.shape)
    ok, j = cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])  # as it comes through a stream
    assert ok
    return cv2.imdecode(j, 1)


def pair(light="day", size=9, decoy=lambda f: None, focus=True, seed=1, shift=(0, 0), new=lambda f: None, s=1.0):
    """A picture before focus and three in focus."""
    f = ground(seed)
    beast(f, 520, 280, s)
    decoy(f)
    out = [finish(f, light, seed)]
    g = f.copy()
    if focus:
        spot(g, 520 + round(58 * s), 280 - round(8 * s), size)
    new(g)
    return out[0], [finish(slow(g), light, seed + i, (shift[0] + 3 * i, shift[1])) for i in range(3)]


def looked(before, after):
    e = Spots()
    if before is not None:
        e.before(before)
    for f in after:
        out = e.look(f)
    return out


def sure(*a, **k):
    return [o for o in looked(*pair(*a, **k)) if o.sure]


@pytest.mark.parametrize("light", LIGHTS)
@pytest.mark.parametrize("size", [6, 12, 22])
def test_the_spot_in_every_light(light, size):
    got = sure(light, size, s=max(1.0, size / 12))
    assert len(got) == 1
    s = max(1.0, size / 12)
    assert np.hypot(got[0].x - 526 - 58 * s, got[0].y - 280 + 8 * s) < 4 and got[0].size == pytest.approx(size, rel=0.35)


def test_the_view_may_have_moved():
    got = sure(shift=(32, -18))
    assert len(got) == 1 and abs(got[0].x - 520 - 58 - 38) < 4


def flowers(f):
    r = np.random.default_rng(5)
    for _ in range(14):
        cv2.circle(f, (int(r.integers(180, 420)), int(r.integers(300, 460))), int(r.integers(4, 9)), (40, 35, 200), -1, cv2.LINE_AA)


def sign(f):
    cv2.circle(f, (300, 200), 24, (40, 40, 205), -1, cv2.LINE_AA)
    cv2.rectangle(f, (286, 196), (314, 204), (235, 235, 235), -1)


def blood(f):
    for dx, dy, a, b in ((-20, 0, 16, 9), (-6, 10, 9, 12), (-30, 14, 7, 5)):
        cv2.ellipse(f, (520 + dx, 280 + dy), (a, b), 30, 0, 360, (25, 22, 130), -1, cv2.LINE_AA)


def lamp(f):
    cv2.circle(f, (700, 180), 8, (40, 40, 230), -1, cv2.LINE_AA)


@pytest.mark.parametrize("light", LIGHTS)
@pytest.mark.parametrize("decoy", [flowers, sign, blood, lamp])
def test_red_things_that_were_there_before_are_none(decoy, light):
    assert not sure(light, decoy=decoy, focus=False)


@pytest.mark.parametrize("decoy", [flowers, sign, lamp])
def test_the_spot_beside_other_red_things(decoy):
    got = sure(decoy=decoy)
    assert len(got) == 1 and abs(got[0].x - 584) < 5


def test_nothing_red_nothing_found():
    for light in LIGHTS:
        assert not sure(light, focus=False)


def test_without_a_picture_from_before_nobody_shoots():
    got = looked(None, pair()[1])
    assert got and not any(o.sure for o in got) and "before focus" in got[0].why


def test_one_picture_is_not_enough():
    before, after = pair()
    assert not any(o.sure for o in looked(before, after[:2]))


def test_another_place_is_no_comparison():
    before, _ = pair(seed=1)
    f = ground(77)
    cv2.rectangle(f, (380, 150), (700, 420), (90, 90, 90), -1)
    spot(f, 540, 280, 10)
    got = looked(before, [finish(f, "day", i) for i in range(3)])
    assert not any(o.sure for o in got)


def test_many_new_red_things_are_something_else():
    def lights(f):
        for i in range(MANY + 3):
            spot(f, 150 + 90 * i, 440 - 20 * (i % 3), 9)
    assert not sure(new=lights)


def test_a_long_red_streak_is_no_spot():
    assert not sure(focus=False, new=lambda f: cv2.line(f, (300, 200), (420, 215), (40, 40, 220), 9))
