import math

import cv2
import numpy as np
import pytest

from range_place import FOCAL, Fit, Keeper, compare, moved

W, H = 960, 540


def _wall(seed: int, size: tuple[int, int]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size[1], size[0], 3), 110, np.uint8)
    for _ in range(260):
        x, y, w, h = rng.integers(0, size[0]), rng.integers(0, size[1]), rng.integers(6, 60), rng.integers(6, 60)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), tuple(int(c) for c in rng.integers(20, 240, 3)), -1)
    return img


WALLS = [(24.0, _wall(1, (1600, 700)), 40.0, 0.0), (14.0, _wall(2, (500, 260)), 8.0, -5.0), (17.0, _wall(3, (500, 260)), 9.0, 6.0)]  # how far, picture, m wide, m to the right


def scene(forward: float = 0.0, turn: float = 0.0, tilt: float = 0.0, light: float = 1.0) -> np.ndarray:
    """A drawn range: walls at different distances. ``forward`` in m, the angles in degrees to the right and up."""
    f, t, u = FOCAL * W, math.radians(turn), math.radians(tilt)
    ry = np.array([[math.cos(t), 0, -math.sin(t)], [0, 1, 0], [math.sin(t), 0, math.cos(t)]])
    rx = np.array([[1, 0, 0], [0, math.cos(u), math.sin(u)], [0, -math.sin(u), math.cos(u)]])
    out = np.full((H, W, 3), 150, np.uint8)
    for far, img, wide, right in WALLS:
        k = wide / img.shape[1]
        corners = [(right + x * k, y * k, far - forward) for x in (-img.shape[1] / 2, img.shape[1] / 2) for y in (-img.shape[0] / 2, img.shape[0] / 2)]
        seen = [(f * p[0] / p[2] + W / 2, f * p[1] / p[2] + H / 2) for p in (rx @ ry @ np.array(c) for c in corners)]
        flat = [(x, y) for x in (0, img.shape[1]) for y in (0, img.shape[0])]
        m = cv2.getPerspectiveTransform(np.float32(flat), np.float32(seen))
        cv2.warpPerspective(img, m, (W, H), dst=out, borderMode=cv2.BORDER_TRANSPARENT)
    cv2.rectangle(out, (20, 420), (220, 530), (30, 60, 30), -1)  # what always stays where it is on the screen
    cv2.rectangle(out, (560, 380), (800, 540), (40, 40, 45), -1)
    return np.clip(out * light, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("turn,tilt", [(0, 0), (4, 0), (-7, 2), (0, -3)])
def test_tells_how_far_it_is_turned(turn, tilt):
    fit = compare(scene(), scene(turn=turn, tilt=tilt))
    assert fit.sure and abs(fit.turn - turn) < 0.5 and abs(fit.tilt - tilt) < 0.5 and abs(fit.closer) < 0.04


@pytest.mark.parametrize("light", [1.0, 0.45])
def test_tells_how_much_closer_it_is(light):
    got = [compare(scene(), scene(forward=m, light=light)) for m in (-1.0, 0.0, 1.0, 2.0)]
    assert all(g.sure for g in got)
    assert got[0].closer < -0.02 < got[1].closer < 0.02 < got[2].closer < got[3].closer


def test_another_place_is_not_taken_for_this_one():
    other = cv2.resize(_wall(77, (900, 500)), (W, H))
    assert not compare(scene(), other).sure
    assert not compare(scene(), np.zeros((H, W, 3), np.uint8)).sure


@pytest.mark.parametrize("turn,tilt", [(0.2, 0), (2, 0), (-6, 0), (0, 1.5), (3, -1)])
def test_moved(turn, tilt):
    got = moved(scene(turn=1), scene(turn=1 + turn, tilt=tilt))
    assert got is not None and abs(got[0] - turn) < 0.1 + 0.05 * abs(turn) and abs(got[1] - tilt) < 0.25


def test_moved_does_not_guess():
    assert moved(scene(), cv2.resize(_wall(77, (900, 500)), (W, H))) is None
    assert moved(scene(), np.zeros((H, W, 3), np.uint8)) is None


def give_back(forward: float, turn: float, speed: float = 1.4) -> tuple[float, float, object]:
    """A pretended character: walks ``speed`` m a second, turns a little less than it is told to."""
    k, move = Keeper(scene()), None
    for _ in range(20):
        move = k.next(scene(forward, turn))
        if move.ready or move.refused:
            break
        turn += 0.85 * move.turn
        forward += speed * move.walk
    return forward, turn, move


@pytest.mark.parametrize("forward,turn,speed", [(0.0, 0.0, 1.4), (1.5, 0.0, 1.4), (3.0, -5.0, 1.4), (0.8, 3.0, 3.0), (-1.0, 0.0, 1.0)])
def test_gives_the_steps_back(forward, turn, speed):
    forward, turn, move = give_back(forward, turn, speed)
    assert move.ready and abs(forward) < 0.45 and abs(turn) < 1.3


def test_refuses_when_it_does_not_fit():
    assert Keeper(scene()).next(scene(forward=9.5)).refused or not compare(scene(), scene(forward=9.5)).sure
    *_, move = give_back(2.0, 0.0, speed=0.0)
    assert move.refused == "walking does not change anything"
    k, dark = Keeper(scene()), np.zeros((H, W, 3), np.uint8)
    moves = [k.next(dark) for _ in range(3)]
    assert not moves[0].refused and moves[2].refused and not any(m.ready or m.walk or m.turn for m in moves)
    assert k.fit == Fit(False)
