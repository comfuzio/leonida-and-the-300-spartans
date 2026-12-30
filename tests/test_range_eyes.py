"""The target reader of the shooting range (range_eyes.py), with pictures drawn by tools/range_light.py. The real targets were
not there to test with."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import range_light as drawn  # noqa: E402
from range_eyes import W, find, look  # noqa: E402
from range_plan import Marksman  # noqa: E402

LIGHTS = tuple(drawn.LIGHT)


@pytest.mark.parametrize("light", LIGHTS)
def test_from_noon_to_night(light):
    r = drawn.score(find, light, 6, first=200)
    assert r["found"] >= 0.9 * r["targets"] and r["people"] == r["other"] == 0


def test_fixed_colours_only_work_by_day():
    assert drawn.score(drawn.by_colour, "noon", 6)["found"] >= 10 and drawn.score(drawn.by_colour, "night", 6)["found"] == 0


def test_nothing_is_certain_in_a_picture_without_targets():
    for i in range(6):
        rng = np.random.default_rng(300 + i)
        f, _, _ = drawn.scene(rng, targets=0, people=5)
        assert not [s for s in find(drawn.lit(f, LIGHTS[i], rng)) if s.sure]
    assert find(np.zeros((576, W, 3), np.uint8)) == [] and not [s for s in find(np.random.default_rng(1).integers(0, 255, (576, W, 3), np.uint8)) if s.sure]


def one(x=512, y=300, size=26.0, extra=lambda f: None):
    f = np.full((576, W, 3), (120, 135, 125), np.uint8)
    grey, mask, (cx, cy) = drawn.figure(size)
    a = mask[..., None] / 255.0
    light = np.clip((grey.astype(float) - 60) / 170, 0, 1)[..., None]
    part = f[y - cy:y - cy + mask.shape[0], x - cx:x - cx + mask.shape[1]]
    part[:] = np.rint(part * (1 - a) + (np.array(drawn.BOARD) * (1 - light) + np.array(drawn.RING) * light) * a)
    extra(f)
    return f


def test_where_it_is_and_how_big():
    (s,) = look(one())
    assert s.foe and abs(s.x) < 0.15 and abs(s.y + 0.65) < 0.2 and s.size == pytest.approx(1.41, rel=0.12) and s.head == pytest.approx(1.6 * s.size)
    (big,) = look(cv2.resize(one(), (1920, 1080), interpolation=cv2.INTER_CUBIC))
    assert big.foe and big.size == pytest.approx(s.size, rel=0.1)


@pytest.mark.parametrize("cover", ((495, 284, 512, 330), (490, 240, 536, 272)))
def test_a_covered_target_is_not_certain(cover):
    """Somebody may stand in front of it."""
    x0, y0, x1, y1 = cover
    assert not [s for s in look(one(extra=lambda f: f[y0:y1, x0:x1].fill(150))) if s.foe]


def test_people_are_never_targets_and_a_board_is_not_a_person():
    box = 480 / W, 240 / 576, 544 / W, 350 / 576
    assert [s.foe for s in look(one(), [box])] == [True]  # the car recognition took the board for somebody
    seen = look(one(), [(570 / W, 230 / 576, 610 / W, 350 / 576)])
    assert sorted(str(s.foe) for s in seen) == ["False", "True"]


@pytest.mark.parametrize("light", ("noon", "night", "slow motion"))
@pytest.mark.parametrize("person", (False, True))
def test_together_with_the_shooter(light, person):
    """The same picture again and again: it shoots at the board, but not with somebody beside it."""
    rng = np.random.default_rng(7)
    seen = look(drawn.lit(one(), light, rng), [(545 / W, 230 / 576, 585 / W, 350 / 576)] if person else [])
    me = next(s for s in seen if s.foe)
    centred = [type(s)(s.x - me.x, s.y - me.y, s.size, s.foe, s.head) for s in seen]
    m = Marksman(learn=False)
    m.start()
    assert any(m.update(i / 30, centred).fire for i in range(40)) is not person
