"""The compact version of tools/bad_pictures.py: what was repaired stays repaired, and nothing is made up."""

import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "tools"))
import bad_pictures as bad  # noqa: E402
from autodrive import cinematic  # noqa: E402
from capture import middle_16_9, width_16_9  # noqa: E402
from vision_gps import CompassTracker, GpsTracker, _washed_out  # noqa: E402

MINIMAP, COMPASS = bad.GAME.vision()


def shares(size, how, *tests):
    """{reader: (right, unknown, wrong)} as parts of 1"""
    s = bad.run((size,), (how,), tests)
    return {name: tuple(np.array(n) / sum(n)) for (name, *_), n in s.cells.items()}


@pytest.mark.parametrize("size", ("720p", "4K"))
def test_a_washed_out_picture_is_read(size):
    got = shares(size, "washed-out", bad.driving, bad.cinema)
    assert not any(wrong for *_, wrong in got.values()), got
    assert got["Route, map turns"][0] == got["Black bars"][0] == 1
    assert got["Compass"][0] > 0.55 and got["Arrow, map turns"][0] == 1  # 0.3 and never before


@pytest.mark.parametrize("how", ("clean", "rain", "dark"))
def test_a_map_that_stays_north_up(how):
    """The arrow points sideways or down. Unread, it counted as pointing up, and the car turned the wrong way."""
    got = shares("720p", how, bad.driving)
    assert got["Route, map fixed"][2] == 0 and got["Arrow, map fixed"][0] == 1


@pytest.mark.parametrize("size", ("1080p 21:9", "4K 21:9"))
def test_ultrawide(size):
    got = shares(size, "clean", bad.driving, bad.riding, bad.fighting)
    assert not any(wrong for *_, wrong in got.values()), got
    for name in ("Compass", "Wheelie: marker", "Struggle prompt", "Police bar"):
        assert got[name][0] == 1, name
    assert got["Route, map turns"][0] > 0.8


def test_ultrawide_without_an_arrow_is_not_guessed():
    """A HUD in another place than expected: no route and no destination, not a wrong one."""
    c = bad.Canvas(bad.SIZES["1080p 21:9"], "clean", 0)
    x0, y0, x1, y1 = (v * s for v, s in zip(MINIMAP.roi, (c.wide, 576) * 2))
    c.line([(x0, y0 + 40), (x1, y1 - 20)], bad.TEAL, 5)
    c.drop(c.wide / 2 + 50, 33)
    img = c.done()
    assert not GpsTracker(MINIMAP).analyze(img).found and not CompassTracker(COMPASS).analyze(img).found


def test_a_game_somebody_else_described_is_read_as_before():
    img = np.full((429, 1024, 3), 60, np.uint8)
    cv2.circle(img, (590, 25), 4, bad.TEAL, -1)
    r = CompassTracker(replace(COMPASS, drop_pin=False)).analyze(img)  # its bar has no arrow like GTA VI's
    assert r.found and r.error == pytest.approx(78 / (0.15 * 1024), abs=0.03)


def test_the_middle_of_an_ultrawide_picture():
    for (h, w), want in (((576, 1024), 1024), ((640, 1024), 1024), ((429, 1024), 763), ((560, 1024), 1024)):
        img = np.zeros((h, w, 3), np.uint8)
        assert width_16_9(img) == want == middle_16_9(img).shape[1]


def test_grey_is_only_a_black_bar_when_nothing_is_darker():
    c = bad.Canvas((1280, 720), "clean", 0)
    c.box(0, 0, 1024, 32, 0)
    c.box(0, 544, 1024, 576, 0)
    pale = bad.whole(c.img, "washed-out")
    assert cinematic(pale)
    shadow = pale.copy()
    shadow[300:420, 300:700] = 8  # real black: then grey is not what black became
    assert not cinematic(shadow)
    dusk = pale.copy()
    dusk[:40] = np.linspace(40, 62, 1280, dtype=np.uint8)[None, :, None]  # a dim sky is not even
    assert not cinematic(dusk)
    assert not cinematic(np.full((720, 1280, 3), 45, np.uint8))  # a washed-out loading screen


def test_a_normal_picture_is_left_alone():
    c = bad.Canvas((1280, 720), "clean", 0)
    bad.minimap(c, 0, route=0)
    chart = cv2.cvtColor(c.done(), cv2.COLOR_BGR2GRAY)[440:556, 20:238]
    assert _washed_out(chart) is None
    assert _washed_out(np.uint8(60 + chart * 0.76)) is None  # raised shadows, but white is white: fog
