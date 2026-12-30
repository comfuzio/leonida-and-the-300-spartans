"""The figures of the zombie, cops-and-robbers and saloon ranges (range_figures.py), drawn here by hand from their description.
How the reader does with real pictures was measured with private ones and is in docs/shooting-range.md."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from range_figures import Follower, _covers, cops_and_robbers, officers, robbers, robots, zombies  # noqa: E402
from test_range_targets import H, K, W, alien  # noqa: E402
from test_range_targets import scene as ground  # noqa: E402

EDGE = (215, 220, 222)


def scene(seed=0, back=(70, 110, 140)):
    f = ground(seed, back)
    f[60:110] = (235, 225, 215)  # sky: the reader measures colours against the brightest parts
    return f


def paste(f, draw, x, y, size):
    a = int(8.5 * size)
    page = cv2.resize(f[y - a:y + a, x - a:x + a], None, fx=K, fy=K, interpolation=cv2.INTER_NEAREST)
    draw(page, np.array([a * K, a * K]), size * K)
    f[y - a:y + a, x - a:x + a] = cv2.resize(page, (2 * a, 2 * a), interpolation=cv2.INTER_AREA)
    return f


def pen(p, c, s):
    """Helpers that draw in units of half a head's width, from the middle of the head."""
    def pt(dx, dy):
        return tuple(int(v) for v in np.round(c + np.array([dx, dy]) * s))

    def shape(points, colour, grow=0.0):
        m = np.zeros(p.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array([pt(*q) for q in points], np.int32)], 255)
        if grow:
            r = max(1, int(grow * s))
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        p[m > 0] = colour

    def disc(x, y, a, b, colour):
        cv2.ellipse(p, pt(x, y), (int(a * s), int(b * s)), 0, 0, 360, colour, -1)
    return shape, disc


def zombie(f, x, y, size, skin=(110, 215, 210), edge=EDGE, hat=(45, 75, 70)):
    body = [(-1.4, 1.4), (1.4, 1.4), (2.1, 2.6), (1.6, 4.8), (-1.6, 4.8), (-2.1, 2.6)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(body, edge, 0.28)
        disc(0, -0.2, 1.2, 1.45, edge)
        shape(body, (50, 80, 75))
        disc(0, -0.2, 0.95, 1.2, hat)
        disc(0, 0.1, 0.72, 0.85, skin)
        for side in (-1, 1):
            disc(side * 1.7, 3.2, 0.42, 0.9, skin)
    return paste(f, draw, x, y, size)


def robber(f, x, y, size, light=(200, 205, 205), dark=(30, 28, 28), edge=EDGE):
    """The striped shirt starts 1.3 heads below the middle of the head."""
    body = [(-1.45, 1.9), (1.45, 1.9), (1.45, 7.4), (-1.45, 7.4)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(body, edge, 0.25)
        disc(0, 0, 1.15, 1.35, edge)
        shape(body, dark)
        shape([(-1.7, 0.9), (1.7, 0.9), (1.7, 2.2), (-1.7, 2.2)], dark)  # shoulders and arms, without a line across
        disc(0, 0, 0.9, 1.1, dark)
        disc(0, 0, 0.6, 0.25, (90, 130, 180))
        for i in range(5):
            top = 2.25 + i * 1.0
            shape([(-1.45, top + 0.1), (0, top), (1.45, top + 0.1), (1.45, top + 0.6), (0, top + 0.5), (-1.45, top + 0.6)], light)
    return paste(f, draw, x, y, size * 1.0)


def police(f, x, y, size, edge=(165, 175, 180), cloth=(42, 38, 38)):
    body = [(-0.8, 1.1), (0.8, 1.1), (2.0, 1.6), (2.7, 2.9), (3.1, 4.5), (2.1, 5.9), (2.0, 7.2), (-2.0, 7.2), (-2.1, 5.9), (-3.1, 4.5), (-2.7, 2.9), (-2.0, 1.6)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(body, edge, 0.2)
        disc(0, 0, 1.15, 1.2, edge)
        shape(body, cloth)
        disc(0, 0, 0.9, 0.95, cloth)
        disc(0, 0.5, 0.6, 0.5, (95, 120, 165))
        for side in (-1, 1):
            disc(side * 1.1, 6.1, 0.48, 0.48, (100, 135, 185))
    return paste(f, draw, x, y, size)


def robot(f, x, y, size, jacket=(110, 75, 50), scarf=(25, 28, 105)):
    coat = [(-1.6, 1.8), (1.6, 1.8), (3.0, 3.2), (3.0, 5.0), (-3.0, 5.0), (-3.0, 3.2)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(coat, EDGE, 0.12)
        shape(coat, jacket)
        disc(0, -0.8, 2.0, 0.4, (40, 60, 85))
        disc(0, 0, 0.9, 1.0, (135, 130, 120))
        disc(0, 1.65, 0.85, 0.75, scarf)
    return paste(f, draw, x, y, size)


def near(found, x, y, size):
    return [o for o in found if o.sure and np.hypot(o.x - x, o.y - y) <= max(2.5, 0.75 * size)]


ALL = [(zombies, zombie, 10), (cops_and_robbers, robber, 8), (robots, robot, 6)]


@pytest.mark.parametrize("read, draw, size", ALL)
@pytest.mark.parametrize("k", (0.8, 1.0, 1.4))
def test_every_figure_is_found_by_its_head_and_nothing_else(read, draw, size, k):
    f = draw(scene(1), 420, 230, size * k)
    found = [o for o in read(f) if o.sure and o.foe]
    assert len(found) == 1 and near(found, 420, 230, size * k), found


@pytest.mark.parametrize("read, draw, size", ALL)
def test_two_figures_side_by_side(read, draw, size):
    f = draw(draw(scene(2), 330, 220, size), 560, 250, size * 1.1)
    found = read(f)
    assert near(found, 330, 220, size) and near(found, 560, 250, size)


@pytest.mark.parametrize("read, draw, size", ALL)
def test_a_large_picture_gives_the_same_places(read, draw, size):
    f = draw(scene(3), 420, 230, size)
    assert near(read(cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_CUBIC)), 420, 230, size)


@pytest.mark.parametrize("read", (zombies, cops_and_robbers, robots))
def test_nothing_is_found_in_an_empty_place(read):
    for seed in range(3):
        assert not [o for o in read(scene(seed)) if o.sure]
    assert not read(np.zeros((H, W, 3), np.uint8))


def test_green_leaves_without_a_light_line_are_no_zombie():
    f = zombie(scene(1), 420, 230, 10, edge=(60, 90, 85))
    assert not [o for o in zombies(f) if o.sure]


def test_no_zombie_is_sure_in_weak_light():
    f = (zombie(scene(1), 420, 230, 10) * 0.35).astype(np.uint8)
    assert not [o for o in zombies(f) if o.sure]


def test_boards_and_shutters_are_no_shirt():
    f = scene(1)
    for y in range(150, 330, 8):
        f[y:y + 4, 300:600] = (205, 205, 205)
        f[y + 4:y + 8, 300:600] = (40, 40, 40)
    assert not [o for o in robbers(f) if o.sure]


def test_an_officer_is_a_friend():
    f = police(scene(1), 420, 230, 7)
    found = near(officers(f), 420, 230, 7)
    assert found and not found[0].foe
    assert not [o for o in cops_and_robbers(f) if o.sure and o.foe]


def test_a_robber_right_beside_an_officer_is_never_sure_but_a_free_one_is():
    f = robber(police(scene(1), 420 + 24, 222, 7), 420, 230, 8)
    found = cops_and_robbers(f)
    assert [o for o in found if not o.foe]
    assert not [o for o in found if o.foe and o.sure]
    f = police(robber(scene(1), 420, 230, 8), 540, 230, 7)
    found = cops_and_robbers(f)
    assert near([o for o in found if o.foe], 420, 230, 8) and [o for o in found if not o.foe and o.sure]


def test_covers_the_body_and_one_head_around_it():
    friend = officers(police(scene(1), 420, 230, 7))[0]
    s = friend.size
    assert _covers(friend, friend.x, friend.y) and _covers(friend, friend.x + 3.5 * s, friend.y + 4 * s)
    assert not _covers(friend, friend.x + 6 * s, friend.y) and not _covers(friend, friend.x, friend.y - 4 * s)


def test_at_night_a_robot_turns_yellow_and_is_not_found():
    f = robot(scene(1), 420, 230, 6).astype(np.float32) * (0.25, 0.8, 1.1)
    assert not [o for o in robots(np.clip(f, 0, 255).astype(np.uint8)) if o.sure]


def test_a_red_thing_without_a_blue_jacket_is_no_robot():
    f = robot(scene(1), 420, 230, 6, jacket=(60, 90, 110))
    assert not robots(f)


def test_figures_under_the_display_do_not_count():
    f = zombie(scene(1), 935, 440, 10)
    assert not zombies(f)


# --------------------------------------------------------------------------- following in a live picture
def looks(follower, monkeypatch):
    """Counts the looks at the whole picture."""
    whole, real = [], follower.read
    monkeypatch.setattr(follower, "read", lambda f, *part: (None if part else whole.append(1)) or real(f, *part))
    return whole


def targets(found):
    return [o for o in found if o.foe and o.sure]


def test_a_sliding_robber_is_followed_without_looking_everywhere(monkeypatch):
    follower, back = Follower(), scene(1)
    whole = looks(follower, monkeypatch)
    for i in range(9):  # 600 points a second at 20 pictures a second
        x = 300 + 30 * i
        found = targets(follower.look(robber(back.copy(), x, 230, 8), i * 0.05))
        assert len(found) == 1 and near(found, x, 230, 8)
    assert len(whole) == 1


def test_everything_is_looked_at_again_twice_a_second(monkeypatch):
    follower, f = Follower(), robber(scene(1), 300, 230, 8)
    whole = looks(follower, monkeypatch)
    follower.look(f, 0.0)
    g = robber(f.copy(), 700, 230, 8)
    assert len(targets(follower.look(g, 0.1))) == 1  # the new one is not known yet
    assert len(targets(follower.look(g, 0.6))) == 2 and len(whole) == 2


def test_a_robber_who_is_gone_or_jumped_away_is_searched_everywhere_at_once():
    follower, back = Follower(), scene(1)
    follower.look(robber(back.copy(), 300, 230, 8), 0.0)
    assert near(follower.look(robber(back.copy(), 700, 230, 8), 0.05), 700, 230, 8)
    assert not targets(follower.look(back, 0.1))


def test_a_known_turn_of_the_view_helps_to_find_him(monkeypatch):
    follower, back = Follower(), scene(1)
    whole = looks(follower, monkeypatch)
    follower.look(robber(back.copy(), 300, 230, 8), 0.0)
    assert near(follower.look(robber(back.copy(), 450, 230, 8), 0.05, turned=(150.0, 0.0)), 450, 230, 8)
    assert len(whole) == 1


@pytest.mark.parametrize("dx", (14, 18, 22, 26, -14, -18, -22, -26))
@pytest.mark.parametrize("x", (420, 423, 425))  # the part that is searched is cut in another place
def test_an_officer_who_steps_beside_a_followed_robber_holds_the_shot_back(dx, x):
    follower, back = Follower(), scene(1)
    assert targets(follower.look(robber(back.copy(), x, 230, 8), 0.0))
    found = follower.look(robber(police(back.copy(), x + dx, 222, 7), x, 230, 8), 0.05)
    assert not targets(found) and [o for o in found if not o.foe]


def test_a_clock_that_goes_back_looks_at_everything(monkeypatch):
    follower, f = Follower(), robber(scene(1), 300, 230, 8)
    whole = looks(follower, monkeypatch)
    follower.look(f, 5.0)
    follower.look(f, 1.0)
    assert len(whole) == 2


KINDS = [("zombies", zombie, 10), ("robots", robot, 6), ("aliens", alien, 16)]


@pytest.mark.parametrize("kind, draw, size", KINDS)
def test_the_other_figures_are_followed_the_same_way(kind, draw, size, monkeypatch):
    follower, back = Follower(kind), scene(1, (95, 112, 125))  # greyer sand: the scarf must not run into it
    whole = looks(follower, monkeypatch)
    for i in range(9):  # 600 points a second at 20 pictures a second
        x = 300 + 30 * i
        found = targets_of(follower.look(draw(back.copy(), x, 230, size), i * 0.05))
        assert len(found) == 1 and abs(found[0].x - x) < 3
    assert len(whole) == 1
    g = draw(draw(back.copy(), 540, 230, size), 760, 230, size)
    assert len(targets_of(follower.look(g, 0.6))) == 2 and len(whole) == 2
    assert not targets_of(follower.look(back, 0.65)) and len(whole) == 3


def targets_of(found):
    return [o for o in found if o.sure and getattr(o, "foe", True)]


@pytest.mark.parametrize("read, draw, size", [(zombies, zombie, 10), (robots, robot, 6)])
def test_a_small_part_gives_the_same_place_as_the_whole_picture(read, draw, size):
    f = draw(scene(1), 420, 230, size)
    a, b = targets_of(read(f)), targets_of(read(f, (370, 190, 470, 290)))
    assert len(a) == len(b) == 1 and abs(a[0].x - b[0].x) < 0.6 and abs(a[0].y - b[0].y) < 0.6
    assert not read(f, (0, 60, 300, 200)) and not read(f, (5000, 60, 5100, 200))


def test_an_unknown_kind_is_refused():
    with pytest.raises(KeyError):
        Follower("ducks")
