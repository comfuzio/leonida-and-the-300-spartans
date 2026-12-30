"""The figures of the zombie, cops-and-robbers and saloon ranges (range_figures.py), drawn here by hand from their description.
How the reader does with real pictures was measured with private ones and is in docs/shooting-range.md."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

import range_figures  # noqa: E402
from range_drawings import EDGE, H, K, W, alien, pen, police, robber, robot, zombie, with_sky as scene, paste  # noqa: E402
from range_figures import (  # noqa: E402
    LOOK, TALL, Follower, _covers, _drawn_officer, _drawn_shirt, _grey, _halved, _tops, cops_and_robbers, officer, officers,
    robbers, robots, shirt, zombies,
)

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


def test_a_robber_at_the_limit_stays_sure_at_his_place_only(monkeypatch):
    """Far robbers lie right at the limit: every small shift of the picture changed "sure", and the shot never came."""
    follower, f = Follower(), robber(scene(1), 300, 230, 8)
    assert targets(follower.look(f, 0.0))
    monkeypatch.setattr(range_figures, "SURE", 1.1)  # from now on nobody fits well enough by himself
    assert not targets(Follower().look(f, 0.0))
    for t in (0.1, 0.2, 0.7, 1.3):  # looks around him, and looks at everything
        assert targets(follower.look(f, t))
    assert not targets(follower.look(robber(scene(1), 330, 230, 8), 1.4))  # somebody else, or somewhere else
    assert not targets(follower.look(f, 1.5))


def test_a_robber_who_stays_sure_loses_it_beside_an_officer(monkeypatch):
    follower = Follower()
    assert targets(follower.look(robber(scene(1), 300, 230, 8), 0.0))
    monkeypatch.setattr(range_figures, "SURE", 1.1)
    for t in (0.1, 0.7):
        assert not targets(follower.look(robber(police(scene(1), 325, 230, 8), 300, 230, 8), t))


@pytest.mark.parametrize("side", ["left", "right"])
def test_an_officer_with_one_side_hidden_is_still_a_friend(side):
    f = police(scene(1), 420, 230, 7)
    f[:, slice(0, 411) if side == "left" else slice(429, W)] = (90, 100, 105)
    found = [o for o in officers(f) if abs(o.x - 420) < 5 and abs(o.y - 230) < 5]
    assert found
    tall = found[0].size / 0.13
    assert range_figures._is_officer(_grey(f), found[0].x, found[0].y, tall, 0.59, 0.5)  # the free side is enough by itself


def in_front(seed, dx, size=7, ratio=1.0, noisy=0.7):
    """A robber with raised hands, as in the game, before an officer whose head is so many halves of a head to the side."""
    f = police(scene(seed, (95, 112, 125)), round(420 + dx * size), 232, size * ratio)
    return cv2.GaussianBlur(robber(f, 420, 230, size, hands=True), (0, 0), noisy)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("dx, ratio", [(d * side, r) for d, r in ((1.5, 1.2), (2, 1.0), (2.5, 1.0), (3, 1.0)) for side in (-1, 1)])
def test_an_officer_right_behind_a_robber_holds_the_shot_back(seed, dx, ratio):
    found = cops_and_robbers(in_front(seed, dx, ratio=ratio))
    assert [o for o in found if o.foe] and not targets(found)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("size", [5, 7, 9])
def test_a_robber_alone_keeps_the_shot(seed, size):
    f = cv2.GaussianBlur(robber(scene(seed, (95, 112, 125)), 420, 230, size, hands=True), (0, 0), 0.7)
    assert targets(cops_and_robbers(f))


def test_a_line_alone_is_no_officer():
    """Behind a line of an officer there is dark cloth. The same line around something bright is a hill or a wall."""
    f = scene(1, (95, 112, 125))
    dark = robber(police(f.copy(), 436, 232, 8), 420, 230, 8, hands=True)
    light = robber(police(f.copy(), 436, 232, 8, cloth=(150, 160, 165)), 420, 230, 8, hands=True)
    one = range_figures.Figure(420, 230, 8, 0.9, True)
    assert range_figures._looks_out(_grey(dark), one) and not range_figures._looks_out(_grey(light), one)


def test_a_doubt_lasts_half_a_second_and_turns_with_the_view(monkeypatch):
    follower, f = Follower(), robber(scene(1), 300, 230, 8)
    hidden = [range_figures.Figure(308, 232, 8, 0.7, False, foe=False, hidden=True)]
    monkeypatch.setattr(range_figures, "_half_hidden", lambda *_: [])
    monkeypatch.setattr(range_figures, "_looks_out", lambda *_: hidden)
    assert not targets(follower.look(f, 1.0))
    monkeypatch.setattr(range_figures, "_looks_out", lambda *_: [])
    assert not targets(follower.look(f, 1.2))
    assert not targets(follower.look(robber(scene(1), 400, 230, 8), 1.4, turned=(100.0, 0.0)))
    assert targets(follower.look(robber(scene(1), 400, 230, 8), 1.6)) and not follower.behind


def test_an_old_doubt_does_not_hold_back_somebody_elsewhere(monkeypatch):
    follower = Follower()
    follower.behind = [(range_figures.Figure(308, 232, 8, 0.7, False, foe=False, hidden=True), 1.0)]
    assert targets(follower.look(robber(scene(1), 700, 230, 8), 1.1))


def test_half_an_outline_and_a_poor_fit_are_no_officer():
    """Light walls with a dark window were taken for officers and held back shots."""
    empty = np.full((H, W), 90, np.float32)
    assert not range_figures._is_officer(empty, 420, 230, 54, 0.61, 0.58)
    assert range_figures._is_officer(empty, 420, 230, 54, 0.70, 0.58) and range_figures._is_officer(empty, 420, 230, 54, 0.59, 0.75)
    assert not range_figures._is_officer(empty, 420, 230, 54, 0.80, 0.42)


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


@pytest.mark.parametrize("turned", [(d, 0) for d in range(-900, 901, 75)] + [(0, d) for d in range(-600, 601, 75)])
@pytest.mark.parametrize("kind, draw, size", [("robbers", robber, 8), ("zombies", zombie, 10), ("robots", robot, 6), ("aliens", alien, 12)])
def test_who_turns_out_of_the_picture_is_looked_for_elsewhere(kind, draw, size, turned):
    """The part of the picture around him was empty, and that stopped everything."""
    follower, back = Follower(kind), scene(1, (95, 112, 125))
    assert targets_of(follower.look(draw(back.copy(), 500, 240, size), 0.0))
    follower.look(back, 0.05, turned=turned)


def test_an_unknown_kind_is_refused():
    with pytest.raises(KeyError):
        Follower("ducks")


def _slow(drawn, small):
    """The same numbers from OpenCV itself."""
    if drawn.whole:
        m = cv2.matchTemplate(small, shirt(LOOK), cv2.TM_CCOEFF_NORMED)
    else:
        pattern, mask = officer(TALL)
        m = cv2.matchTemplate(small, pattern, cv2.TM_CCOEFF_NORMED, mask=mask)
    return np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)


@pytest.mark.parametrize("draw, pair", [(robber, _drawn_shirt), (police, _drawn_officer)])
def test_the_quick_sums_are_those_of_opencv(draw, pair):
    drawn, _ = pair()
    small = cv2.resize(_grey(draw(scene(4), 500, 300, 9)), None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    quick, slow = drawn.everywhere(small), _slow(drawn, small)
    assert np.abs(quick - slow)[quick != 0].max() < 0.002
    assert quick.max() == pytest.approx(slow.max(), abs=0.002)
    v, u = np.unravel_index(quick.argmax(), quick.shape)
    for away in (-3, 0, 3):  # a first look may be a little off
        (fit, left, top), = drawn.around(small, np.array([v + away]), np.array([u - away]), 0.45)
        assert (left, top) == (u, v) and fit == pytest.approx(quick[v, u], abs=0.002)


@pytest.mark.parametrize("draw, pair, least, margin", [(robber, _drawn_shirt, 0.45, 0.09), (police, _drawn_officer, 0.58, 0.04)])
@pytest.mark.parametrize("size", [6, 9, 14])
def test_the_first_look_misses_nothing(draw, pair, least, margin, size):
    drawn, less = pair()
    grey = _grey(draw(scene(4), 500, 300, size))
    seen = 0
    for k in (0.9, 0.7, 0.55, 0.42, 0.33, 0.25):
        small = cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        full = drawn.everywhere(small)
        found = _tops(_halved(grey), k, drawn, less, least, margin)
        if full.max() >= least + 0.01:
            seen += 1
            v, u = np.unravel_index(full.argmax(), full.shape)
            assert any(abs(a - u) <= 1 and abs(b - v) <= 1 for _, a, b in found), k
    assert seen


def test_a_dark_uniform_counts_but_a_flat_area_does_not():
    drawn, _ = _drawn_officer()
    pattern, mask = officer(TALL)
    small = np.full((60, 60), 40, np.float32)
    small[20:20 + pattern.shape[0], 20:20 + pattern.shape[1]] += (pattern - 60) * mask * 0.02
    at = np.array([20]), np.array([20])
    assert not drawn.around(small, *at, 0.58)
    small[20:20 + pattern.shape[0], 20:20 + pattern.shape[1]][mask == 0] = 90  # something light beside them: no longer flat
    assert drawn.around(small, *at, 0.58)


def test_at_the_edge_of_the_picture_no_place_reaches_beyond_it():
    drawn, _ = _drawn_shirt()
    small = np.zeros((drawn.size[0] + 2, drawn.size[1] + 1), np.float32)
    small[2:, 1:] = shirt(LOOK)
    places = drawn.around(small, np.array([0, 2, 50]), np.array([0, 1, 50]), 0.45)
    assert [(u, v) for _, u, v in places] == [(1, 2)]


def test_a_grey_picture_gives_the_same_as_the_coloured_one():
    f = robber(scene(4), 500, 300, 9)
    assert cops_and_robbers(f) == cops_and_robbers(_grey(f)) != []
