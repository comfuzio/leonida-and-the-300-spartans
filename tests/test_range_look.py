"""The readers and the aiming loop together (range_look.py), in the drawn range of tools/range_world.py. No game picture, no controller."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

import range_world as world  # noqa: E402
from range_hud import Hud  # noqa: E402
from range_look import Look  # noqa: E402
from range_sim import Person  # noqa: E402
from shooting_range import Score  # noqa: E402


def person(kind, x=0.0, y=0.0, foe=True):
    return Person(x, y, world.HEADS[kind] * math.degrees(1 / world.F) * world.BODY[kind][1], foe, 0.0, 0.0, 9.0)


@pytest.fixture(scope="module")
def worlds():
    return {k: world.World(k, 1) for k in world.DRAW}


@pytest.mark.parametrize("kind", list(world.DRAW))
@pytest.mark.parametrize("yaw, pitch", [(0.0, 0.0), (3.0, 1.0), (-9.0, -2.0)])
def test_everybody_is_where_the_reader_says(worlds, kind, yaw, pitch):
    w, p = worlds[kind], person(kind)
    got = Look(kind).look(w.picture(yaw, pitch, [(p, 0.0, 0.0)], Score(), 50.0), 0.0)
    foes = [s for s in got.seen if s.foe]
    assert len(foes) == 1
    s = foes[0]
    assert abs(s.x + yaw) < 0.25 and abs(s.y + pitch) < 0.4
    assert w.on(p, s.x + yaw, s.y + pitch) == "body" and w.on(p, s.x + yaw, s.y + pitch + s.head) == "head"
    assert got.points == 0 and got.on_range


def test_the_turning_and_the_points_are_read(worlds):
    look, w, score = Look("zombies"), worlds["zombies"], Score()
    assert look.look(w.picture(0, 0, [], score, 50.0), 0.0).moved is None
    score.hit(True)
    got = look.look(w.picture(1.5, -0.5, [], score, 49.9), 0.07)
    assert got.moved == pytest.approx((1.5, -0.5), abs=0.06) and got.points == 100


def test_an_officer_is_a_friend(worlds):
    there = [(person("robbers"), 0.0, 0.0), (person("robbers", foe=False), -5.0, 0.0)]
    seen = Look("robbers").look(worlds["robbers"].picture(-2, 0, there, Score(), 50.0), 0.0).seen
    assert [s for s in seen if s.foe] and not [s for s in seen if s.foe and s.x < 0]
    assert any(s.foe is False and abs(s.x + 3.0) < 0.6 for s in seen)


def test_a_wrong_reading_is_not_believed_until_it_stays():
    look = Look("aliens")
    assert look._believed(Hud(500, 40.0, 2), 0.0).points == 500
    assert look._believed(Hud(100, 39.9, 2), 0.1) is None
    assert look._believed(Hud(525, 39.8, 2), 0.2).points == 525
    got = [look._believed(Hud(75, 39.0 - 0.1 * i, 1), 1.0 + 0.1 * i) for i in range(4)]
    assert got[:3] == [None] * 3 and got[3].points == 75


def test_without_the_display_it_is_not_a_range():
    look, black = Look("robots"), np.zeros((576, 1024, 3), np.uint8)
    assert look.look(black, 10.0).on_range and look.look(black, 14.0).on_range
    assert not look.look(black, 15.5).on_range


def test_it_shoots_what_it_sees():
    played, (took, wrong), _ = world.one(("zombies", 1, False, True, 11.0))
    assert played.score.hits >= 5 and played.score.misses <= 2 and played.friends_hit == 0
    assert wrong["nobody there"] == 0 and wrong["right"] > 0.8 * wrong["could be seen"] and len(took) > 100


def test_no_figure_no_shot():
    d, w = world.hard.day(3), world.World("robbers", 3)
    officers = [[Person(4.0 * i, 0.0, person("robbers").size, False, 0.0, 0.0, 6.0)] for i in range(3)]
    foes_book = world.hard.Book([])
    p = world.hard.play(world.Sharpshooter(foes_book), officers, d, 3, world=w, clock=10.0)
    assert not p.diary.shots and p.friends_hit == 0


@pytest.mark.parametrize("dx, dy", [(-1.05, -0.55), (-0.9, -0.3), (1.05, -0.3), (0.9, -0.55), (-1.0, 0.0), (1.0, 0.5)])
def test_a_robber_with_an_officer_behind_the_chest_is_not_shot(worlds, dx, dy):
    """The head of the robber may be free: one aims at the chest first."""
    there = [(person("robbers"), 0.0, 0.0), (person("robbers", foe=False), dx, dy)]
    seen = Look("robbers").look(worlds["robbers"].picture(0, 0.3, there, Score(), 50.0), 0.0).seen
    assert not [s for s in seen if s.foe] and [s for s in seen if s.foe is False]


def test_a_shot_counts_where_the_drawn_figure_is():
    robber, officer = person("robbers"), person("robbers", foe=False)
    w = world.World("robbers", 2)
    assert w.on(robber, 0.0, 0.0) == "body" == w.on(officer, 0.3, 0.0) and w.on(robber, 3.0, 0.0) is None
