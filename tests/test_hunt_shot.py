"""One bullet or none (hunt_shot.py), in the pretended world of tools/hunt_sim.py."""

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

import hunt_sim as sim  # noqa: E402
from hunt_shot import OneShot, Spot, Thing  # noqa: E402

QUIET = Spot(0.0, 0.0, 0.8, True)


def still(spot=QUIET, others=(), seconds=22.0, learnt=True, **kw):
    """A view that nothing moves and a stick that is known: what is left is the decision."""
    s, out = OneShot(**kw), []
    s.start(0.0)
    s.stick.learnt = learnt
    s.stick.learn = lambda: False
    s.stick.rate = lambda *a, **k: 0.0
    for i in range(int(seconds * 15)):
        t = i / 15
        out.append(s.update(t, spot(t) if callable(spot) else [spot], others(t) if callable(others) else others, True, (0.0, 0.0)))
    return out


def fired(acts):
    return sum(a.fire for a in acts)


def test_one_shot_and_never_a_second():
    acts = still(seconds=60)
    assert fired(acts) == 1 and acts[-1].state == "fired" and not acts[-1].scope
    after = acts[[a.fire for a in acts].index(True) + 1:]
    assert after and all((a.turn, a.tilt, a.focus) == (0, 0, False) for a in after)


def test_not_sure_is_no_shot():
    acts = still(Spot(0, 0, 0.8, False))
    assert not fired(acts) and acts[-1].state == "let go"


@pytest.mark.parametrize("thing", [Thing(0, 0, 0.5, 1), Thing(2.5, 0, 0.6, 1), Thing(-1, -2.5, 0.4, 0.6)])
def test_nobody_in_or_near_the_line(thing):
    acts = still(others=[thing])
    assert not fired(acts) and "line" in acts[-1].why


def test_somebody_far_beside_does_not_matter():
    assert fired(still(others=[Thing(9, 0, 0.5, 1)])) == 1


def test_who_was_just_there_may_still_be_there():
    gone = 6.0
    acts = still(others=lambda t: [Thing(0, 0, 0.5, 1)] if t < gone else [])
    assert fired(acts) == 1 and [a.fire for a in acts].index(True) / 15 > gone + 1.5


def test_without_a_look_around_nobody_shoots():
    acts = still(others=None)
    assert not fired(acts) and "nobody looked" in acts[-1].why


def test_too_far_running_or_an_unknown_stick():
    assert not fired(still(Spot(0, 0, 0.15, True)))
    assert not fired(still(lambda t: [Spot(5 * t - 30, 0, 0.8, True)]))
    assert not fired(still(learnt=False))


def test_an_unsteady_spot_waits_until_it_is_steady():
    acts = still(lambda t: [Spot(0.9 * (-1) ** int(t * 5) * (t < 9), 0, 0.8, True)])
    assert fired(acts) == 1 and [a.fire for a in acts].index(True) / 15 > 9


@pytest.fixture(scope="module")
def hunts():
    return [sim.hunt(20000 + i) for i in range(40)]


def test_better_none_than_a_bad_one(hunts):
    n = [h.result for h in hunts]
    assert n.count("destroyed") <= 1 and n.count("clean") >= 14


def test_nobody_was_ever_in_the_line(hunts):
    assert not any(h.in_line for h in hunts)
    assert not any(sim.hunt(21000 + i, passers=True).in_line for i in range(15))


def test_far_animals_are_left_alone():
    assert all(sim.hunt(22000 + i, far=True).result == "let go" for i in range(5))


def test_the_simple_way_is_worse():
    got = [sim.hunt(20000 + i, sim.Simple) for i in range(40)]
    assert any(g.result == "destroyed" for g in got) and any(g.in_line for g in got)
