"""The whole hunt as steps (hunt_steps.py) in the pretended world of tools/hunt_world.py."""

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

import hunt_world as world  # noqa: E402
import hunting  # noqa: E402
from hunt_steps import LOAD, Hunt, See  # noqa: E402

SMALL, LARGE = hunting.find("Marsh Rabbit"), hunting.find("American Crocodile")


def names(h):
    return [n for _, n in h.log]


def test_a_large_animal_gets_a_picture():
    h, w = world.one(1, "none", large=True)
    assert h.good and names(h)[-3:] == ["check", "go to the body", "photo"] and w.shots == 1 and "picture" in h.report


def test_a_small_animal_is_carried_and_delivered():
    h, w = world.one(2, "none", large=False)
    assert h.good and names(h)[-6:] == ["go to the body", "pick up", "to the car", "stow", "drive back", "deliver"] and w.delivered


@pytest.mark.parametrize("trouble, says, load", (
    ("misses", "missed", True), ("ruined", "ruined", True), ("attack", "attacked", True), ("death", "died", True), ("police", "police", True),
    ("save fails", "could not be saved", False), ("no good shot", "none was fired", False), ("no animal", "too long", False)))
@pytest.mark.parametrize("large", [True, False])
def test_trouble_ends_the_hunt_and_says_what_to_do(trouble, says, load, large):
    for seed in range(4):
        h, w = world.one(100 + seed, trouble, large)
        assert not h.good and says in h.report and (LOAD in h.report) is load and not w.broken


def test_a_sign_that_never_comes_is_not_guessed():
    for trouble, large in (("no photo sign", True), ("no pick-up sign", False)):
        h, w = world.one(7, trouble, large)
        assert not h.good and "too long" in h.report and not w.broken and not w.sent and not w.carries


def test_animals_that_attack_are_avoided():
    h, w = world.one(3, "beast near", large=False)
    assert h.good and w.counts["fled"]


def test_never_with_the_car_into_the_swamp():
    for seed in range(6):
        h, w = world.one(seed, "cannot see the ground")
        assert "a car in the swamp" not in w.broken and w.car_at > 60


def test_what_must_never_happen():
    for seed in range(1000, 1300):
        h, w = world.one(seed)
        assert not w.broken, (seed, w.trouble, w.broken)
        assert h.over and w.shots <= 1


def at(name, animal=SMALL):
    h = Hunt(animal)
    h.step(0.0, See())
    h.name, h._since, h._shots = name, 0.0, 1
    return h


def test_cannot_tell_is_never_yes():
    for name in ("save", "check", "photo", "pick up", "stow", "deliver"):
        h = at(name, LARGE if name == "photo" else SMALL)
        d = h.step(1.0, See())
        assert not d.press and not d.hold and h.name == name


def test_a_button_is_not_pressed_again_at_once():
    h = at("photo", LARGE)
    presses = [t / 4 for t in range(60) if h.step(t / 4, See(asks_photo=True)).press]
    assert presses and all(b - a > h.AGAIN for a, b in zip(presses, presses[1:]))


def test_triangle_is_held_even_when_its_sign_goes_away():
    h = at("pick up")
    assert h.step(1.0, See(asks_pick_up=True)).hold == "triangle" and h.step(1.5, See(asks_pick_up=None)).hold == "triangle"
    assert not h.step(1.0 + h.HOLD_S + 0.5, See(asks_pick_up=True)).hold  # let go before trying again


def test_unknown_what_to_do_with_the_body():
    h = Hunt(hunting.find("Piebald Whitetail Buck"))
    assert h.over and "not known" in h.report and LOAD not in h.report
