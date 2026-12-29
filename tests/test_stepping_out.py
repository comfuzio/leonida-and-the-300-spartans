"""Braking for people who walk into the way of the car, and not for the others beside the road."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "sim"))

import drive as sim  # noqa: E402
from looming import Turning  # noqa: E402
from test_traffic import OWN, seen  # noqa: E402
from traffic import FOCAL, Traffic  # noqa: E402
from world import bend  # noqa: E402


def approach(side, walks, speed=14.0, gap=35.0, seconds=1.0, turn=0.0, heading=True, seed=1):
    """A second of driving towards one person; ``walks``: m/s to the right, ``turn``: radians/s of the camera."""
    rng, t = np.random.default_rng(seed), Traffic()
    for i in range(round(seconds / 0.05)):
        s, angle = i * 0.05, turn * i * 0.05
        far, x = gap - speed * s, side + walks * s
        ahead = far + 2.5  # from the middle of the car, round which the camera turns
        x, ahead = x * np.cos(angle) - ahead * np.sin(angle), ahead * np.cos(angle) + x * np.sin(angle)
        t.see([OWN, seen(ahead - 2.5, x, "person", 1 + rng.normal(0, 0.03))], 0.0, 100 + s, angle if heading else None)
    return t


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("side", (-1, 1))
def test_it_brakes_before_the_person_is_in_the_way(side, seed):
    t = approach(4.0 * side, -1.4 * side, seed=seed)
    assert t.ahead is not None and t.ahead.box.kind == "person"
    assert t.limit(0.7, 0.0, 101.0)[1] > 0.3


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("side, walks", ((3.0, 0.0), (-3.0, 0.0), (3.0, 1.4), (-2.6, -1.4), (14.0, -1.4)),
                         ids=("stands right", "stands left", "goes away", "has crossed", "too far to the side"))
def test_it_does_not_brake_for_the_others(side, walks, seed):
    assert approach(side, walks, seed=seed).ahead is None


@pytest.mark.parametrize("turn", (-0.3, 0.3))
def test_a_turning_camera_does_not_make_people_walk(turn):
    assert not any(w.crosses for w in approach(4.0 * np.sign(turn), 0.0, turn=turn)._walkers)


def test_without_the_heading_nothing_is_predicted():
    assert approach(4.0, -1.4, heading=False).ahead is None


def test_somebody_it_will_have_passed_is_no_reason_to_brake():
    assert approach(9.0, -1.4, gap=25.0).ahead is None


@pytest.mark.parametrize("seed", (100, 101))
def test_the_whole_loop_stops_for_people(monkeypatch, seed):
    monkeypatch.setattr(sim, "road", lambda *_: (bend([(180, 0), (130, 0)]), ["straight"]))
    assert not sim.drive(seed, only=["person"])["crashes"]


@pytest.mark.parametrize("seed", (6, 21))  # hit somebody before: in a turn, and with a car between them
def test_it_stops_for_people_in_a_turn(seed):
    r = sim.drive(seed)
    assert "person" not in r["crashes"] and r["goal"]


@pytest.mark.parametrize("seed", (201,))  # stood beside them for ever while this was built
def test_people_who_only_stand_there_do_not_hold_it_up(seed):
    r = sim.drive(seed, only=["waits", "pavement"])
    assert r["goal"] and r["time"] < 80


def test_in_a_turn_it_goes_slowly_past_somebody_who_stands_there():
    def seen_in_turn(steer, side):
        t = Traffic()
        t._speed = 10.0
        for i in range(8):
            t.see([OWN, seen(10 - 0.5 * i, side, "person")], steer, 100 + 0.05 * i)
        return t.limit(0.7, 0.0, 100.4)
    gas, brake = seen_in_turn(0.6, 3.0)
    assert gas == 0.0 and brake > 0.3
    assert seen_in_turn(0.0, 3.0) == (0.7, 0.0)  # straight on past the kerb
    assert seen_in_turn(-0.6, 5.0) == (0.7, 0.0)  # it turns away from them


def test_a_car_between_them_does_not_make_it_forget_the_person():
    t, now = Traffic(), 100.0
    for i in range(20):
        now = 100 + 0.05 * i
        t.see([OWN, seen(20 - 10 * 0.05 * i, 3.6 - 1.4 * 0.05 * i, "person"), *([seen(9)] if i % 6 < 4 else [])], 0.0, now, 0.0)
    assert t.limit(0.7, 0.0, now)[1] > 0.5


def pictures(turns, contrast=1.0):
    far = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 60, (300, 4000)).astype(np.float32), (0, 0), 6) * 6
    for a in turns:
        x = round(1500 + a * FOCAL * 1280)
        f = np.full((720, 1280), 128, np.float32)
        f[50:350] += contrast * far[:, x:x + 1280]
        yield cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_the_turn_is_read_from_the_background():
    t, turns = Turning(FOCAL), 0.1 * np.sin(np.arange(40) / 8)
    got = [t.see(f, i * 0.05) for i, f in enumerate(pictures(turns))]
    assert got[0] is None and np.abs(np.array(got[1:]) - (turns[1:] - turns[0])).max() < 0.01


def test_an_empty_sky_a_new_place_and_a_gap_say_nothing():
    t = Turning(FOCAL)
    assert [t.see(f, i * 0.05) for i, f in enumerate(pictures((0, 0.01, 0.02), 0.0))] == [None] * 3
    a, b, c = pictures((0, 0.01, 0.9))
    assert t.see(a, 1.0) is None and t.see(b, 1.05) is not None and t.see(c, 1.1) is None
    assert t.see(b, 9.0) is None
