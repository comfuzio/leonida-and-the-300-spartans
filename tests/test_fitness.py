"""Reading the Fitness app from drawn, tilted phones. The drawing is a guess (see fitness.py): this proves the
reading, not that the game looks like it."""

import cv2
import numpy as np
import pytest

import drawn_fitness
from drawn_fitness import Look, Row, judge, measure, picture
from fitness import Fitness, Value, _filled, next_exercise, read

HD, FULL = (1280, 720), (1920, 1080)


def check(look):
    counts = {}
    wrong = judge(look, read(picture(look)), counts)
    assert not wrong
    return sum(c["unknown"] for c in counts.values())


@pytest.mark.parametrize("size", (HD, FULL))
@pytest.mark.parametrize("yaw,pitch,roll,theme", ((0, 0, 0, "dark"), (30, -10, 12, "cards"), (-28, 20, -20, "light")))
def test_a_tilted_phone_is_read(size, yaw, pitch, roll, theme):
    assert check(Look(size=size, yaw=yaw, pitch=pitch, roll=roll, theme=theme)) == 0


def test_the_values_are_the_drawn_ones():
    f = read(picture(Look(yaw=20, roll=-8)))
    assert (f.strength.level, f.cardio.level, f.focus.level) == ((1, 4), (2, 4), (3, 4))
    assert abs(f.strength.ring - 0.4) < 0.03 and abs(f.strength.goal - 0.75) < 0.02 and f.strength.window_open
    assert f.focus.window is None and next_exercise(f) == "strength"


def test_empty_full_and_closed():
    look = Look((Row((0, 4), 0.0, 0.5, 0.0), Row((4, 4), 1.0, None, 1.0), Row((5, 5), 0.0, None, None)), yaw=-15)
    assert check(look) == 0
    f = read(picture(look))
    assert f.strength.window_open is False and f.cardio.window_open is True
    assert next_exercise(f) is None  # strength is short of its goal, but its window is closed


@pytest.mark.parametrize("size,n", ((HD, 10), (FULL, 5)))
def test_random_screens_are_never_read_wrongly(size, n):
    counts, wrong, _ = measure(n, size, start=5000)
    assert not wrong
    for what, c in counts.items():
        assert c["right"] >= 0.75 * sum(c.values()), (what, c)


def test_nothing_is_read_without_the_app(monkeypatch):
    assert not read(drawn_fitness._scene(*HD, np.random.default_rng(3))).seen
    assert read(np.zeros((720, 1280, 3), np.uint8)) == Fitness()

    def home(look):  # another app: three round icons and some text, no levels
        im = np.full((drawn_fitness.SH, drawn_fitness.SW, 3), 20, np.uint8)
        for k in range(3):
            cv2.circle(im, (118, 320 + 235 * k), 64, (200, 80, 90), 17)
            cv2.putText(im, "Call 911", (225, 330 + 235 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (240,) * 3, 4, cv2.LINE_AA)
        return im
    monkeypatch.setattr(drawn_fitness, "screen", home)
    assert read(picture(Look(size=HD))) == Fitness()


@pytest.mark.parametrize("level", ((5, 4), (2, 9), (22, 4), (1, 45)))
def test_impossible_levels_are_unknown(level):
    f = read(picture(Look((Row((2, 4)), Row(level), Row((3, 4))))))
    assert f.strength.level == (2, 4) and f.cardio.level is None


def test_a_spoiled_ring_is_unknown():
    red, grey, n = (60, 60, 230), (70, 70, 70), 240
    no = np.zeros(n, bool)

    def ring(*pieces):
        c = np.full((n, 3), grey, np.float32)
        for a, b in pieces:
            c[a:b] = red
        return c
    assert _filled(ring((0, 60)), no, True) == pytest.approx(0.25, abs=0.01)
    assert _filled(ring((0, 60), (100, 140)), no, True) is None  # two pieces
    assert _filled(ring((60, 120)), no, True) is None  # does not begin at the top
    assert _filled(np.full((n, 3), (60, 60, 105), np.float32), no, True) is None  # neither colourful nor grey


V = Value


@pytest.mark.parametrize("f,want", (
    (Fitness(V(ring=0.2, goal=0.8, window=0.5), V(ring=0.5, goal=0.8, window=0.5)), "strength"),
    (Fitness(V(ring=0.2, goal=0.8, window=0.0), V(ring=0.5, goal=0.8, window=0.5)), "cardio"),  # window closed
    (Fitness(V(ring=0.2, goal=0.8), V(ring=0.5, goal=0.8, window=0.5)), "cardio"),  # window unknown
    (Fitness(focus=V(ring=0.2, goal=0.8)), "focus"),  # has no window
    (Fitness(focus=V(ring=0.2, goal=0.8, window=0.0)), None),
    (Fitness(V(ring=0.8, goal=0.8, window=1.0), V(ring=0.9, goal=0.5, window=1.0)), None),  # done
    (Fitness(V(goal=0.8, window=1.0), V(ring=0.1, window=1.0)), None),  # half known
    (Fitness(), None)))
def test_the_next_exercise(f, want):
    assert next_exercise(f) == want
