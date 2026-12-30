"""Thrown off the bike, the "get up" prompt, "Wasted" and "Busted" (reflexes.py): drawn pictures only, never the game."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import reflexes  # noqa: E402
from agent_base import AgentConfig  # noqa: E402
from controller import PadState  # noqa: E402
from long_run import Sim, decision  # noqa: E402
from reflexes import GetUp, Over, Sure, Thrown, get_up_button  # noqa: E402
from test_guard import words  # noqa: E402
from test_signs import paste, scenery, seen_through_the_stream  # noqa: E402
from traffic import Box  # noqa: E402

BIKE, RIDER = Box("motorcycle", 0.9, 0.46, 0.55, 0.54, 0.85), Box("person", 0.9, 0.465, 0.4, 0.535, 0.75)
LYING, STANDING = Box("person", 0.9, 0.40, 0.70, 0.56, 0.80), Box("person", 0.9, 0.465, 0.42, 0.535, 0.80)
PASSER = Box("person", 0.9, 0.05, 0.4, 0.09, 0.6)


def prompt(text, button="Y", seed=3):
    f = scenery(seed=seed)
    cv2.rectangle(f, (1330, 850), (1700, 940), (45, 40, 38), -1)
    paste(f, button, 740, 477)
    cv2.putText(f, text, (1425, 905), (245, 245, 245), cv2.FontFace("sans"), 30, 700)
    return seen_through_the_stream(f)


# ------------------------------------------------------------------ what counts as seen
def test_only_several_pictures_in_a_row_are_certain():
    s = Sure()
    assert [s.add(True, t) for t in (0.0, 0.04, 0.08, 0.12, 0.16)] == [False, False, False, True, False]
    s = Sure()
    assert not any(s.add(t != 2, 0.05 * t) for t in range(5))  # the third one did not show it
    s = Sure()
    assert not any(s.add(True, t) for t in (0.0, 0.5))  # two pictures are not enough
    s = Sure()
    assert not any(s.add(True, t) for t in (0.0, 1.0, 2.0, 3.0))  # nor are pictures far apart


def test_it_is_told_once_until_it_has_been_away():
    s = Sure()
    assert sum(s.add(True, 0.1 * i) for i in range(100)) == 1
    assert sum(s.add(True, 20 + 0.1 * i) for i in range(100)) == 1


def ride(then, seconds=2.0, dt=0.06):
    t, told = Thrown(), []
    for i in range(int(seconds / dt)):
        assert not t.see([RIDER, BIKE, PASSER], i * dt)
    for j in range(int(3 / dt)):
        if t.see(then(j * dt) if callable(then) else then, seconds + j * dt):
            told.append(j * dt)
    return told


@pytest.mark.parametrize("then", ([LYING, BIKE], [LYING], [LYING, PASSER]))
def test_who_lies_on_the_road_was_thrown_off(then):
    told = ride(then)
    assert len(told) == 1 and 0.1 <= told[0] < 0.3


@pytest.mark.parametrize("then", ([], [BIKE], [STANDING, BIKE], [PASSER], [RIDER, BIKE], [STANDING, LYING], [Box("person", 0.9, 0.80, 0.70, 0.96, 0.80)],
                                  lambda t: [LYING] if t < 0.05 else [RIDER, BIKE], lambda t: [] if t < 1.5 else [LYING]))
def test_everything_else_is_no_fall(then):
    """Nothing seen, got off by themselves, somebody else lies there, one wrong picture, or much later."""
    assert ride(then) == []


def test_who_did_not_ride_before_cannot_be_thrown_off():
    assert ride([LYING], seconds=0.5) == []


@pytest.mark.parametrize("text, button", (("GET UP", "Y"), ("Get up", "A"), ("GET UP", "B"), ("STAND UP", "Y")))
def test_the_prompt_to_get_up_is_read(text, button):
    assert get_up_button(prompt(text, button)) == button


@pytest.mark.parametrize("text, button", (("GET UP", "X"), ("GET IN", "Y"), ("GET OUT", "Y"), ("PICK UP", "Y"), ("STEAL", "Y"), ("", "Y")))
def test_square_and_other_words_are_never_a_prompt_to_get_up(text, button):
    assert get_up_button(prompt(text, button)) == ""


def test_the_button_is_named_once():
    g, f = GetUp(), prompt("GET UP")
    assert [b for i in range(60) if (b := g.see(f, 0.03 * i))] == ["Y"]


def test_wasted_and_busted():
    for word in ("WASTED", "BUSTED"):
        o, f = Over(), words(word)
        assert sum(o.see(f, 0.03 * i) for i in range(60)) == 1
    o, f = Over(), words("MISSION PASSED")
    assert not any(o.see(f, 0.03 * i) for i in range(60))


def test_only_the_bike_is_on_by_default():
    c = AgentConfig()
    assert c.reflex_thrown and not c.reflex_get_up and not c.reflex_over


# ------------------------------------------------------------------ through the agent's real loop
@pytest.fixture
def sim(tmp_path):
    made = []

    def make(each, action="follow_gps", **cfg):
        made.append(Sim(tmp_path, lambda _b: decision(action=action, hold_seconds=30, speed=0.8), each, **cfg))
        return made[-1]
    yield make
    for s in made:
        s.close_all()


def test_gas_and_steering_are_let_go_after_the_fall(sim):
    seen, asked = [], []

    def each(s):
        t = s.clock.now - 1000
        s.a._eyes = lambda _f, _h: [RIDER, BIKE] if t < 6 else [LYING, BIKE]
        if any("Thrown off" in x for x in s.logs):
            seen.append((t, s.a.action, s.pad.state.rt))
            asked.append(len(s.brain.asked))
        if t > 8:
            s.a.stop()
    s = sim(each)
    s.run()
    assert seen and 6.1 <= seen[0][0] < 6.6, s.logs[-5:]
    assert seen[0][1] == "wait" and seen[0][2] == 0.0
    assert asked[-1] > asked[0] or s.a._foot_event is None  # the planner was asked, with the reason


@pytest.mark.parametrize("how", ("off", "dry run", "player", "paused"))
def test_never_when_it_is_not_leonidas_turn(sim, how):
    def each(s):
        t = s.clock.now - 1000
        s.a._eyes = lambda _f, _h: [RIDER, BIKE] if t < 6 else [LYING, BIKE]
        if t > 5.9 and how == "player":
            s.copilot.player_has_control = True
            s.pad.set_state(PadState(rt=1.0))
        if t > 5.9 and how == "paused":
            s.a.set_paused(True)
        s.pad.dry_run = how == "dry run"
        if t > 9:
            s.a.stop()
    s = sim(each, reflex_thrown=how != "off")
    s.run()
    assert not any("Thrown off" in x for x in s.logs)


def show(s, name, picture):
    h, w = s.pictures["road"][0].shape[:2]
    s.pictures = {**s.pictures, name: [cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)]}
    s.shown = name


@pytest.mark.parametrize("on", (True, False))
def test_the_button_is_pressed_once_and_only_when_wanted(sim, on):
    f, pressed = prompt("GET UP"), []

    def each(s):
        t = s.clock.now - 1000
        if t > 2 and s.shown == "road":
            show(s, "lying", f)
        down = {b for b in s.driver.buttons if b in ("X", "Y", "A", "B")}
        if down and (not pressed or pressed[-1][0] < t - 0.2):
            pressed.append((t, down))
        elif down:
            pressed[-1] = (t, down)
        if t > 5:
            s.a.stop()
    s = sim(each, action="wait", reflex_get_up=on)
    s.run()
    assert [b for _, b in pressed] == ([{"Y"}] if on else []), s.logs[-5:]


@pytest.mark.parametrize("on", (True, False))
def test_after_wasted_nothing_is_pressed_until_the_game_is_back(sim, on):
    f, held = words("WASTED"), []

    def each(s):
        t = s.clock.now - 1000
        if 3 < t < 9 and s.shown == "road":
            show(s, "over", f)
        elif t >= 9:
            s.shown = "road"
        if 4.5 < t < 9:
            held.append(s.driver.held())
        if t > 16:
            s.a.stop()
    s = sim(each, reflex_over=on)
    s.run()
    told = [x for x in s.logs if "No save is loaded" in x]
    assert len(told) == on, s.logs[-5:]
    if on:
        assert held and not any(held) and s.a._lost_t is None


def test_the_limits_keep_the_promise():
    assert reflexes.SURE_S >= 0.1 and reflexes.SURE_N >= 3 and "X" not in reflexes.BUTTONS
    assert np.isclose(LYING.cx, 0.48)
