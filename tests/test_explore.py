"""Buildings, number pads, air under water and animals. A simulated pad and drawn frames, no AI and no game."""

import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import agent as agent_mod
from claude_brain import BrainResult, Decision, Usage, Scene, clamp_decision, system_rules
from explore import KEYPAD, Aim, AirWatch, clean_code, code_steps, pick_clues, read_air
from foot import TrackResult
from learned import LearnedSteps
from missions import Target
from profiles import GAME_PROFILES
from test_agent_targets import decision, make_agent
from test_foot import H, W, AxesPad, _feed_with_frame, _scene


class Pad(AxesPad):
    def hold(self, b):
        self.state.buttons.add(b)

    def release(self, b):
        self.state.buttons.discard(b)

    def release_all(self):
        self.state.buttons.clear()
        self.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)


def scene(**kw):
    return Scene(**{**dict(underwater=False, air=-1, code="", key="", clue="", animal="", studied=[]), **kw})


@pytest.fixture
def agent(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.pad, a.learned = Pad(), LearnedSteps(":memory:")
    a.cfg.dive_button, a.cfg.surface_button, a.cfg.study_button = "RB", "A", "RB"
    a.logs = logs
    yield a
    a._pool.shutdown(wait=False)


def feed(a, frame=None, **kw):
    a._last_plan_t = time.monotonic()
    _feed_with_frame(a, decision(**kw), frame)


def press(steps, start, layout=KEYPAD):
    """What a number pad shows after these buttons."""
    r, c = next((r, row.index(start)) for r, row in enumerate(layout) if start in row)
    typed = ""
    for s in steps:
        if s == "A":
            typed += layout[r][c]
        else:
            dr, dc = {"DPAD_UP": (-1, 0), "DPAD_DOWN": (1, 0), "DPAD_LEFT": (0, -1), "DPAD_RIGHT": (0, 1)}[s]
            r, c = r + dr, c + dc
            assert layout[r][c] != " "  # never into a gap
    return typed


# ---------------------------------------------------------------- number pads
@pytest.mark.parametrize("code", ["0212", "44017", "7", "9090", "1111"])
@pytest.mark.parametrize("start", ["5", "1", "0"])
def test_the_pad_shows_the_code(code, start):
    assert press(code_steps(code, start), start) == code


def test_codes_that_cannot_be_typed():
    assert code_steps("12", "") is None and code_steps("1a", "5") is None and code_steps("", "5") is None
    assert clean_code("44-01 7") == "44017" and clean_code("12?4") == "" and clean_code("left 3") == ""


def test_a_code_is_typed_then_the_ai_looks_and_no_third_try(agent):
    taps = []
    agent.pad.hold = lambda b: taps.append(b)
    agent.cfg.combo_gap_s = 0.0
    for _ in range(2):
        taps.clear()
        feed(agent, action="enter_code", scene=scene(code="0212", key="5"))
        assert agent._macro
        while agent._macro or agent._macro_held:
            agent._macro_next_t = 0.0
            agent._run_macro()
        assert press(taps, "5") == "0212"
        assert "check the display" in agent._foot_event and not agent.autodriving
    feed(agent, action="enter_code", scene=scene(code="0212", key="5"))
    assert not agent._macro and "typed twice" in agent._foot_event
    feed(agent, action="enter_code", scene=scene(code="1234", key=""))
    assert not agent._macro and "scene.key" in agent._foot_event


# ---------------------------------------------------------------- clues and studied animals
def test_clues_come_back_in_the_next_session_for_this_goal_only(agent):
    agent.cfg.objective = "Open the safe in the boathouse"
    feed(agent, scene=scene(clue="Note on the desk: 0212"))
    feed(agent, scene=scene(clue="Note on the desk: 0212"))
    agent._clues = []  # a new session
    assert agent._world_telemetry(0).count("0212") == 1
    agent.cfg.objective = "Something else"
    assert "0212" not in agent._world_telemetry(0)


def test_a_clue_from_one_target_helps_with_the_next(tmp_path):
    a, *_ = make_agent(tmp_path, [Target("Read the note", "Read the note"), Target("Open the safe", "Open the safe")])
    a.learned = LearnedSteps(":memory:")
    feed(a, scene=scene(clue="Note: safe code 0212"))
    feed(a, action="complete", target_status="collected_now")
    assert a.target.name == "Open the safe" and "0212" in a._world_telemetry(0)


def test_clues_go_on_to_the_next_target_in_a_later_session(tmp_path):
    names = "Read the note", "Find the key", "Open the safe"
    a, *_ = make_agent(tmp_path, [Target(n, n) for n in names])
    a.learned = LearnedSteps(":memory:")
    feed(a, scene=scene(clue="Note: safe code 0212"))
    for name in names[1:]:
        feed(a, action="complete", target_status="collected_now")
        a._clues = []  # a new session
        assert a.target.name == name and "another playthrough): Note: safe code 0212" in a._world_telemetry(0)
    feed(a, action="complete", target_status="collected_now")
    assert not a.learned.facts(a.cfg.game, "clue")  # all done: nothing is kept


def test_old_clues_are_told_apart_and_go_when_the_goal_is_done(agent):
    feed(agent, scene=scene(clue="Note: 0212"))
    assert "clues_read_in_the_game: Note: 0212" in agent._world_telemetry(0)
    assert "earlier" not in agent._world_telemetry(0)
    agent._clues = []  # a new session
    for _ in range(2):  # the AI repeats what the telemetry says: that does not make it new
        told = agent._world_telemetry(0)
        assert "another playthrough): Note: 0212" in told and "clues_read_in_the_game" not in told
        feed(agent, scene=scene(clue="Note: 0212"))
    feed(agent, target_status="not_here")
    assert agent.learned.facts(agent.cfg.game, "clue", "single")
    feed(agent, action="complete", target_status="collected_now")
    assert not agent.learned.facts(agent.cfg.game, "clue", "single")


def test_a_dry_run_keeps_and_deletes_nothing(agent):
    feed(agent, scene=scene(clue="Note: 0212"))
    agent.pad.dry_run = True
    feed(agent, scene=scene(clue="Wall: 99", studied=["Deer"]))
    assert "Wall: 99" in agent._world_telemetry(0) and agent.studied == {"deer"}  # for this run only
    feed(agent, action="complete", target_status="collected_now")
    assert [t for _, t in agent.learned.facts("", "clue")] == ["Note: 0212"]
    assert not agent.learned.facts("", "studied")


def test_other_words_for_a_clue_do_not_push_out_a_code(agent):
    feed(agent, scene=scene(clue="Desk note: safe 0212"))
    for i in range(12):
        feed(agent, scene=scene(clue="Poster: gym hours" + " today" * i))
    assert "0212" in agent._world_telemetry(0)


def test_clues_are_only_left_out_when_there_are_too_many():
    few = ["left 3 right 2", "right 3 left 2", "red wire first", "blue wire first"]
    assert pick_clues(few) == few
    assert pick_clues(["a 1", "door is red", "b 2", "c 3"], 3) == ["a 1", "b 2", "c 3"]
    assert pick_clues(["a 1", "b 2", "c 3"], 2) == ["b 2", "c 3"]
    assert pick_clues(["safe code 0212", "safe code 0272", "the code of the safe: 0212"], 2) \
        == ["safe code 0272", "the code of the safe: 0212"]


@pytest.mark.parametrize("stop", ["pause", "other buttons"])
def test_an_interrupted_code_does_not_count_as_typed(agent, stop):
    code = dict(action="enter_code", scene=scene(code="0212", key="5"))
    for _ in range(3):
        feed(agent, **code)
        assert agent._macro and "code_interrupted" not in agent._world_telemetry(0)
        agent._run_macro()
        if stop == "pause":
            agent.set_paused(True), agent.set_paused(False)
        else:
            agent._press([("B", 0.1)], "leave")
            agent._cancel_macro()
        assert "code_interrupted: 0212" in agent._world_telemetry(0) and not agent._codes
        assert "if digits are still on the display" in agent._world_telemetry(0)  # it may be clear by now


def test_studied_animals_are_remembered_and_not_studied_again(agent):
    agent.cfg.objective = "Study all animals"
    feed(agent, scene=scene(studied=["American Alligator", "Flamingo"]))
    agent._studied = None  # a new session
    assert agent.studied == {"american alligator", "flamingo"}
    assert "flamingo" in agent._world_telemetry(0)
    feed(agent, _scene(320, 180), action="study", scene=scene(animal="flamingo"))
    assert agent.action == "wait" and "already studied" in agent._foot_event
    feed(agent, _scene(320, 180), action="study", hold_seconds=5, scene=scene(animal="Pelican"))
    assert agent.action == "study"
    agent.learned.clear()
    assert agent.learned.count() == 0


# ---------------------------------------------------------------- aiming
def test_study_centres_the_animal_and_then_holds_the_button(agent):
    seen = _scene(470, 170)
    feed(agent, seen, action="study", target_x=470 / W, target_y=170 / H, hold_seconds=6, scene=scene(animal="Deer"))
    agent._apply(None, None, False, seen)
    s = agent.pad.state
    assert s.lt == 1 and s.rx > 0.3 and "RB" not in s.buttons
    for x in (400, 330, 322, 320, 320, 320):
        agent._apply(None, None, False, _scene(x, 180))
    assert "RB" in s.buttons and s.lt == 1 and s.rt == 0 and s.rx == 0
    agent._action_until = 0.0
    agent._apply(None, None, False, _scene(320, 180))
    assert not s.buttons and s.lt == 0 and "check whether it worked" in agent._foot_event


def test_fires_only_at_an_attacking_animal_and_only_when_aimed(agent):
    spot = dict(target_x=0.5, target_y=0.5, hold_seconds=4)
    for hazards in ([], ["pedestrian"], ["hostile_npc"]):
        feed(agent, _scene(320, 180), action="defend", hazards_seen=hazards, **spot)
        assert agent.action == "wait"
        agent._apply(None, None, False, _scene(320, 180))
        assert agent.pad.state.lt == 0 and agent.pad.state.rt == 0
    feed(agent, _scene(320, 180), action="defend", hazards_seen=["animal"], **spot)
    shots = []
    for _ in range(40):
        agent._apply(None, None, False, _scene(320, 180))
        shots.append(agent.pad.state.rt)
        time.sleep(0.02)
    assert shots[:2] == [0, 0] and 1 in shots and 0 in shots[3:]  # aim first, single shots after that


def test_nothing_to_study_in_other_games(agent):
    agent.cfg.study_button = ""
    feed(agent, _scene(320, 180), action="study", scene=scene(animal="Cat"))
    assert agent.action == "wait"
    assert "never choose study" in GAME_PROFILES["cyberpunk_2077"].ai_context()
    assert "never choose study" not in GAME_PROFILES["gta_vi"].ai_context()


def test_aim_looks_up_for_something_above():
    right, up, ready = Aim().update(TrackResult(True, 0.3, 0.2, 1.0, (0, 0, 1, 1)))
    assert right < 0 < up and not ready


# ---------------------------------------------------------------- air
def test_air_runs_down_between_looks_and_learns_the_speed():
    w = AirWatch()
    assert w.left(0) is None and not w.low(1e9)
    w.dive(0)
    assert not w.low(20) and w.low(27)  # no meter read: a short breath
    w.report(True, 1.0, 1), w.report(True, 0.9, 11)  # 1% a second
    assert w.left(21) == pytest.approx(0.8) and not w.low(60) and w.low(67)
    w.report(True, 0.9, 30)  # does not drop (scuba gear, or misread): slower, never switched off
    assert not w.low(150) and w.low(200)
    w.report(False, -1, 31)
    assert not w.underwater and not w.low(1e9)


def test_swims_up_by_itself_when_the_air_runs_low(agent):
    feed(agent, action="swim", button="RB", stick_y=1, hold_seconds=3)
    agent._apply(None, None, False, None)
    s = agent.pad.state
    assert s.buttons == {"RB"} and s.ly == 1 and agent.air.underwater
    feed(agent, action="swim", stick_y=1, hold_seconds=9, scene=scene(underwater=True, air=0.3))
    agent._apply(None, None, False, None)
    assert s.buttons == {"A"} and s.ly == 0
    feed(agent, action="wait", scene=scene(underwater=False))  # the AI sees the surface
    agent._apply(None, None, False, None)
    assert not s.buttons and agent._surfacing is None


def test_something_above_blocks_the_way_up_the_ai_is_asked(agent):
    feed(agent, action="swim", hold_seconds=9, scene=scene(underwater=True, air=0.1))
    agent._apply(None, None, False, None)
    agent._surfacing -= 9
    agent._apply(None, None, False, None)
    assert "find the way out" in agent._foot_event and agent.pad.state.buttons == {"A"}  # until the AI has looked
    feed(agent, action="swim", stick_x=1, hold_seconds=5, scene=scene(underwater=True, air=0.1))
    agent._apply(None, None, False, None)
    assert agent.action == "swim" and agent.pad.state.lx == 1 and not agent.pad.state.buttons


def test_unknown_surface_button_presses_nothing_but_warns(agent):
    agent.cfg.surface_button = ""
    feed(agent, action="swim", hold_seconds=9, scene=scene(underwater=True, air=0.1))
    agent._apply(None, None, False, None)
    assert not agent.pad.state.buttons and "air is running low" in agent._foot_event


# ---------------------------------------------------------------- the AI's side
def test_answers_from_before_scene_still_load():
    old = decision().model_dump()
    del old["scene"]
    assert Decision.model_validate(old).scene is None
    assert "scene" in Decision.model_json_schema()["required"]


def test_numbers_are_kept_in_range():
    d = clamp_decision(decision(scene=scene(air=7, clue="  a \n b  ", studied=["", "Cat "])))
    assert d.scene.air == 1 and d.scene.clue == "a b" and d.scene.studied == ["Cat"]


def test_the_answer_format_agrees_with_the_rules():
    """What the new actions need must not be described as being for other actions only."""
    about = {k: v.get("description", "") for k, v in Decision.model_json_schema()["properties"].items()}
    for action, fields in dict(swim=("button", "stick_x", "stick_y"), study=("target_x", "target_y"),
                               defend=("target_x", "target_y")).items():
        assert all(action in about[f] for f in fields), action


def test_the_rules_name_every_new_action():
    rules = system_rules("legend", "BACK", "B")
    for word in ("enter_code", "swim", "study", "defend", "Never use it on people", "Never guess codes"):
        assert word in rules


# ---------------------------------------------------------------- the oxygen meter
BAR = GAME_PROFILES["gta_vi"].air_bar


def _hud(row):
    """Top left corner of a real GTA VI picture (PS5, 25 December 2026) in an otherwise black one."""
    strip = cv2.imread(str(Path(__file__).parent / "fixtures" / "gta_vi_air_bar.png"))
    frame = np.zeros((576, 1024, 3), np.uint8)
    frame[:58, :154] = strip[row * 58:(row + 1) * 58]
    return frame


@pytest.mark.parametrize("size", [(1024, 576), (1280, 720), (1920, 1080), (2560, 1440)])
def test_reads_the_oxygen_meter(size):
    seen = [read_air(cv2.resize(_hud(i), size, interpolation=cv2.INTER_CUBIC), BAR) for i in range(6)]
    assert seen[:5] == pytest.approx([.98, .62, .34, .18, .39], abs=.03) and seen[5] is None


def test_the_stamina_bar_is_not_air():
    frame = _hud(1)
    frame[17:32, 21:35] = 60  # another icon: one shape in the middle
    frame[19:30, 26:30] = (228, 242, 120)
    assert read_air(frame, BAR) is None and read_air(frame, None) is None


def test_filling_up_means_at_the_surface():
    w = AirWatch()
    w.dive(0)
    for t, air in enumerate((.98, .60, .30)):
        w.see_bar(air, t)
    assert w.low(2) and w.sees_bar(2)
    w.see_bar(.45, 3), w.see_bar(.50, 3.5)
    assert not w.underwater
    w.see_bar(.98, 4), w.see_bar(.98, 5), w.see_bar(None, 6)
    assert not w.underwater and not w.sees_bar(9)
    w.see_bar(.96, 20)  # the next dive
    assert w.underwater


def test_the_meter_on_screen_starts_the_way_up_without_the_ai(agent):
    agent.cfg.air_bar = BAR
    feed(agent, action="swim", button="RB", hold_seconds=9)
    agent._apply(None, None, False, _hud(1))
    assert agent.pad.state.buttons == {"RB"}
    agent._air_look_t -= 1
    agent._apply(None, None, False, _hud(2))
    assert agent.pad.state.buttons == {"A"}
    agent._air_look_t -= 1
    agent._apply(None, None, False, _hud(4))  # it fills up ...
    assert agent.pad.state.buttons == {"A"}
    agent._air_look_t -= 1
    agent._apply(None, None, False, _hud(4))  # ... twice: he is at the surface
    assert not agent.pad.state.buttons and not agent.air.underwater


# ---------------------------------------------------------------- the way up, with a fake clock
@pytest.fixture
def clock(monkeypatch):
    c = NS(t=1000.0)
    monkeypatch.setattr(agent_mod, "time", NS(monotonic=lambda: c.t, time=lambda: c.t))
    return c


def answer(a, clock, **kw):
    a._last_plan_t = clock.t
    _feed_with_frame(a, decision(**kw), None)


def step(a, clock, seconds=0.1):
    a._apply(None, None, False, None)
    clock.t += seconds


def climb(a, clock, air=0.3):
    answer(a, clock, action="swim", hold_seconds=9, scene=scene(underwater=True, air=air))
    step(a, clock)
    assert a.pad.state.buttons == {"A"}


@pytest.mark.parametrize("action", ["scan", "wheelie", "enter_code", "open_map", "interact", "follow_gps", "autodrive"])
def test_no_answer_interrupts_the_way_up(agent, clock, action):
    agent.cfg.scan = agent.cfg.wheelie = True
    agent.pad.rumble = None
    climb(agent, clock)
    answer(agent, clock, action=action, button="B", scene=scene(underwater=True, air=0.3, code="0212", key="5"))
    assert agent.scan is None and agent.ride is None and not agent._macro and not agent.pad.taps
    step(agent, clock)
    assert agent.pad.state.buttons == {"A"}


def test_an_answer_for_the_moment_before_the_climb_is_dropped(agent, clock):
    answer(agent, clock, action="swim", hold_seconds=9, scene=scene(underwater=True, air=0.36))
    agent._pending = Future()
    clock.t += 5
    step(agent, clock)
    assert agent._surfacing is not None and agent._pending is None


def test_a_failed_call_on_the_way_up_is_made_again(agent, clock):
    calls = []

    def submit(*_):
        calls.append(clock.t)
        f = Future()
        f.set_result(BrainResult(None, 0.0, 0.0, 0, 0, "m", "no connection"))
        return f
    agent._pool.shutdown(wait=False)
    agent._pool = NS(submit=submit, shutdown=lambda **_: None)
    nothing, frame = NS(found=False, color="", error=0.0), np.zeros((90, 160, 3), np.uint8)
    climb(agent, clock)
    start = clock.t
    for i in range(150):
        agent.air.see_bar(0.3 - i / 1000, clock.t)
        agent._collect_planner()
        agent._maybe_plan(frame, nothing, nothing, False)
        step(agent, clock)
    assert calls[0] - start > 7.5 and len(calls) >= 3  # the meter is enough before that


def test_no_scan_under_water(agent, clock):
    agent.cfg.scan, agent.pad.rumble = True, None
    answer(agent, clock, action="scan", scene=scene(underwater=True, air=0.9))
    assert agent.scan is None and agent.action == "wait"
    answer(agent, clock, action="scan", scene=scene(underwater=False))
    assert agent.scan is not None


def test_low_air_stops_the_typing(agent, clock):
    answer(agent, clock, action="enter_code", scene=scene(underwater=True, air=0.36, code="0212", key="5"))
    assert agent._macro and not agent._watch_air(None, clock.t)
    clock.t += 5
    assert agent._watch_air(None, clock.t) and not agent._macro and agent.pad.state.buttons == {"A"}


def test_a_deep_dive_goes_up_without_a_break(agent, clock):
    climb(agent, clock)
    for _ in range(200):  # 20 s, and the AI has not answered yet
        step(agent, clock)
        assert agent.pad.state.buttons == {"A"}
    answer(agent, clock, action="wait", hold_seconds=9, scene=scene(underwater=True, air=0.1))
    step(agent, clock)
    assert agent.pad.state.buttons == {"A"}  # waiting is no way out


def test_after_the_ais_try_it_goes_up_again(agent, clock):
    climb(agent, clock)
    while agent._climb_asked is None:
        step(agent, clock)
    answer(agent, clock, action="swim", stick_x=1, hold_seconds=3, scene=scene(underwater=True, air=0.15))
    held = []
    for _ in range(40):
        step(agent, clock)
        held.append("A" in agent.pad.state.buttons)
    assert not any(held[:29]) and all(held[32:])


def test_without_a_meter_waiting_means_go_on_up(agent, clock):
    answer(agent, clock, action="swim", button="RB", hold_seconds=6, scene=scene(underwater=True))
    while agent._climb_asked is None:
        step(agent, clock)
    assert "swimming_up" in agent._world_telemetry(clock.t) and "LOW" not in agent._world_telemetry(clock.t)
    for _ in range(3):
        clock.t += 0.1
        answer(agent, clock, action="wait", hold_seconds=3, scene=scene(underwater=True))
        for _ in range(100):
            step(agent, clock)
            assert agent.pad.state.buttons == {"A"}
        assert agent._climb_asked is not None  # the AI looks again


def test_without_a_meter_and_without_the_ai_it_tries_again(agent, clock):
    answer(agent, clock, action="swim", button="RB", hold_seconds=6, scene=scene(underwater=True))
    held = 0
    for _ in range(1200):
        step(agent, clock)
        held += "A" in agent.pad.state.buttons
    assert held > 600 and agent.air.underwater


def test_the_button_is_let_go_when_the_ai_never_answers(agent, clock):
    climb(agent, clock)
    for _ in range(310):
        step(agent, clock)
    assert not agent.pad.state.buttons and agent._surfacing is None


def test_without_any_meter_it_goes_up_once_per_dive(agent, clock):
    starts, was = 0, False
    for i in range(1800):  # three minutes with scuba gear
        if i % 60 == 0:
            answer(agent, clock, action="swim", button="RB", hold_seconds=6, scene=scene(underwater=True))
        step(agent, clock)
        starts, was = starts + (agent._surfacing is not None and not was), agent._surfacing is not None
    assert starts == 1 and agent.pad.state.buttons == {"RB"}
    assert "scuba" in agent._world_telemetry(clock.t) and "LOW" not in agent._world_telemetry(clock.t)
    answer(agent, clock, action="wait", scene=scene(underwater=False))
    step(agent, clock)
    answer(agent, clock, action="swim", button="RB", hold_seconds=6)
    clock.t += 30
    step(agent, clock)
    assert agent.pad.state.buttons == {"A"}  # the next dive is watched again


def test_one_misread_meter_does_not_end_the_way_up(agent, clock):
    answer(agent, clock, action="swim", button="RB", hold_seconds=9)
    for air in (.40, .34, .37, .33, .36, .32):
        agent.air.see_bar(air, clock.t)
        step(agent, clock, 0.5)
        assert agent.pad.state.buttons == ({"RB"} if air == .40 else {"A"})
    for air in (.38, .45):
        agent.air.see_bar(air, clock.t)
    step(agent, clock)
    assert not agent.pad.state.buttons and not agent.air.underwater


def test_a_forgotten_scene_does_not_refill_the_air(agent, clock):
    for i in range(300):
        if i % 60 == 0:
            answer(agent, clock, action="swim", button="RB", hold_seconds=6)
        step(agent, clock)
    assert agent.pad.state.buttons == {"A"}


def test_two_answers_without_water_end_the_dive(agent, clock):
    answer(agent, clock, action="swim", button="RB")
    answer(agent, clock, action="look", scene=scene(underwater=True))
    answer(agent, clock, action="walk")
    assert agent.air.underwater
    answer(agent, clock, action="walk")
    assert not agent.air.underwater


def test_after_a_pause_the_old_dive_needs_proof():
    w = AirWatch()
    w.report(True, 0.5, 0)
    w.doubt()
    assert w.left(60) is None and not w.low(60)
    w.report(True, -1, 60)
    assert w.low(60)  # still below: the time in between counts
    w.doubt(), w.see_bar(.30, 61)
    assert w.low(61)


@pytest.mark.parametrize("who", ["pause", "co-pilot"])
def test_nothing_is_pressed_on_land_after_the_player_had_the_game(agent, who):
    """The real loop: the player swam ashore in the meantime."""
    frame = np.random.default_rng(1).integers(0, 255, (180, 320, 3), np.uint8)
    cap = NS(grab=lambda: frame.copy(), source_name="test", crop=None, backend="test", close=lambda: None)
    player = NS(player_has_control=who == "co-pilot")
    agent.copilot, agent._capture = player, cap
    agent.brain.usage = Usage()
    agent.brain.decide = lambda *_: BrainResult(None, 0.0, 0.0, 0, 0, "m", "no answer")
    agent.air.report(True, 0.0, time.monotonic())
    pressed, ticks = set(), []
    hold = agent.pad.hold
    agent.pad.hold = lambda b: (pressed.add(b), hold(b))
    agent.cb.stats = lambda s: ticks.append(s["action"])

    def wait_for(cond):
        end = time.monotonic() + 10
        while not cond() and time.monotonic() < end:
            time.sleep(0.01)
        assert cond()

    agent.start()
    if who == "pause":
        agent.set_paused(True)
    try:
        theirs = "PAUSED" if who == "pause" else "YOU (co-pilot)"
        wait_for(lambda: theirs in ticks)
        pressed.clear()
        agent.set_paused(False)
        player.player_has_control = False
        n = len(ticks)
        wait_for(lambda: len(ticks) >= n + 8)
    finally:
        agent.stop()
    assert ticks[-1] != theirs and not pressed
