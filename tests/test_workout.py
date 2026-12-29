"""Workouts against a drawn gym that reacts to the pad: the counter is read, the goal is kept, and what is not
recognised is not pressed. All pictures are drawn; the real prompts, font and bar have not been compared yet."""

from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import agent as agent_mod
import signs
import workout
from claude_brain import system_rules
from profiles import GAME_PROFILES
from test_agent_targets import decision, feed, make_agent
from test_couple import DryPad
from test_signs import paste, scenery, seen_through_the_stream
from workout import NO_COUNTER_REPS, NO_GAIN, TIMES, Count, Stamina, Workout, counter

BACKGROUND = scenery(light=0.3)


def write(f, text, x=1450, y=900, size=34):
    """x, y: in the picture of 1920 x 1080. In italics: not what workout.py compares with."""
    cv2.putText(f, text, (x, y), (250, 250, 250), cv2.FontFace("italic"), size, 500)


@pytest.mark.parametrize("size", (26, 34, 46))
@pytest.mark.parametrize("text, want", (
    ("REPS 0/10", (0, 10)), ("REPS 5/14", (5, 14)), ("REPS 6/14", (6, 14)), ("REPS 13/14", (13, 14)),
    ("REPS 8/8", (8, 8)), ("REPS 9/12", (9, 12)), ("REPS 7/13", (7, 13))))
def test_reads_the_counter_or_says_nothing(text, want, size):
    f = BACKGROUND.copy()
    write(f, text, size=size)
    assert counter(signs.fit(seen_through_the_stream(f))) == want


@pytest.mark.parametrize("text", ("", "8/14", "AMMO 8/14", "REPS", "REPS 15/14", "REPS 8/140", "REPS 814", "REPS 0/0"))
def test_other_texts_are_no_counter(text):
    f = BACKGROUND.copy()
    if text:
        write(f, text)
    assert counter(signs.fit(f)) is None


def test_one_wrong_reading_changes_nothing():
    c = Count()
    for i, read in enumerate(((3, 14), None, (3, 14), (3, 14))):
        c.add(read, float(i), 0)
        assert c.at == (None if i < 3 else (3, 14))
    for read in ((14, 14), (3, 14), (14, 14), (14, 14), (2, 14), (2, 14), (4, 11), (4, 11)):  # it cannot jump
        c.add(read, 5.0, 1)
        assert c.at == (3, 14)
    c.add((4, 14), 6.0, 1)
    c.add((4, 14), 7.0, 1)
    assert c.at == (4, 14) and c.seen_t == 7.0


def bar(share, f=None):
    f = np.full((1080, 1920, 3), 25, np.uint8) if f is None else f
    cv2.rectangle(f, (60, 60), (300, 74), (70, 70, 70), -1)
    if share > 0:
        cv2.rectangle(f, (60, 60), (60 + int(240 * share), 74), (90, 220, 240), -1)
    return f


def test_the_stamina_bar():
    s = Stamina()
    assert Stamina().update(np.full((1080, 1920, 3), 25, np.uint8)) is None
    for share in (1.0, 0.6, 0.3, 0.1, 0.0, 0.5):
        assert s.update(bar(share)) == pytest.approx(share, abs=0.03)


class Gym:
    """``spoil`` changes what is drawn; ``misses``: these squeezes do not count."""

    def __init__(self, tmp_path, monkeypatch, goal=10, need=(1.4, 0.8), misses=(), show_counter=True, prompt=("Y", "heart"),
                 weight=None, drain=0.0, start_on=False):
        self.agent, self.logs, *_ = make_agent(tmp_path)
        self.agent.cfg.workout = True
        self.pad = self.agent.pad = DryPad()
        self.pad.dry_run = False  # else it does not even start; there is still no real pad to send to
        self.now = 100.0
        monkeypatch.setattr(agent_mod.time, "monotonic", lambda: self.now)
        self.goal, self.need, self.misses, self.show_counter = goal, need, misses, show_counter
        self.prompt, self.weight, self.drain = prompt, weight, drain
        self.state = "lifting" if start_on else "prompt"
        self.count = self.squeezes = 0
        self.stamina, self.lowest = 1.0, 1.0
        self.since = self.now  # the triggers are as they are since then
        self.down = False
        self.taps, self.frames, self.read = [], {}, {}
        for name in ("look", "beside"):
            self.once(monkeypatch, signs, name)
        self.once(monkeypatch, workout, "counter")

    def once(self, monkeypatch, module, name):
        """The same few pictures come again and again: read each only once."""
        real = getattr(module, name)

        def cached(f, *where):
            key = name, id(f), where
            if key not in self.read:
                self.read[key] = f, real(f, *where)
            return self.read[key][1]
        monkeypatch.setattr(module, name, cached)

    def picture(self):
        key = (self.state, self.count if self.show_counter else None, round(self.stamina, 1) if self.drain else None)
        if key not in self.frames:
            f = BACKGROUND.copy()
            if self.state == "prompt":
                for n in self.prompt:
                    paste(f, n, {"Y": 700}.get(n, 800), 480)
            elif self.state == "weight":
                for n in self.weight:
                    paste(f, n, {"A": 700}.get(n, 800), 480)
            elif self.state == "lifting" and self.show_counter:
                write(f, f"REPS {self.count}/{self.goal}")
            if self.drain:
                bar(self.stamina, f)
            self.frames[key] = signs.fit(f)
        return self.frames[key]

    def step(self, dt=0.05, fresh=True):
        self.pad.tick()
        n = len(self.pad.sent)
        nothing = NS(found=False, error=0.0)
        self.agent._task_on(self.picture(), fresh, nothing, nothing)
        self.now += dt
        for s in self.pad.sent[n:]:
            for b in s.buttons:
                if not self.taps or self.taps[-1][0] != b or self.now - self.taps[-1][1] > 0.5:
                    self.taps.append((b, self.now))
                    self.tap(b)
        s = self.pad.state
        down = s.lt > 0.5 and s.rt > 0.5
        assert (s.lt > 0) == (s.rt > 0) and not (down and self.state != "lifting"), "it squeezes in a menu"
        if self.drain:
            self.stamina = min(1.0, max(0.0, self.stamina + (-self.drain if down else 0.12) * dt))
            self.lowest = min(self.lowest, self.stamina)
        if down != self.down:
            held = self.now - self.since
            if down:
                self.squeezes += 1
                self.rested = held if self.squeezes > 1 else 99.0
            elif held >= self.need[0] and self.rested >= self.need[1] and self.squeezes not in self.misses:
                self.count = min(self.goal, self.count + 1)
            self.down, self.since = down, self.now

    def tap(self, b):
        if b == "Y" and self.state == "prompt":
            self.state = "weight" if self.weight else "lifting"
        elif b == "A" and self.state == "weight" and "lock" not in self.weight:
            self.state = "lifting"

    def run(self, action, seconds=15):
        feed(self.agent, decision(action=action, hold_seconds=seconds))
        assert self.agent.task is not None
        end = self.now + 300
        while self.agent.task is not None and self.now < end:
            self.step()
        assert self.agent.task is None, "it never ends"
        s = self.pad.state
        assert s.lt == s.rt == 0.0 and not s.buttons and self.agent.action == "wait"
        return self.agent._foot_event


@pytest.mark.parametrize("goal", (10, 14))
def test_kettlebell_up_to_the_goal(tmp_path, monkeypatch, goal):
    g = Gym(tmp_path, monkeypatch, goal, need=(0.8, 0.8))
    assert "counter is full" in g.run("kettlebell")
    assert g.count == goal and g.squeezes == goal and [b for b, _ in g.taps] == ["Y"]


def test_bench_press_takes_the_weight_first(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 8, need=(1.5, 1.3), weight=("A",))
    assert "8/8 after 8" in g.run("bench_press") and [b for b, _ in g.taps] == ["Y", "A"]


def test_the_counter_decides_and_not_the_squeezes(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 8, need=(0.8, 0.8), misses=(3,))
    assert "8/8 after 9 squeezes" in g.run("kettlebell") and g.squeezes == 9


def test_it_stops_when_nothing_counts_any_more(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 10, need=(0.8, 0.8), misses=range(5, 100))
    assert "did not count" in g.run("kettlebell") and g.squeezes == 4 + NO_GAIN and g.count == 4


def test_a_wrong_pace_would_not_count():
    assert TIMES["bench_press"] == (1.6, 1.4) and TIMES["kettlebell"] == (0.9, 0.9)


@pytest.mark.parametrize("prompt, told", (
    (("Y", "lock"), "do another one"), (("Y",), "no Triangle prompt"), (("heart",), "no Triangle prompt"), ((), "no Triangle")))
def test_when_it_does_not_start(tmp_path, monkeypatch, prompt, told):
    g = Gym(tmp_path, monkeypatch, prompt=prompt)
    assert told in g.run("kettlebell") and not g.taps and not g.squeezes


@pytest.mark.parametrize("weight, told", ((("A", "lock"), "padlock"), (("B",), "neither the question for the weight")))
def test_a_weight_that_is_locked_or_not_recognised(tmp_path, monkeypatch, weight, told):
    g = Gym(tmp_path, monkeypatch, weight=weight)
    assert told in g.run("bench_press") and [b for b, _ in g.taps] == ["Y"] and not g.squeezes


def test_without_a_counter_it_goes_by_time_and_stops(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 30, need=(0.8, 0.8), show_counter=False)
    assert "could not be read" in g.run("kettlebell") and g.squeezes == NO_COUNTER_REPS


@pytest.mark.parametrize("seconds, squeezes", ((15, 5), (6, 2), (1, 1)))
def test_reps_without_a_counter_is_what_it_was(tmp_path, monkeypatch, seconds, squeezes):
    g = Gym(tmp_path, monkeypatch, 30, show_counter=False, start_on=True)
    g.run("reps", seconds)
    assert g.squeezes == squeezes and not g.taps


def test_reps_with_a_counter_goes_on_to_the_goal(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 12, start_on=True)
    assert "12/12" in g.run("reps", 6) and g.squeezes == 12


def test_the_counter_goes_away(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 14, need=(0.8, 0.8), start_on=True)
    feed(g.agent, decision(action="kettlebell"))
    while g.agent.task._count.at != (4, 14):
        g.step()
    g.state = "over"
    end = g.now + 20
    while g.agent.task is not None and g.now < end:
        g.pad.tick()
        g.agent._task_on(g.picture(), True, NS(found=False, error=0.0), NS(found=False, error=0.0))
        g.now += 0.05
    assert g.agent.task is None and "went away at 4/14" in g.agent._foot_event


def test_it_rests_when_the_stamina_bar_is_nearly_empty(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 14, need=(0.8, 0.8), drain=0.3)
    assert "counter is full" in g.run("kettlebell")
    assert any("resting" in s for s in g.logs) and g.lowest < 0.2


def test_a_strip_that_is_no_stamina_bar_does_not_end_it(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch, 6, need=(0.8, 0.8))
    monkeypatch.setattr(Stamina, "update", lambda self, f: 0.05)
    assert "counter is full" in g.run("kettlebell") and any("without it" in s for s in g.logs)


@pytest.mark.parametrize("how", ("emergency", "pause", "stop"))
def test_every_way_of_stopping_lets_go(tmp_path, monkeypatch, how):
    g = Gym(tmp_path, monkeypatch, start_on=True)
    feed(g.agent, decision(action="reps", hold_seconds=15))
    while not g.pad.state.lt:
        g.step()
    a = g.agent
    {"emergency": a.emergency, "pause": lambda: a.set_paused(True), "stop": a.stop}[how]()
    s = g.pad.state
    assert a.task is None and s.lt == s.rt == 0.0
    nothing = NS(found=False, error=0.0)
    a._apply(nothing, nothing, False, None)  # after "resume" it must not lift on by the old way of reps
    assert a.action == "wait" and g.pad.state.lt == 0.0


def test_other_games_keep_the_plain_reps(tmp_path, monkeypatch):
    g = Gym(tmp_path, monkeypatch)
    g.agent.cfg.workout = False
    feed(g.agent, decision(action="kettlebell"))
    assert g.agent.task is None and g.agent.action == "wait" and any("No kettlebell" in s for s in g.logs)
    feed(g.agent, decision(action="reps", hold_seconds=15))
    assert g.agent.task is None and g.agent.action == "reps"


def test_only_gta_vi_and_the_ai_is_told():
    assert [k for k, p in GAME_PROFILES.items() if p.workout] == ["gta_vi"]
    rules = system_rules("l", "BACK", "x")
    assert "workout_available" in rules and "bench_press, kettlebell" in rules
    assert "kettlebell" in GAME_PROFILES["gta_vi"].ai_context()
    assert Workout("reps", 0.0)._step.__name__ == "_lift"
