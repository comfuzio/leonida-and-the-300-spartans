"""Being grabbed, the police and fighting back, on drawn pictures that follow the ones seen in GTA VI on a PS5."""

from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import agent as agent_mod
from agent import Agent, AgentConfig, Callbacks
from behaviours import BehaviourConfig
from claude_brain import SYSTEM_RULES_TEMPLATE
from defence import CALM_S, GIVE_UP_S, WANTED_BAR, Danger, _icon, police_bar, struggle_prompt
from profiles import GAME_PROFILES
from test_agent_targets import FakePad, decision, feed

RED, BLUE, PURPLE, GREY = (68, 58, 215), (225, 96, 38), (150, 70, 130), (120, 120, 120)


def picture(prompt=False, bar=None, w=1280, seed=1, ground=None):
    h = w * 9 // 16
    noise = np.random.default_rng(seed).integers(30, 190, (h // 40, w // 40, 3), np.uint8)
    f = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    if ground is not None:
        f[:] = ground
    if prompt:
        icon = _icon().astype(np.uint8)
        k = w / 1024
        icon = cv2.cvtColor(cv2.resize(icon, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        y, x = int(0.45 * h), int(0.52 * w)
        f[y:y + icon.shape[0], x:x + icon.shape[1]] = icon
    if bar is not None:
        x0, y0, x1, y1 = WANTED_BAR
        f[int(y0 * h):int(y1 * h) + 1, int(x0 * w):int(x1 * w)] = bar
    return f


@pytest.mark.parametrize("w", (1024, 1280, 1920, 3840))
def test_what_the_picture_shows(w):
    assert struggle_prompt(picture(prompt=True, w=w)) > 0.8
    assert struggle_prompt(picture(w=w)) < 0.6
    assert police_bar(picture(bar=RED, w=w)) and police_bar(picture(bar=BLUE, w=w))
    assert not police_bar(picture(w=w)) and not police_bar(picture(bar=GREY, w=w))


def test_a_blue_sky_is_not_the_police():
    assert not police_bar(picture(ground=BLUE)) and not police_bar(picture(ground=RED))


def test_police_come_and_go_once():
    d, now, seen = Danger(), 0.0, []
    for i in range(60):  # red, purple for a moment, blue, ...
        now += 0.25
        seen.append(d.update(now, picture(bar=(RED, PURPLE, BLUE, PURPLE)[i % 4]), False))
    assert [e for e in seen if e] == ["police"] and d.wanted
    for _ in range(int(CALM_S / 0.25) + 2):
        now += 0.25
        seen.append(d.update(now, picture(), False))
    assert [e for e in seen if e] == ["police", "calm"]


def test_one_red_picture_is_not_the_police():
    d = Danger()
    assert d.update(1.0, picture(bar=RED), False) is None and d.update(1.1, picture(), False) is None and not d.wanted


def test_a_square_prompt_on_foot_is_an_offer():
    d = Danger()
    assert d.update(1.0, picture(prompt=True), False) is None
    assert d.update(1.1, picture(prompt=True), True) == "held"
    assert d.update(2.0, picture(), False) == "free"
    assert d.update(5.0, picture(prompt=True), False) == "held"  # the same person again


def test_it_does_not_press_for_ever():
    d, now, seen = Danger(), 0.0, []
    while now < 2 * GIVE_UP_S:
        now += 0.2
        seen.append(d.update(now, picture(prompt=True), True))
    assert [e for e in seen if e] == ["held", "free"] and not d.held


class Pad(FakePad):
    def __init__(self):
        super().__init__()
        self.axes = {}

    def set_axes(self, **kw): self.axes.update(kw)


def make(monkeypatch, action="follow_gps", **behaviour):
    clock = NS(now=100.0)
    monkeypatch.setattr(agent_mod, "time", NS(monotonic=lambda: clock.now, time=lambda: clock.now))
    logs = []
    a = Agent(AgentConfig(objective="go", struggle_button="X"), Pad(), NS(usage=NS(calls=0, cost_usd=0.0), model="m"),
              None, Callbacks(log=logs.append), behaviour=BehaviourConfig(**behaviour))
    a.action = action
    return a, clock, logs


def test_breaks_free_without_asking(monkeypatch):
    a, clock, logs = make(monkeypatch)
    a._pending = object()
    a.pad.set_axes(rt=0.8)
    for _ in range(30):
        clock.now += 0.05
        a._watch_danger(picture(prompt=True))
        assert a.danger.held
        a._break_free()
    assert 8 <= a.pad.taps.count("X") <= 16 and set(a.pad.taps) == {"X"}
    assert a.pad.axes["rt"] == 0.0 and a._pending is None and a.action == "wait"
    clock.now += 1
    a._watch_danger(picture())
    assert not a.danger.held and "get away" in a._foot_event


@pytest.mark.parametrize("dry, button", ((True, "X"), (False, "")))
def test_nothing_in_a_dry_run_or_an_unknown_game(monkeypatch, dry, button):
    a, clock, _ = make(monkeypatch)
    a.pad.dry_run, a.cfg.struggle_button = dry, button
    a._watch_danger(picture(prompt=True, bar=RED))
    assert not a.danger.held and not a.danger.wanted


def test_the_ai_is_told_about_the_police(monkeypatch):
    a, clock, _ = make(monkeypatch)
    for i in range(12):
        clock.now += 0.2
        a._watch_danger(picture(bar=(RED, BLUE)[i % 2]))
    assert a.danger.wanted and "police" in a._foot_event
    assert not a._not_needed(picture(), clock.now, 1.0)
    feed(a, decision(action="autodrive"))
    assert a.action == "follow_gps"


@pytest.mark.parametrize("hazards, wanted, allowed, action", (
    (["hostile_npc"], False, True, "fight"), ([], False, True, "sprint"),
    (["hostile_npc"], True, True, "sprint"), (["hostile_npc"], False, False, "sprint")))
def test_when_it_fights(monkeypatch, hazards, wanted, allowed, action):
    a, clock, _ = make(monkeypatch, "wait", fight_back=allowed)
    a.danger.wanted = wanted
    feed(a, decision(action="fight", hazards_seen=hazards, hold_seconds=30))
    assert a.action == action
    if action == "fight":
        nothing = NS(found=False, error=0.0, distance=None)
        for _ in range(38):
            clock.now += 0.1
            a._apply(nothing, nothing, False, picture())
        assert a.pad.axes["lt"] == 1.0 and a.pad.taps.count("X") > 5 and "A" in a.pad.taps
        n = len(a.pad.taps)
        for _ in range(10):  # 4 s at most, then the AI looks again
            clock.now += 0.1
            a._apply(nothing, nothing, False, picture())
        assert a.pad.axes["lt"] == 0.0 and len(a.pad.taps) <= n + 1


def test_the_texts_and_settings():
    assert GAME_PROFILES["gta_vi"].struggle_button == "X" and not GAME_PROFILES["gta_v_enhanced"].struggle_button
    assert "- fight:" in SYSTEM_RULES_TEMPLATE
    on, off = BehaviourConfig().prompt_section(), BehaviourConfig(fight_back=False).prompt_section()
    assert "defend yourself" in on and "Do not use the fight action" in off
