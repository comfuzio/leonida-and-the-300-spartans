"""Jason and Lucia as a couple, in a dry run against a drawn game that reacts to the pad. What matters most: Square
without the L2 sign on the screen is a punch, so it must never be sent then."""

import copy
import random
import time
from types import SimpleNamespace as NS

import pytest

import agent as agent_mod
import couple
import signs
from agent import COUPLE_ACTIONS, OFFER_S
from claude_brain import Action, system_rules
from controller import Controller
from defence import PROMPT, _icon, struggle_prompt
from couple import MENU, PERSON, Couple
from profiles import GAME_PROFILES
from test_agent_targets import decision, feed, make_agent
from test_signs import paste, scenery

FRAMES, READ = {}, {}


@pytest.fixture(autouse=True)
def read_every_picture_once(monkeypatch):
    """The same few pictures come thousands of times here."""
    for name in ("look", "beside"):
        def once(f, where, name=name, real=getattr(signs, name)):
            key = name, id(f), where
            if key not in READ:
                READ[key] = f, real(f, where)
            return copy.deepcopy(READ[key][1])
        monkeypatch.setattr(signs, name, once)


def picture(*names):
    """The game with these signs on the screen (drawn once)."""
    key = tuple(sorted(names))
    if key not in FRAMES:
        f = scenery()
        for n in key:
            where = {"LT": (760, 380), "heart": (790, 407), "RB": (520, 330), "A": (760, 444), "Y": (760, 476), "RT": (760, 508)}
            if n == "X":  # the measured one, with its ring: defence.py knows it too
                icon = _icon(1.875)
                f[750:750 + len(icon), 1400:1400 + len(icon)] = icon[..., None]
            else:
                paste(f, n, *where[n])
        FRAMES[key] = signs.fit(f)
    return FRAMES[key]


APART, TOGETHER = ("X", "Y", "RB"), ("A", "Y", "RB")
LIST = ("LT", "X", "heart", "A", "RT")


class DryPad(Controller):
    """The real controller in a dry run; keeps every state that would have been sent."""

    def __init__(self):
        super().__init__(dry_run=True)
        self.sent = []

    def _push(self):
        self.sent.append(self._state.copy())


class World:
    """Shows the menu while D-pad right is down and the list while L2 is down. ``spoil``: changes the signs."""

    def __init__(self, tmp_path, monkeypatch, menu=APART, near=True, spoil=None):
        self.agent, self.logs, *_ = make_agent(tmp_path)
        self.agent.cfg.couple = True
        self.pad = self.agent.pad = DryPad()
        self.pad.dry_run = False  # else it does not even start; there is still no real pad to send to
        self.now = 100.0
        monkeypatch.setattr(agent_mod.time, "monotonic", lambda: self.now)
        self.menu, self.near, self.spoil = menu, near, spoil
        self.pressed = []  # button, signs in the picture it was pressed on, L2 at that moment
        self.shown = ()

    def signs(self):
        s = self.pad.state
        if "DPAD_RIGHT" in s.buttons:
            return self.menu
        if s.lt > 0.5 and self.near:
            return LIST
        return ("LT",) if self.near else ()

    def step(self, dt=0.05, fresh=True):
        a, before = self.agent, self.pad.state.buttons
        self.pad.tick()
        if fresh:
            self.shown = self.signs() if self.spoil is None else self.spoil(self.signs())
        n = len(self.pad.sent)
        nothing = NS(found=False, error=0.0)
        a._task_on(picture(*self.shown), fresh, nothing, nothing)
        for s in self.pad.sent[n:]:
            for b in s.buttons - before:
                self.pressed.append((b, self.shown, s.lt))
            before = s.buttons
        self.now += dt

    def run(self, action, **kw):
        feed(self.agent, decision(action=action, **{"hold_seconds": 3, **kw}))
        end = self.now + 30
        while self.agent.task is not None and self.now < end:
            self.step()
        assert self.agent.task is None, "it never ends"
        s = self.pad.state
        assert not s.buttons and s.lt == s.rt == s.lx == s.ly == 0.0 and self.agent.action == "wait"
        return [b for b, *_ in self.pressed]


@pytest.mark.parametrize("action, menu, button", (
    ("partner_message", APART, "X"), ("partner_meet", APART, "Y"), ("partner_switch", APART, "RB"),
    ("partner_drive", TOGETHER, "A"), ("partner_split", TOGETHER, "Y"), ("partner_switch", TOGETHER, "RB")))
def test_the_partner_menu(tmp_path, monkeypatch, action, menu, button):
    w = World(tmp_path, monkeypatch, menu)
    assert w.run(action) == ["DPAD_RIGHT", button]
    assert w.pressed[1][1] == menu and "is over" in w.agent._foot_event


@pytest.mark.parametrize("action, menu, told", (
    ("partner_message", TOGETHER, "together already"), ("partner_meet", TOGETHER, "together already"),
    ("partner_drive", APART, "not with you"), ("partner_split", APART, "not with you"),
    ("partner_message", (), "not recognised"), ("partner_message", ("X",), "not recognised"),
    ("partner_switch", ("A", "Y"), "not recognised")))
def test_the_menu_shows_something_else(tmp_path, monkeypatch, action, menu, told):
    w = World(tmp_path, monkeypatch, menu)
    assert w.run(action) == ["DPAD_RIGHT"]
    assert told in w.agent._foot_event and any("not done" in s for s in w.logs)


def test_signs_that_were_there_before_are_not_the_menu(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, spoil=lambda s: APART)
    assert w.run("partner_message") == [] and "already on the screen" in w.agent._foot_event


@pytest.mark.parametrize("action, button", (("partner_kiss", "X"), ("partner_chat", "A")))
def test_beside_the_partner(tmp_path, monkeypatch, action, button):
    w = World(tmp_path, monkeypatch)
    assert w.run(action) == [button]
    assert w.pressed == [(button, LIST, 1.0)]
    down = [s for s in w.pad.sent if button in s.buttons]
    assert down and all(s.lt == 1.0 for s in down)
    last = max(i for i, s in enumerate(w.pad.sent) if button in s.buttons)
    assert w.pad.sent[last + 1].lt == 1.0  # L2 is let go after the button, never before


def test_holding_hands(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    assert w.run("partner_hands", hold_seconds=5, stick_x=0.5, stick_y=0.8) == []
    seq = [(s.lt > 0, s.rt > 0, s.ly > 0) for s in w.pad.sent]
    steps = [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]
    both, walk = steps.index((True, True, False)), steps.index((False, True, True))
    assert steps[both - 1] == (True, False, False) and walk == both + 1 and steps[walk + 1] == (False, False, False)
    walking = [s for s in w.pad.sent if s.ly > 0]
    assert 90 <= len(walking) <= 110 and all(s.rt == 1.0 and s.lx == 0.5 for s in walking)


@pytest.mark.parametrize("missing", ("LT", "X", "heart"))
def test_no_kiss_without_every_sign(tmp_path, monkeypatch, missing):
    w = World(tmp_path, monkeypatch, spoil=lambda s: tuple(n for n in s if n != missing))
    assert w.run("partner_kiss") == []
    assert "nothing was pressed" in w.agent._foot_event
    if missing == "LT":  # L2 would take a weapon out
        assert all(s.lt == 0.0 for s in w.pad.sent)


def test_the_sign_goes_away_while_l2_is_down(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, spoil=lambda s: ("LT",) if s == ("LT",) else ())
    assert w.run("partner_kiss") == [] and "went away" in w.agent._foot_event


def test_an_old_picture_never_leads_to_a_press(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    feed(w.agent, decision(action="partner_kiss"))
    while w.agent.task._step != w.agent.task._list:
        w.step()
    w.step()  # the list is there in one picture, then the video hangs
    while w.agent.task is not None:
        w.step(fresh=False)
    assert "X" in w.shown and w.pressed == []


@pytest.mark.parametrize("seed", range(6))
def test_square_is_never_sent_without_the_l2_sign(tmp_path, monkeypatch, seed):
    """Signs flicker, vanish and appear at random; every Square has to be on a picture with L2 and Square, or
    on the open partner menu with Square and Triangle."""
    rnd, sent = random.Random(seed), 0
    w = World(tmp_path, monkeypatch, spoil=lambda s: tuple(
        n for n in (*s, *rnd.choices(("X", "A", "Y", "heart", "RT"), k=1)) if rnd.random() < (0.95, 0.8)[seed % 2]))
    for _ in range(3):
        for what in (*PERSON, "partner_message"):
            w.run(what)
            w.now += 5
    for button, shown, l2 in w.pressed:
        if button == "X":
            sent += 1
            assert {"LT", "X", "heart"} <= set(shown) if l2 == 1.0 else {"X", "Y"} <= set(shown) and "A" not in shown
    assert all(s.lt == 1.0 or "DPAD_RIGHT" in s.buttons for s in w.pad.sent if "X" in s.buttons)
    assert seed % 2 or sent  # it does kiss when the signs are good enough


def test_the_square_of_a_kiss_is_not_mistaken_for_a_struggle(tmp_path, monkeypatch):
    """After a grab, defence.py presses Square quickly whenever it sees that sign: beside the partner, punches."""
    w = World(tmp_path, monkeypatch)
    a = w.agent
    a.cfg.struggle_button = "X"
    monkeypatch.setattr(w.pad, "dry_run", False)  # else nobody looks; it still has no real pad to send to
    assert w.pad._pad is None and w.pad._viiper is None
    assert struggle_prompt(picture(*LIST)) > PROMPT
    a.danger._prompt_t = w.now - 5  # somebody was shaken off five seconds ago
    assert w.run("partner_kiss") == ["X"] and not a.danger.held
    a._watch_danger(picture(*LIST))  # the picture is late: the sign is still there
    assert not a.danger.held
    w.now += OFFER_S + 0.1
    a._watch_danger(picture("X"))
    assert a.danger.held  # and later it is a struggle again


def begun(w, action="partner_kiss"):
    feed(w.agent, decision(action=action))
    while not (w.pad.state.lt or w.pad.state.buttons):
        w.step()
    return w.agent


@pytest.mark.parametrize("how", ("emergency", "pause", "stop", "grab", "police", "no picture"))
@pytest.mark.parametrize("action", ("partner_kiss", "partner_message"))
def test_every_way_of_stopping_lets_go(tmp_path, monkeypatch, how, action):
    w = World(tmp_path, monkeypatch)
    a = begun(w, action)
    if how in ("grab", "police"):
        def event(*_a, **_k):
            a.danger.held, a.danger.wanted = how == "grab", how == "police"
            return "held" if how == "grab" else "police"
        monkeypatch.setattr(a.danger, "update", event)
        a.cfg.struggle_button = "X"
        monkeypatch.setattr(w.pad, "dry_run", False)
        w.step()
    elif how == "no picture":
        w.pad.release_all()
        a._drop_task()
        assert "picture" in a._foot_event
    else:
        {"emergency": a.emergency, "pause": lambda: a.set_paused(True), "stop": a.stop}[how]()
    s = w.pad.state
    assert a.task is None and a.action == "wait" and not s.buttons and s.lt == s.rt == 0.0
    n = len(w.pad.sent)
    w.step()
    assert len(w.pad.sent) == n
    if how == "pause":  # and it can be done again afterwards
        a.set_paused(False)
        w.pressed.clear()
        assert w.run(action)[-1] == "X"


def test_the_loop_hands_over_and_a_takeover_ends_it(tmp_path, monkeypatch):
    a, logs, *_ = make_agent(tmp_path)
    a.pad, a.copilot = DryPad(), NS(player_has_control=False)
    a._capture = NS(crop=None, source_name="test", backend="none", close=lambda: None, grab=lambda: picture("LT"))
    a.brain.usage = NS(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    monkeypatch.setattr(a, "_maybe_plan", lambda *x: None)  # no AI
    monkeypatch.setattr(couple, "LIST_S", 60.0)
    a.start()

    def wait(for_):
        end = time.monotonic() + 15
        while not for_() and time.monotonic() < end:
            time.sleep(0.01)
        assert for_()
    a.action, a.task = "partner_kiss", Couple("partner_kiss", time.monotonic() + 5)
    wait(lambda: a.pad.state.lt == 1.0)
    a.copilot.player_has_control = True
    wait(lambda: a.task is None)
    a.stop()
    assert a.pad.state.lt == 0.0 and not any("X" in s.buttons for s in a.pad.sent) and not any("ERROR" in s for s in logs)


@pytest.mark.parametrize("spoil", ("game", "police", "enemy", "car"))
def test_when_it_is_not_started(tmp_path, monkeypatch, spoil):
    w = World(tmp_path, monkeypatch)
    w.agent.cfg.couple = spoil != "game"
    w.agent.danger.wanted = spoil == "police"
    feed(w.agent, decision(action="partner_hands", hazards_seen={"enemy": ["hostile_npc"], "car": ["vehicle"]}.get(spoil, [])))
    assert w.agent.task is None and w.agent.action == "wait" and any("No partner_hands" in s for s in w.logs)


def test_switching_changes_who_is_played(tmp_path, monkeypatch):
    from behaviours import BehaviourConfig, Character
    w = World(tmp_path, monkeypatch)
    w.agent.behaviour = BehaviourConfig(characters=[Character("Jason"), Character("Lucia")], current_character="Jason")
    w.run("partner_switch")
    assert w.agent.behaviour.current_character == "Lucia"


def test_only_gta_vi_and_the_ai_is_told():
    from typing import get_args
    assert [k for k, g in GAME_PROFILES.items() if g.couple] == ["gta_vi"]
    rules = system_rules("l", "BACK", "x")
    assert "partner_available" in rules and all(a in rules and a in get_args(Action) for a in (*MENU, *PERSON))
    assert set(COUPLE_ACTIONS) == {*MENU, *PERSON}
