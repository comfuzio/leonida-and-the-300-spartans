"""Jason and Lucia as a couple, in a dry run against a drawn game that reacts to the pad. What matters most: Square
without the L2 sign on the screen is a punch, so it must never be sent then."""

import copy
import random
import time
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import agent as agent_mod
import couple
import signs
from agent_base import COUPLE_ACTIONS, OFFER_S
from claude_brain import Action, system_rules
from controller import Controller
from defence import PROMPT, _icon, struggle_prompt
from couple import MENU, PERSON, WORDS, Couple, menu_words
from profiles import GAME_PROFILES
from test_agent_targets import decision, feed, make_agent
from test_signs import paste, scenery, seen_through_the_stream

FRAMES, READ = {}, {}
LOOK = signs.look  # for pictures that come only once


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


def write(f, text, x, y, side, grey=235, font=620, narrow=0.8, high=13.5):
    """Capitals beside the button at x, y (as in a picture 1024 wide), dark round the edge, like the game writes them."""
    page = np.zeros((120, 2000), np.uint8)
    cv2.putText(page, text, (30, 90), 255, cv2.FontFace("sans"), 70, font)
    bx, by, bw, bh = cv2.boundingRect(page)
    tall = np.zeros_like(page)
    cv2.putText(tall, "H", (30, 90), 255, cv2.FontFace("sans"), 70, font)
    k = high * 1.875 / 1.5 / cv2.boundingRect(tall)[3]
    ink = cv2.resize(page[by - 4:by + bh + 4, bx - 4:bx + bw + 4], None, fx=k * narrow, fy=k, interpolation=cv2.INTER_AREA)
    ink = cv2.copyMakeBorder(ink, 3, 3, 3, 3, cv2.BORDER_CONSTANT)
    h, w = ink.shape
    x0 = round(1.875 * (x - 16)) - w if side == "left" else round(1.875 * (x + 16))
    y0 = round(1.875 * y) - h // 2
    x0, ink = max(0, x0), ink[:, :1920 - max(0, x0)]
    part = f[y0:y0 + h, x0:x0 + ink.shape[1]]
    rim = cv2.dilate(ink, np.ones((3, 3), np.uint8)).astype(np.float32)[..., None] / 255
    a = ink.astype(np.float32)[..., None] / 255
    part[:] = (part * (1 - 0.7 * rim)) * (1 - a) + grey * a


# Every row of the menu as it was seen on a PS5: the button, its words, where they stand and how bright they are.
MEET, CHECK, BACKUP = ("Y", "MEET UP"), ("X", "CHECK IN"), ("Y", "CALL FOR BACKUP")
GREY = ("Y", "MEET UP", 120)
FOLLOW, TAKE = ("X", "FOLLOW ME"), ("Y", "SPLIT UP & TAKE")
DRIVE, SPLIT = ("A", "YOU DRIVE"), ("Y", "SPLIT UP")


def menu(*rows, seed=1, light=0.45, at=(520, 250), corner=(905, 452), faces=True, **look):
    """The open partner menu in a picture of 1920 x 1080."""
    f = scenery(seed, light)
    if faces:
        paste(f, "RB", 905, 530)
    for i, (button, text, *grey) in enumerate(rows):
        apart = (button, text) in (MEET, CHECK, BACKUP)
        x, y = (corner[0], corner[1] + 28 * i) if apart else (at[0], at[1] + 28 * i)
        paste(f, button, x, y)
        write(f, text, x, y, "left" if apart else "right", *(grey or (235,)), **look)
        if text.endswith("TAKE"):  # the little car
            cv2.rectangle(f, (round(1.875 * x) + 230, round(1.875 * y) - 6), (round(1.875 * x) + 256, round(1.875 * y) + 7), (235,) * 3, -1)
    if any(r in (FOLLOW, TAKE) for r in rows):
        write(f, "LUCIA", at[0] - 16, at[1] - 30, "right")
    return f


def picture(*names):
    """The game with these signs on the screen (drawn once)."""
    if names and isinstance(names[0], tuple):
        if names not in FRAMES:
            FRAMES[names] = signs.fit(menu(*names))
        return FRAMES[names]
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


APART, TOGETHER, IN_CAR = (MEET, CHECK), (DRIVE, SPLIT), (FOLLOW, TAKE)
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
        self.after = {}  # button -> the menu after it was pressed

    def signs(self):
        s = self.pad.state
        for b in s.buttons:
            self.menu = self.after.get(b, self.menu)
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
    ("partner_message", APART, "X"), ("partner_message", (BACKUP, CHECK), "X"), ("partner_message", (GREY, CHECK), "X"),
    ("partner_drive", TOGETHER, "A"), ("partner_split", TOGETHER, "Y"), ("partner_split", IN_CAR, "Y"),
    ("partner_switch", APART, "RB"), ("partner_switch", TOGETHER, "RB"), ("partner_switch", IN_CAR, "RB")))
def test_the_partner_menu(tmp_path, monkeypatch, action, menu, button):
    w = World(tmp_path, monkeypatch, menu)
    assert w.run(action) == ["DPAD_RIGHT", button]
    assert w.pressed[1][1] == menu and "is over" in w.agent._foot_event


@pytest.mark.parametrize("action, menu, told", (
    ("partner_message", TOGETHER, "together already"), ("partner_meet", TOGETHER, "together already"),
    ("partner_meet", IN_CAR, "together already"), ("partner_message", IN_CAR, "together already"),
    ("partner_meet", (GREY, CHECK), "is grey"), ("partner_drive", IN_CAR, "not what was wanted"),
    ("partner_drive", APART, "not with you"), ("partner_split", APART, "not with you"),
    ("partner_split", (BACKUP, CHECK), "not with you"),
    ("partner_message", (), "not recognised"), ("partner_message", ("X", "Y"), "not recognised"),
    ("partner_meet", ("X", "Y", "RB"), "not recognised"), ("partner_split", ("A", "Y", "RB"), "not recognised"),
    ("partner_meet", (("Y", "MEET US"), ("X", "CHECK OUT")), "not recognised"),
    ("partner_switch", ("A", "Y"), "not recognised")))
def test_the_menu_shows_something_else(tmp_path, monkeypatch, action, menu, told):
    w = World(tmp_path, monkeypatch, menu)
    assert w.run(action) == ["DPAD_RIGHT"]
    assert told in w.agent._foot_event and any("not done" in s for s in w.logs)


@pytest.mark.parametrize("then, ok, told", (((GREY, CHECK), True, "on the way"), (IN_CAR, True, "with you already"),
                                            (TOGETHER, True, "with you already"), (APART, False, "still offers it"),
                                            ((), True, "could not be read")))
def test_after_meet_up_it_looks_again_and_presses_nothing_more(tmp_path, monkeypatch, then, ok, told):
    """The partner may already stand beside the car, and then the same button would split them up."""
    w = World(tmp_path, monkeypatch, APART)
    w.after["Y"] = then
    assert w.run("partner_meet") == ["DPAD_RIGHT", "Y", "DPAD_RIGHT"]
    assert told in w.agent._foot_event and ("is over" in w.agent._foot_event) == ok


@pytest.mark.parametrize("then, pressed", ((APART, ["Y", "DPAD_RIGHT"]), ((BACKUP, CHECK), []), (IN_CAR, [])))
def test_a_weapon_is_put_away_before_meet_up(tmp_path, monkeypatch, then, pressed):
    """"Call for backup" is the same button, but the partner turns round again when there is no danger."""
    w = World(tmp_path, monkeypatch, (BACKUP, CHECK))
    w.after["LB"] = then
    assert w.run("partner_meet") == ["DPAD_RIGHT", "LB", "DPAD_RIGHT", *pressed]
    lb = next(s for s in w.pad.sent if "LB" in s.buttons)
    assert "DPAD_RIGHT" not in lb.buttons  # with the menu closed


def test_r1_comes_late_enough_and_is_held(tmp_path, monkeypatch):
    w, times = World(tmp_path, monkeypatch, APART), {}
    push = w.pad._push
    w.pad._push = lambda: (push(), [times.setdefault(b, [w.now, 0]).__setitem__(1, w.now) for b in w.pad.state.buttons])
    assert w.run("partner_switch") == ["DPAD_RIGHT", "RB"]
    assert times["RB"][0] - times["DPAD_RIGHT"][0] >= 0.8 and times["RB"][1] - times["RB"][0] >= 0.4


ROWS = {"apart": (MEET, CHECK), "weapon": (BACKUP, CHECK), "just split up": (GREY, CHECK), "in the car": (FOLLOW, TAKE),
        "on foot": (DRIVE, SPLIT), "nothing": ()}


@pytest.mark.parametrize("name", ROWS)
@pytest.mark.parametrize("light", (0.15, 0.45, 0.75))
def test_every_row_is_read(name, light):
    f = signs.fit(seen_through_the_stream(cv2.resize(menu(*ROWS[name], light=light), (1024, 576), interpolation=cv2.INTER_AREA), noise=3))
    words = menu_words(f, LOOK(f))
    # Grey letters before something just as bright cannot be read; then nothing is pressed.
    may_miss = {(*GREY[:2], False)} if light == 0.75 else set()
    there = {(r[0], r[1], len(r) < 3) for r in ROWS[name]}
    assert there - may_miss <= {(b, w.text, w.lit) for b, w in words.items()} <= there


def random_menu(rnd):
    """What stands there, and a picture of it: bad light, noise, compression, another size of the letters, and at times
    other words beside the same buttons, or buttons and words that do not belong together."""
    name = rnd.choice(list(ROWS))
    rows = list(ROWS[name])
    if rows and rnd.random() < 0.25:
        i = rnd.randrange(len(rows))
        rows[i] = rows[i][0], rnd.choice(("MEET", "SKIP", "CHECK OUT", "SPLIT", "FOLLOW", "GET IN", "HURRY UP", "TALK", "STAND UP"))
    elif rnd.random() < 0.15:
        rows = [(rnd.choice("AXY"), rnd.choice(list(WORDS))) for _ in range(2)]
    rnd.shuffle(rows)
    f = menu(*rows, seed=rnd.randrange(40), light=rnd.uniform(0.1, 1.0), at=(rnd.randint(120, 640), rnd.randint(120, 330)),
             corner=(905 + rnd.randint(-15, 15), 452 + rnd.randint(-25, 10)), faces=rnd.random() < 0.8,
             font=rnd.choice((450, 620, 750)), narrow=rnd.uniform(0.66, 1.0), high=rnd.uniform(11.5, 14.5))
    f = cv2.resize(f, rnd.choice(((1024, 576), (1024, 576), (1280, 720))), interpolation=cv2.INTER_AREA)
    noise = np.random.default_rng(rnd.randrange(10 ** 6)).normal(0, rnd.uniform(0, 14), f.shape[:2])[..., None]
    f = np.clip(f + noise, 0, 255).astype(np.uint8)
    return rows, signs.fit(cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(35, 95)])[1], 1))


@pytest.mark.parametrize("part", range(20))
def test_a_thousand_random_menus_give_no_wrong_press(part):
    rnd, right, could = random.Random(part), 0, 0
    for _ in range(50):
        rows, f = random_menu(rnd)
        there = {(r[0], r[1]): len(r) < 3 for r in rows}
        words = menu_words(f, LOOK(f))
        for button, w in words.items():
            assert there.get((button, w.text)) is w.lit, (rows, words)
        for what, (button, wanted) in MENU.items():  # what Leonida would press on this one picture
            w = words.get(button)
            if wanted and w is not None and w.lit and w.text in wanted:
                assert there.get((button, w.text)), (what, rows)
                right += 1
            could += any(there.get((button, t)) for t in wanted)
    assert right > 0.4 * could  # and it does not only do nothing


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
        n for n in (s if s and isinstance(s[0], tuple) else (*s, *rnd.choices(("X", "A", "Y", "heart", "RT"), k=1)))
        if rnd.random() < (0.95, 0.8)[seed % 2]))
    for _ in range(3):
        for what in (*PERSON, "partner_message"):
            w.run(what)
            w.now += 5
    for button, shown, l2 in w.pressed:
        if button == "X":
            sent += 1
            assert {"LT", "X", "heart"} <= set(shown) if l2 == 1.0 else CHECK in shown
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
