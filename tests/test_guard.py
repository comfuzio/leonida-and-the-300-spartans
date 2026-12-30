"""When Leonida works alone: it stops at the first sign of trouble, lets go of everything and pauses the game.
All of it in the pretended town of test_goals.py with a drawn pause menu; nothing was tried in the real game."""

import cv2
import numpy as np
import pytest
import test_savegame
from test_copilot import FakeReader
from test_goals import GTA, MARKER, Town

from capture import resize_max_width
from controller import PadState
from copilot import PadInfo, PlayerWatch
from goal_list import GoalList, Step
from goals import understand
from guard import BLACK_LONG_S, PAD_S, PICTURE_S, Guard, Park

GAME = test_savegame.Menu().world


def words(text, colour=(60, 60, 200)):
    f = GAME.copy()
    cv2.putText(f, text, (420, 390), colour, cv2.FontFace("sans"), 90, 800)
    return f


# ------------------------------------------------------------------ when to stop
def watch(seconds, frame=lambda t: GAME, still_s=0.0, **kw):
    g, t = Guard(still_s), 0.0
    while t < seconds:
        why = g.update(frame(t), t, **kw)
        if why:
            return t, why
        t += 0.1
    return None


@pytest.mark.parametrize("kw, after, why", (
    (dict(frame=lambda t: None), PICTURE_S, "no picture"), (dict(blind="still"), PICTURE_S, "no picture"),
    (dict(blind="black"), BLACK_LONG_S, "black"), (dict(no_pad=True), PAD_S, "controller"), (dict(wanted=True), 0, "police"),
    (dict(frame=lambda t: words("WASTED")), 0.5, "Wasted"), (dict(frame=lambda t: words("BUSTED", (240, 240, 240))), 0.5, "Busted"),
    (dict(still_s=30), 30, "nothing has changed")), ids=("gone", "still", "black", "pad", "police", "wasted", "busted", "unchanged"))
def test_why_it_stops(kw, after, why):
    t, said = watch(60, **kw)
    assert why in said and after - 0.2 <= t <= after + 1.5


@pytest.mark.parametrize("frame", (lambda t: words("MISSION PASSED"), lambda t: words("WASTED") if t < 0.05 else GAME,
                                   lambda t: None if t % 7 < 6 else GAME), ids=("another word", "one picture", "short gaps"))
def test_what_does_not_stop_it(frame):
    assert watch(30, frame) is None


def test_a_small_clock_is_nothing_and_a_slow_walk_is_something():
    def clock(t):
        f = GAME.copy()
        f[10:30, 10:60] = int(t * 40) % 200
        return f
    assert "nothing" in watch(60, clock, still_s=30)[1]
    assert watch(60, lambda t: np.roll(GAME, int(t * 6), 1), still_s=30) is None


# ------------------------------------------------------------------ pausing
def park(shows, seconds=100, lost=False, opens=True, able=lambda t: True):
    """``shows(t)`` -> "map", "menu", "", or None for no picture -> (the Park, when Options was pressed)."""
    menu = test_savegame.Menu(start=0)
    menu.tap("START")
    pictures = {"menu": menu.picture(), "map": GAME, "": GAME * 0 + 90}
    p, t, pressed = Park(0.0, lost), 0.0, []
    while not p.done and t < seconds:
        what = shows(t)
        if pressed and opens and t > pressed[0] + 0.3:
            what = "menu"
        if p.update(pictures.get(what), t, True, what == "map", able(t)):
            assert what == "map"
            pressed.append(t)
        t += 0.1
    return p, pressed


def test_it_pauses_when_the_minimap_is_back():
    p, pressed = park(lambda t: "map" if t > 12 else "")
    assert p.ok and len(pressed) == 1 and 12.6 < pressed[0] < 13.2


@pytest.mark.parametrize("shows, lost", ((lambda t: "", False), (lambda t: None, True), (lambda t: "map" if t % 1 < 0.5 else "", False)), ids=("no minimap", "no picture", "flickers"))
def test_without_a_sure_picture_nothing_is_pressed(shows, lost):
    p, pressed = park(shows, 1000, lost)
    assert p.done and not p.ok and not pressed and "nothing was pressed" in p.why


def test_an_open_menu_is_left_alone():
    p, pressed = park(lambda t: "menu")
    assert p.ok and not pressed


def test_a_menu_that_never_opens():
    p, pressed = park(lambda t: "map", opens=False)
    assert not p.ok and len(pressed) == 2


def test_not_while_the_controller_is_gone():
    p, pressed = park(lambda t: "map", able=lambda t: t > 30, lost=True)
    assert p.ok and pressed[0] > 30


# ------------------------------------------------------------------ in the loop
class Street(Town):
    """The pretended town with a pause menu behind Options."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.game, self.down, self.drawn = test_savegame.Menu(), set(), None
        self.gone = False

    def grab(self):
        now = set(self.pad.state.buttons)
        for b in now - self.down:
            if self.game.at != "game" or b == "START":
                self.game.tap(b)
        self.down = now
        if self.game.at == "game":
            f = super().grab()
            return None if self.gone else f
        self.moved = self.clock.now
        self.n += 1
        self.each(self)
        self.frame_t = self.clock.now
        self.drawn = resize_max_width(self.game.picture()) if self.drawn is None else self.drawn
        self.frame = self.drawn
        return self.frame


@pytest.fixture
def street(tmp_path):
    made = []

    def make(goal=MARKER, fault=None, at=6.0, goals=None, **kw):
        def each(t):
            if t.clock.now - t.began > at:
                fault(t, t.clock.now - t.began - at)
            if t.a.paused and t.ended is None:
                t.ended = t.clock.now
            if t.ended is not None and t.clock.now > t.ended + 5 or t.clock.now - t.began > 2000:
                t.a.stop()
        t = Street(tmp_path, goal, each=each, **kw)
        t.began, t.ended = t.clock.now, None
        t.a.goals, t.a._understand = goals, lambda text: understand(text, GTA)
        made.append(t)
        return t
    yield make
    for t in reversed(made):
        t.close_all()


def shown(what, until=5.0):
    return lambda t, s: setattr(t, "shown", what if s < until else "road")


def gone(t, s):
    t.gone = s < 12


def broken(t, s):
    t.driver.broken = s < 10


FAULTS = {"police": (shown("police", 30), "police"), "black": (shown("black", 30), "black"), "gone": (gone, "no picture"),
          "controller": (broken, "controller")}


@pytest.mark.parametrize("in_list", (False, True), ids=("one goal", "a list"))
@pytest.mark.parametrize("what", FAULTS)
def test_it_stops_and_pauses_the_game(street, what, in_list):
    fault, why = FAULTS[what]
    g = None
    if in_list:
        g = GoalList([Step("Go to my marker"), Step("Go to my marker")])
        g.begin()
    t = street(fault=fault, goals=g)
    t.run()
    s = t.pad.state
    assert any(x.startswith("STOPPED") and why in x for x in t.logs), t.logs[-6:]
    assert t.a.paused and t.game.pressed == ["START"], t.logs[-4:]
    assert any("game is paused" in x or "should be paused" in x for x in t.logs)
    assert not s.buttons and s.lt == s.rt == s.lx == s.ly == 0.0 and not t.driver.held()
    assert g is None or why in g.stopped and g.at == 0 and [h.ok for h in g.history] == [False]


def test_nothing_moves(street, monkeypatch):
    t = street(fault=lambda t, s: None, still_s=20.0)
    monkeypatch.setattr(t, "world", lambda: None)  # it presses the gas, and nothing happens
    t.a.stuck.update = lambda *_a, **_k: False
    t.run()
    assert any("nothing has changed" in x for x in t.logs) and t.game.pressed == ["START"]


@pytest.mark.parametrize("before", (False, True), ids=("driving", "while it waits to pause"))
def test_the_player_takes_over(street, before):
    def fault(t, s):
        if before and s < 3:
            t.shown = "black"
            t.a.guard._black_t = -1e9
        else:
            t.shown = "road"
            t.copilot.player_has_control = True
    t = street(fault=fault)
    t.run()
    assert t.a.paused and not t.game.pressed and any("you took the controller" in x or "STOPPED" in x for x in t.logs)
    assert not t.pad.state.buttons and t.pad.state.rt == 0.0


def test_resume_begins_the_same_goal_again(street):
    g = GoalList([Step("Go to my marker")])
    g.begin()
    seen = []

    def fault(t, s):
        t.copilot.player_has_control = s < 1
        if t.a.paused and not seen and s > 2:
            seen.append(1)
            t.a.set_paused(False)
            t.ended = None
        if not seen:
            t.ended = None
    t = street(fault=fault, goals=g)
    t.run()
    assert [h.ok for h in g.history] == [False, True] and g.finished


def test_resume_after_the_police_have_gone(street):
    """The bar from before the pause is old: it must not stop the list again at once."""
    g = GoalList([Step("Go to my marker")])
    g.begin()
    when = {}

    def fault(t, s):
        t.shown = "police" if s < 3 else "road"
        if t.a.paused and "paused" not in when:
            when["paused"] = s
        if "resumed" not in when:
            t.ended = None
            if "paused" in when and s > when["paused"] + 20:
                when["resumed"] = s
                t.game.at = "game"
                t.a.set_paused(False)
    t = street(fault=fault, goals=g)
    t.run()
    assert [h.ok for h in g.history] == [False, True] and g.finished, t.logs[-6:]
    assert sum(x.startswith("STOPPED") for x in t.logs) == 1


# ------------------------------------------------------------------ the player's own controller
def test_only_the_players_controller_is_watched():
    import time
    world = {"pads": [PadInfo(1, "Mine")], "states": {1: PadState()}}
    said = []
    w = PlayerWatch(said.append, reader_factory=lambda: FakeReader(world))
    w.start()
    try:
        assert w.ready.wait(2)
        w.expect_virtual_pad()
        world["states"][2] = PadState(buttons={"A"})
        world["pads"].append(PadInfo(2, "Leonida's"))
        time.sleep(1.2)
        assert not w.player_has_control and "Mine" in said[0] and len(said) == 1
        world["states"][1] = PadState(buttons={"B"})
        time.sleep(0.2)
        assert w.player_has_control and len(said) == 1
    finally:
        w.stop()


def test_the_window_watches_only_without_ai(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import app
    import window_pad
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(app.MainWindow, "_start_preview", lambda self: None)
    monkeypatch.setattr(app, "QSettings", lambda *a: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(window_pad, "PlayerWatch", lambda log: PlayerWatch(log, lambda: FakeReader({"pads": [], "states": {}})))
    w = app.MainWindow()
    try:
        w._watch_player(True)
        assert w.player_watch is not None and w.copilot is None
        w.on_agent_stopped()
        assert w.player_watch is None
        monkeypatch.setattr(window_pad, "PlayerWatch", lambda log: PlayerWatch(log, lambda: 1 / 0))
        w._watch_player(True)
        assert w.player_watch is None or w.player_watch.error
        w.gl_still.setValue(5)
        assert w.settings.value("goals_still_min", 0, type=int) == 5
    finally:
        w.close()
