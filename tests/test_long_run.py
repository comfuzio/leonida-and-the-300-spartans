"""Hours without a break, and Stop at every moment: nothing grows, nothing stays pressed. The driver library below
controller.py is pretended, so what counts here is what a console would see."""

import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import crashlog  # noqa: E402
import viiper_pad  # noqa: E402
from controller import Controller, PadState  # noqa: E402
from copilot import Copilot, PadInfo  # noqa: E402
from learned import LearnedSteps  # noqa: E402
from long_run import ACTIONS, Sim, decision, long_run  # noqa: E402
from claude_brain import Decision  # noqa: E402
from test_couple import LIST, picture  # noqa: E402
from test_signs import paste, scenery  # noqa: E402
from test_viiper import FakeViiper  # noqa: E402

# What the AI says so that something is pressed for a while.
SAY = {"interact": dict(button="A", hold_seconds=2), "talk": dict(button="Y"), "fight": dict(hazards_seen=["hostile_npc"]),
       "map_cursor": dict(stick_x=0.7, zoom=0.5), "look": dict(stick_x=0.6, stick_y=0.4), "walk": dict(stick_y=1),
       "unstuck_reverse": dict(hold_seconds=3)}
NOTHING = {"wait", "complete"}  # these press nothing
PARTNER, WORKOUTS = ("partner_kiss", "partner_chat", "partner_hands"), ("bench_press", "kettlebell")


def gym():
    f = scenery()
    paste(f, "Y", 760, 476)
    paste(f, "heart", 792, 473)
    return f


@pytest.fixture
def sim(tmp_path):
    made = []

    def make(answer="follow_gps", each=lambda s: None, **kw):
        said = None
        if isinstance(answer, str):
            said = decision(**{"action": answer, "hold_seconds": 6, **SAY.get(answer, {})})
            answer = lambda _b: said.model_copy(deep=True)  # noqa: E731
        made.append(Sim(tmp_path, answer, each, **kw))
        if isinstance(said, Decision) and said.action in PARTNER + WORKOUTS:  # these press nothing without their signs
            made[-1].pictures = {**made[-1].pictures, "signs": [gym() if said.action in WORKOUTS else picture(*LIST)]}
            made[-1].shown = "signs"
        return made[-1]
    yield make
    for s in made:
        s.close_all()


def stop(s):
    s.a.stop()


def nothing_pressed_any_more(s):
    """Not now, and not by a timer that is still running."""
    assert s.driver.held() == {}
    pressed = []
    s.driver.after = lambda: pressed.append(s.driver.held()) if s.driver.held() else None
    for _ in range(50):
        s.clock.now += 0.1
        s.pad.tick()
    time.sleep(0.02)
    assert s.driver.held() == {} and not pressed and s.pad.state == PadState()


def when(cond, do, after=0.0):
    """``do`` right behind the first press for which ``cond`` holds, in the middle of the round; or ``after`` seconds
    later, between two rounds."""
    seen = NS(t=None, done=False)

    def now(s):
        if not seen.done:
            seen.done = True
            do(s)

    def watch(s):
        s.driver.after = lambda: pressed(s)
        if seen.t is not None and s.clock.now >= seen.t + after:
            now(s)
        if s.clock.now > 1040:
            s.a.stop()

    def pressed(s):
        if seen.t is None and s.driver.held() and cond(s):
            seen.t = s.clock.now
            if not after:
                now(s)
    watch.seen = seen
    return watch


# --------------------------------------------------------------------- the hours
def test_a_quarter_of_an_hour_of_trouble(tmp_path):
    r = long_run(tmp_path, hours=0.25, rows=2, memory=False)
    assert not r["wrong"] and not r["crashed"] and not r["held"]
    first, last = r["table"]
    assert last["threads"] == first["threads"] and last["handles"] <= first["handles"] + 8
    assert last["calls"] > first["calls"] and last["log kB"] < 200
    assert last["objects"] < first["objects"] + 2000


# ------------------------------------------------------------ Stop during every action
@pytest.mark.parametrize("after", (0.0, 0.6, 1.3))
@pytest.mark.parametrize("action", [a for a in ACTIONS if a not in NOTHING])
def test_stop_during_an_action(sim, action, after):
    each = when(lambda s: s.a.action == action or action == "autodrive", stop, after)
    s = sim(action, each)
    s.run()
    assert each.seen.done and not any("crashed" in x or "ERROR" in x for x in s.logs)
    nothing_pressed_any_more(s)


@pytest.mark.parametrize("action", sorted(NOTHING))
def test_these_press_nothing(sim, action):
    s = sim(action, lambda s: s.clock.now > 1010 and s.a.stop())
    s.driver.after = lambda: s.driver.held() and pytest.fail(str(s.driver.held()))
    s.run()
    nothing_pressed_any_more(s)


@pytest.mark.parametrize("do", (lambda a: a.set_paused(True), lambda a: a.emergency()), ids=("pause", "emergency"))
@pytest.mark.parametrize("action", [a for a in ACTIONS if a not in NOTHING])
def test_pause_during_an_action(sim, action, do):
    """Pressed in the middle of a round; the pad must be free before the next one."""
    held = []
    first = when(lambda s: s.a.action == action or action == "autodrive", lambda s: do(s.a))

    def each(s):
        first(s)
        if first.seen.done:
            held.append(s.driver.held())
            if len(held) > 50:
                s.a.stop()
    s = sim(action, each)
    s.run()
    assert len(held) > 50 and not any(held)


def macro(*held):
    return lambda s: s.a._macro_held == list(held) and set(held) <= s.driver.buttons


def shows(name):
    def begin(s):
        s.shown = name
    return begin


def lose_the_camera(s):
    s.bars_until = 0.0 if s.a.autodriving and s.a._autodrive_engaged else s.bars_until


SITUATIONS = {
    "autodrive, first button": ("autodrive", lambda s: s.driver.buttons == {"DPAD_DOWN"}, None),
    "autodrive, two buttons": ("autodrive", lambda s: s.driver.buttons == {"DPAD_DOWN", "START"}, None),
    "autodrive, last button": ("autodrive", lambda s: s.driver.buttons == {"B"}, None),
    "handbrake after autodrive": ("autodrive", lambda s: "RB" in s.driver.buttons, lose_the_camera),
    "reversing by itself": ("follow_gps", lambda s: s.driver.axes["lt"] == 0.9,
                            lambda s: s.clock.now > 1008 and s.clock.now < 1009 and setattr(
                                s.a, "_unstuck_until", s.clock.now + 1.5)),
    "being held": ("follow_gps", lambda s: "X" in s.driver.buttons, lambda s: s.clock.now > 1008 and shows("grabbed")(s)),
    "switching the character": ("wait", lambda s: "DPAD_LEFT" in s.driver.buttons, lambda s: s.n == 100 and s.a._press(
        (("DPAD_LEFT", 1.0), ("A", 0.2)), "switch")),
}


@pytest.mark.parametrize("after", (0.0, 0.05))
@pytest.mark.parametrize("name", SITUATIONS)
def test_stop_in_the_middle_of(sim, name, after):
    action, cond, also = SITUATIONS[name]
    each = when(cond, stop, after)

    def both(s):
        each(s)
        if also is not None and not each.seen.done:
            also(s)
    s = sim(action, both)
    s.run()
    assert each.seen.done
    nothing_pressed_any_more(s)


@pytest.mark.parametrize("action", ("follow_gps", "fight", "interact", "scan", "wheelie", "talk"))
def test_stop_from_another_thread(sim, action):
    s = sim(action)
    s.a._thread = t = threading.Thread(target=s.run)
    t.start()
    end = time.monotonic() + 5
    while s.a.action != action and time.monotonic() < end:
        time.sleep(0.001)
    s.a.stop()
    assert not t.is_alive()
    nothing_pressed_any_more(s)


def test_after_a_pause_the_talk_button_is_not_pressed_late(sim):
    def each(s):
        if s.a.action == "talk" and s.clock.now - s.a._action_start > 0.5 and not s.a.paused and s.clock.now < 1020:
            s.a.set_paused(True)
        if s.a.paused and s.clock.now > 1030:
            s.brain.answer = lambda _b: decision()
            s.a.set_paused(False)
        if s.clock.now > 1040:
            s.a.stop()
    s = sim("talk", each)
    s.run()
    assert "Y" not in s.driver.longest


# ------------------------------------------------------------------ something breaks
@pytest.mark.parametrize("where", ("_measure", "_watch_picture", "_apply"))
@pytest.mark.parametrize("action", ("follow_gps", "fight", "interact"))
def test_an_exception_in_the_loop(sim, action, where):
    s = sim(action)
    stopped = []
    s.a.cb.stopped = lambda: stopped.append(1)

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    def broken_close():
        raise OSError("no such device")
    s.close = broken_close  # the camera makes trouble as well
    s.each = when(lambda s: s.a.action == action, lambda s: setattr(s.a, where, boom))
    s.run()
    assert any("ERROR in reflex loop" in x for x in s.logs) and stopped == [1]
    assert s.a._pool.real._shutdown and s.a._look_pool.real._shutdown
    nothing_pressed_any_more(s)


def test_an_exception_in_the_planner_and_no_network(sim):
    """It drives on, asks less and less often, and Stop works as always."""
    good = [decision(action="follow_gps")] * 2

    def answer(b):
        return good.pop() if good else RuntimeError("boom") if len(b.asked) % 2 else None
    s = sim(answer, lambda s: s.clock.now > 1000 + 1800 and s.a.stop(), coarse=True, save_calls=False)
    s.run()
    gaps = [b - a for a, b in zip(s.brain.asked, s.brain.asked[1:])]
    assert len(gaps) < 50 and gaps[-1] >= 60  # with an attempt every 6 s it would be 300
    assert "rt" in s.driver.axes and not any("loop crashed" in x or "ERROR" in x for x in s.logs)
    nothing_pressed_any_more(s)


@pytest.mark.parametrize("action", ("follow_gps", "fight", "interact", "sprint"))
def test_the_driver_fails_during_stop_and_comes_back(sim, action):
    """The console still sees what was pressed last: it is let go as soon as the driver takes something again."""
    def fail_and_stop(s):
        s.driver.broken = True
        s.pad.tap("X")  # finds out
        s.a.stop()
    s = sim(action, when(lambda s: s.a.action == action, fail_and_stop))
    s.run()
    assert s.pad.lost and s.driver.held()
    s.driver.broken = False
    end = time.monotonic() + 5
    while s.pad.lost and time.monotonic() < end:
        time.sleep(0.002)
    assert not s.pad.lost and s.pad.error is None
    nothing_pressed_any_more(s)


def test_without_a_controller_it_waits_and_asks_nobody(sim):
    asked = []

    def each(s):
        t = s.clock.now - 1000
        s.driver.broken = 20 < t < 320
        if t >= 320:  # its thread tries again on the real clock
            end = time.monotonic() + 5
            while s.pad.lost and time.monotonic() < end:
                time.sleep(0.002)
        if 30 < t < 320:
            asked.append(len(s.brain.asked))
        if t > 340:
            s.a.stop()
    s = sim("follow_gps", each, coarse=True, save_calls=False)
    s.keep_logs = True
    s.run()
    assert asked[0] == asked[-1] < len(s.brain.asked)
    assert sum("does not answer" in x for x in s.logs) == 1 == sum("controller is back" in x for x in s.logs)
    nothing_pressed_any_more(s)


def test_a_lost_picture_ends_a_button_sequence(sim):
    """After it the next button would come much too late: in GTA VI Circle alone removes the destination."""
    pressed = []

    def each(s):
        if s.shown == "road" and "START" in s.driver.buttons:
            s.shown, s.back = "gone", s.clock.now + 20
            s.brain.answer = lambda _b: decision()
        if s.shown == "gone" and s.clock.now > s.back:
            s.shown = "bars"
            s.driver.after = lambda: pressed.append(set(s.driver.buttons))
        if s.shown == "bars" and s.clock.now > s.back + 5 or s.clock.now > 1060:
            s.a.stop()
    s = sim("autodrive", each)
    s.run()
    assert pressed and not any("B" in p for p in pressed)


def test_an_answer_about_a_picture_from_long_ago_is_not_used(sim):
    def each(s):
        if s.brain.asked and s.shown == "road" and s.clock.now < 1050:
            s.shown = "gone"
        if s.clock.now > 1050:
            s.shown = "road"
            s.brain.answer = lambda _b: decision()
        if s.clock.now > 1060:
            s.a.stop()
    s = sim("interact", each)
    s.run()
    assert "A" not in s.driver.longest and len(s.brain.asked) >= 2


def test_the_handbrake_is_let_go_before_a_wheelie(sim):
    def each(s):
        if s.n == 1:
            s.pad.hold("RB")
        if s.a.ride is not None:
            held.append(set(s.driver.buttons))
            s.a.stop()
    held = []
    s = sim("wheelie", each)
    s.run()
    assert held == [set()]


def test_the_window_is_resized_during_a_wheelie(sim):
    def each(s):
        if s.a.ride is not None:
            s.shown, s.n_ride = "road", s.n_ride + 1
        if s.n_ride > 30:
            s.a.stop()
    s = sim("wheelie", each)
    s.pictures = {**s.pictures, "large": [cv2.resize(f, (1024, 576)) for f in s.pictures["road"]]}
    s.shown, s.n_ride = "large", 0
    s.run()
    assert s.n_ride > 30 and not any("ERROR" in x for x in s.logs)


# ------------------------------------------------------------------ the money
def test_the_limit_stops_the_calls(sim):
    def each(s):
        if s.a.paused and s.clock.now > 1000 + 600 and not s.resumed:
            s.resumed = len(s.brain.asked)
            s.a.set_paused(False)
        if s.clock.now > 1000 + 1200:
            s.a.stop()
    s = sim("wait", each, coarse=True, save_calls=False, max_cost=0.05)
    s.resumed = 0
    s.keep_logs = True
    s.run()
    assert s.resumed == 13 and len(s.brain.asked) == 26  # 0.004 each; Resume allows the same amount again
    assert sum("limit in the AI tab is reached" in x for x in s.logs) == 2


# ---------------------------------------------------- the controller through VIIPER, the player's own
class Hanging(FakeViiper):
    """Takes the connection of the controller and never reads from it."""

    def _handle(self, conn):
        conn.setsockopt(viiper_pad.socket.SOL_SOCKET, viiper_pad.socket.SO_RCVBUF, 1024)
        peek = b""
        while b"\0" not in peek:
            peek = conn.recv(64, viiper_pad.socket.MSG_PEEK)
        if peek.startswith(b"bus/1/1\0"):
            self.conns.append(conn)
            return
        super()._handle(conn)


def test_a_viiper_that_hangs_does_not_block_stop(monkeypatch):
    f = Hanging()
    monkeypatch.setattr(viiper_pad, "SEND_TIMEOUT", 0.2)
    monkeypatch.setattr(viiper_pad.ViiperPad.__init__, "__defaults__", ("127.0.0.1", f.port, 0.0))
    c = Controller(pad_type="viiper:xbox")

    def press():
        while not c.lost:
            c.hold("A")
    t = threading.Thread(target=press, daemon=True)
    t.start()
    t.join(10)
    assert c.lost and "VIIPER connection lost" in c.error
    end = time.monotonic() + 5
    while "bus/remove 1" not in f.requests and time.monotonic() < end:
        time.sleep(0.01)
    assert "bus/remove 1" in f.requests  # unplugged: whatever was pressed is let go
    c.release_all()
    c.close()
    f.close()


def test_the_players_controller_breaks_while_it_drives():
    class Reader:
        opened = None

        def pads(self):
            return [PadInfo(1, "Mine")]

        def open(self, _id):
            self.opened, self.n = PadInfo(1, "Mine"), 0
            return True

        def read(self):
            self.n += 1
            if self.n > 5:
                raise OSError("SDL")
            return PadState(rt=1.0, buttons={"A"})

        def shutdown(self):
            pass
    states = []
    c = Copilot(lambda: NS(dry_run=False, set_state=states.append), reader_factory=Reader)
    try:
        c._run()
    except OSError:
        pass  # the thread ends with it, and crash.log has it
    assert states[0].rt == 1.0 and states[-1] == PadState() and not c.player_has_control


# ------------------------------------------------------------------ files
def test_the_session_log_has_a_limit(tmp_path):
    log = crashlog.SessionLog(tmp_path / "session.log", max_bytes=2000)
    for i in range(500):
        log.write(f"line {i}")
    log.close()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["session.1.log", "session.log"] and all((tmp_path / f).stat().st_size < 2100 for f in files)
    assert "line 499" in (tmp_path / "session.log").read_text(encoding="utf-8")


def test_the_crash_log_has_a_limit(tmp_path, monkeypatch):
    path = tmp_path / "crash.log"
    monkeypatch.setattr(crashlog, "MAX_BYTES", 3000)
    with open(path, "a", encoding="utf-8") as f:
        monkeypatch.setattr(crashlog, "_file", f)
        for _ in range(200):
            crashlog._write_exc("a timer", RuntimeError, RuntimeError("again"), None)
            crashlog.dump_threads("again")
    assert path.stat().st_size < 20_000


def test_a_locked_database_does_not_end_the_run(tmp_path, monkeypatch):
    steps = LearnedSteps(tmp_path / "learned.db")
    steps.close()
    with pytest.raises(sqlite3.Error):
        steps.count()
    assert steps.begin("g", "goal").known == []
