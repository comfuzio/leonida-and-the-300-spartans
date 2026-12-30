"""What a strict review of the 0.7 changes found. No controller, no network, no AI."""

import json
import math
import sqlite3
import sys
import time
from concurrent.futures import Future
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import ai_providers as ap
import capture
import defence
import signs
import traffic
import vision_gps as v
import workout
from claude_brain import BrainResult, Decision, system_rules
from controller import Controller
from learned import LearnedSteps, Note
from progress import ProgressStore, normalize
from test_agent_targets import decision, feed, make_agent
from test_lost_picture import BLACK, Camera, until
from test_providers import DEC
from test_signs import paste, scenery
from test_stepping_out import approach
from test_traffic import OWN, seen

NOTHING = NS(found=False, error=0.0, center_px=(0, 0), roi_px=(0, 0, 1, 1), color="")
COMBO = (("DPAD_DOWN", 0.7), ("+START", 0.15), ("B", 1.5))


class Pad(Controller):
    """Remembers what would be sent and sends nothing."""

    def __init__(self):
        super().__init__(dry_run=True)
        self.dry_run, self.sent = False, []

    def _push(self):
        self.sent.append(self._state.copy())

    def presses(self, button):
        down = [button in s.buttons for s in self.sent]
        return sum(b and not a for a, b in zip([False, *down], down))


@pytest.fixture
def clock(monkeypatch):
    c = NS(now=1000.0)
    monkeypatch.setattr(time, "monotonic", lambda: c.now)
    return c


def player(tmp_path, **cfg):
    a, a.logs, *_ = make_agent(tmp_path)
    a.pad = Pad()
    a.brain.usage = NS(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    for k, value in cfg.items():
        setattr(a.cfg, k, value)
    return a


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """The real loop with a pretended picture; it asks no AI by itself."""
    a = player(tmp_path, struggle_button="X")
    a.cam = a._capture = Camera()
    a.asked = []
    monkeypatch.setattr(a, "_maybe_plan", lambda *_: a.asked.append(1))
    a.start()
    yield a
    a.stop()


def answered(action="interact", button="X"):
    f = Future()
    f.set_result(BrainResult(decision(action=action, button=button, hold_seconds=0.3), 0.1, 0.0, 1, 1, "m"))
    return f


# -------------------------------------------------------- buttons nobody can answer for
@pytest.mark.parametrize("act", ("reps", "partner_kiss", "scan", "follow_gps", "interact"))
def test_a_new_answer_ends_a_half_done_autodrive_sequence(tmp_path, clock, act):
    a = player(tmp_path, workout=True, couple=True, scan=True, autodrive_combo=COMBO)
    a._start_autodrive()
    for _ in range(3):
        a._run_macro(None)
        clock.now += 0.05
    feed(a, decision(action=act, button="A", hold_seconds=3))
    assert not a._macro and not a._macro_held and "DPAD_DOWN" not in a.pad.state.buttons


def test_a_sequence_drops_the_question_from_before_it(tmp_path):
    a = player(tmp_path, autodrive_combo=COMBO)
    a._pending = Future()
    a._start_autodrive()
    assert a._pending is None and a._macro


@pytest.mark.parametrize("lost", ({"frame": BLACK}, {"stands": True}), ids=("black", "frozen"))
def test_no_answer_is_pressed_and_no_question_asked_while_blind(loop, lost):
    loop.action, loop.decision, loop._action_until = "sprint", decision(action="sprint"), time.monotonic() + 99
    until(lambda: loop.asked)
    for k, value in lost.items():
        setattr(loop.cam, k, value)
    until(lambda: loop._blind is not None)
    time.sleep(0.1)
    before, asked = loop.pad.presses("X"), len(loop.asked)
    for _ in range(5):
        loop._pending = answered()
        time.sleep(0.05)
    assert loop.pad.presses("X") == before and len(loop.asked) == asked and loop._blind is not None


def test_pause_drops_the_question_that_was_already_asked(loop):
    f = loop._pending = Future()
    loop.set_paused(True)
    until(lambda: loop._pending is None)
    loop.set_paused(False)
    f.set_result(answered().result())
    time.sleep(0.2)
    assert loop.pad.presses("X") == 0


@pytest.mark.parametrize("what", ("ride", "scan", "task"))
def test_a_frozen_picture_ends_what_goes_on_by_itself(loop, monkeypatch, what):
    monkeypatch.setattr(loop, "_ride_on", lambda *_: loop.pad.set_axes(rt=1.0))
    monkeypatch.setattr(loop, "_scan_on", lambda *_: loop.pad.set_axes(rt=1.0))
    monkeypatch.setattr(loop, "_task_on", lambda *_: loop.pad.set_axes(rt=1.0))
    setattr(loop, what, NS(name="It"))
    until(lambda: loop.pad.state.rt == 1.0)
    time.sleep(1.2)
    assert loop.pad.state.rt == 1.0  # pictures keep coming
    loop.cam.stands = True
    until(lambda: getattr(loop, what) is None, 3)
    until(lambda: loop.pad.state.rt == 0.0)
    assert any("No new picture" in s for s in loop.logs) and "stood still" in loop._foot_event


def test_an_old_square_prompt_is_not_pressed(tmp_path, clock):
    picture, icon = np.full((576, 1024, 3), 60, np.uint8), defence._icon()
    picture[280:280 + len(icon), 500:500 + len(icon)] = icon[..., None]
    a = player(tmp_path, struggle_button="X")
    a.action, a._came_t = "follow_gps", clock.now
    for i in range(240):  # ten seconds of one and the same picture
        a.pad.tick()
        a._watch_danger(picture)
        if a.danger.held:
            a._break_free()
        clock.now += 1 / 24
    assert 1 <= a.pad.presses("X") <= 6


def test_it_stops_fighting_when_the_police_come(tmp_path, monkeypatch):
    a = player(tmp_path, struggle_button="X")
    a.action, a._action_until = "fight", time.monotonic() + 4
    monkeypatch.setattr(a.danger, "update", lambda *_, **__: "police")
    a._watch_danger(BLACK)
    a._apply(NOTHING, NOTHING, False, None)
    assert a.action == "wait" and a.pad.presses("X") == 0


def test_talk_presses_its_button_a_second_after_l2_and_not_with_it(tmp_path, clock):
    a = player(tmp_path)
    feed(a, decision(action="talk", button="X"))
    a._apply(NOTHING, NOTHING, False, None)
    clock.now += 0.2
    a.pad.release_all()  # something interrupts it for a moment
    clock.now += 0.9
    a._apply(NOTHING, NOTHING, False, None)
    assert a.pad.state.lt == 1.0 and a.pad.presses("X") == 0
    clock.now += 1.05
    a._apply(NOTHING, NOTHING, False, None)
    assert a.pad.presses("X") == 1


def test_no_partner_or_workout_action_in_a_dry_run(tmp_path):
    a = player(tmp_path, couple=True, workout=True)
    a.pad.dry_run = True
    for act in ("partner_kiss", "kettlebell"):
        feed(a, decision(action=act))
        assert a.task is None and a.action == "wait" and "dry run" in a.logs[-1] + a.logs[-2]


def test_a_workout_ends_when_no_picture_comes_after_triangle():
    w, f = workout.Workout("kettlebell", 1000.0), scenery().copy()
    paste(f, "Y", 700, 480)
    paste(f, "heart", 800, 480)
    now = 1000.0
    while w._step != w._begin:
        w.update(f, now, True)
        now += 0.05
        assert not w.done
    for _ in range(100):
        w.update(f, now, False)
        now += 0.05
    assert w.done and not w.ok and "no new picture" in w.why


@pytest.mark.parametrize("w, h", ((2560, 1080), (3440, 1440)))
def test_signs_are_read_on_an_ultrawide_picture(w, h):
    s = scenery().copy()
    for n, x, y in (("A", 760, 444), ("Y", 760, 476), ("LT", 760, 380)):
        paste(s, n, x, y)
    usual = set(signs.look(signs.fit(s)).at)
    middle = cv2.resize(s, (round(h * 16 / 9), h))
    wide = np.full((h, w, 3), 60, np.uint8)
    x = (w - middle.shape[1]) // 2
    wide[:, x:x + middle.shape[1]] = middle
    assert usual and set(signs.look(signs.fit(wide)).at) == usual


# ------------------------------------------------------------------ steering and braking
@pytest.mark.parametrize("route, nose", ((170, 150), (150, 120), (-160, -140), (110, 60), (20, 0)))
def test_knowing_the_delay_does_not_turn_the_steering_round(route, nose):
    a, size = math.radians(route), 61.0
    way = tuple((size * (.3 + .05 * i) * math.sin(a), -size * (.3 + .05 * i) * math.cos(a)) for i in range(13))
    r = v.GpsReading(True, a, max(-1.0, min(1.0, a / (math.pi / 2))), 500, (0, 0, 1, 1), (0, 0), "teal", None,
                     math.radians(nose), 0.0, math.inf, way, size, 3.05)
    ahead = v.RouteAhead()
    for i in range(30):
        late = ahead.see(r, 0.002, 100 + i / 30)
    assert late.for_vehicle().error == pytest.approx(r.for_vehicle().error, abs=0.05)


def bend_past(radius, side, walks=0.0, speed=9.0, gap=30.0):
    """Drives a right-hand bend towards a person ``side`` metres beside its way (left is negative), until 6 m before."""
    t, crossed = traffic.Traffic(), False
    angle = gap / radius
    way = np.array([radius * (1 - math.cos(angle)), radius * math.sin(angle)])
    out = np.array([math.cos(angle), -math.sin(angle)])
    for i in range(round((gap - 6) / speed / 0.05)):
        s = i * 0.05
        a = speed * s / radius
        me = np.array([radius * (1 - math.cos(a)), radius * math.sin(a)])
        d = way + out * (side + walks * s) - me
        x, ahead = d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)
        t.see([OWN, seen(ahead - 2.5, x, "person")], 0.0, 100 + s, a)
        crossed |= any(w.crosses for w in t._walkers)
    return crossed


@pytest.mark.parametrize("radius", (30, 40, 80))
def test_people_on_the_outer_pavement_of_a_bend_do_not_cross(radius):
    assert not bend_past(radius, -4.0)


@pytest.mark.parametrize("radius", (40, 80))
def test_who_steps_off_the_kerb_in_a_bend_still_does(radius):
    assert bend_past(radius, -5.0, walks=1.5)


def test_a_box_without_height_does_not_end_keeping_distance():
    t = approach(4.0, 0.0)
    flat = seen(20.0, 4.0, "person")._replace(y0=1.197, y1=1.0)
    t.see([OWN, flat], 0.0, 101.05, 0.0)


def test_the_model_reports_nothing_that_lies_in_the_border():
    d = traffic.Detector()
    out = np.zeros((1, len(d._grid), 85), np.float32)
    at = int(np.argmin(np.abs(d._grid[:, 0] * d._grid[:, 2] - 200) + np.abs(d._grid[:, 1] * d._grid[:, 2] - 390)
                       + (d._grid[:, 2] != 8) * 1e6))
    out[0, at, 2:5], out[0, at, 5] = (1.0, 1.0, 1.0), 1.0  # a sure person, below the 16:9 picture
    d.net = NS(setInput=lambda _: None, forward=lambda: out)
    assert d(np.zeros((576, 1024, 3), np.uint8)) == []


# --------------------------------------------------------------------------- the picture
def test_a_card_whose_opening_fails_is_tried_again_and_let_go_after_close(monkeypatch):
    devices, state = [], NS(plugged=True, broken=False, slow=0.0)

    class Device:
        def __init__(self, *_):
            time.sleep(state.slow)
            self.open = True
            devices.append(self)

        def isOpened(self):
            return state.plugged

        def read(self):
            time.sleep(0.005)
            return (True, np.full((90, 160, 3), 90, np.uint8)) if state.plugged else (False, None)

        def release(self):
            self.open = False

    def cards(_):
        if state.broken:
            raise OSError("COM error")
        return [NS(name="Card", index=0, backend=0)]

    monkeypatch.setattr(capture.cv2, "VideoCapture", Device)
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", NS(enumerate_cameras=cards))
    monkeypatch.setattr(capture.CardCapture, "REOPEN_S", 0.1)
    monkeypatch.setattr(capture.CardCapture, "STALE_S", 0.2)
    c = capture.CardCapture("Card")
    until(lambda: c.grab() is not None)
    state.plugged, state.broken = False, True
    until(lambda: "COM error" in (c.error or ""))
    state.plugged, state.broken = True, False
    until(lambda: c.grab() is not None)
    state.plugged = False
    until(lambda: c.grab() is None)
    n, state.slow, state.plugged = len(devices), 2.6, True
    time.sleep(0.8)  # it is being opened now, slowly
    c.close()
    until(lambda: len(devices) > n)
    time.sleep(0.1)
    assert not any(d.open for d in devices)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_a_window_that_changes_its_size_twice_in_a_row(monkeypatch):
    import capture_win as win
    from test_capture_win import Capture
    monkeypatch.setattr(win, "_WGC", Capture)
    monkeypatch.setattr(capture, "find_window", lambda _t: capture.WindowInfo(5, "Viewer"))
    monkeypatch.setattr(capture._plat, "window_alive", lambda _h: True)
    monkeypatch.setattr(capture._plat, "window_minimised", lambda _h: False)
    rng, measure = np.random.default_rng(1), capture.detect_video_rect

    def picture(w, h, x, y, vw, vh):
        p = np.full((h, w, 4), 32, np.uint8)
        p[y:y + vh, x:x + vw, :3] = rng.integers(80, 255, (vh, vw, 3))
        return p

    def send(p):
        time.sleep(0.02)
        Capture.last.events["on_frame_arrived"](NS(frame_buffer=p), None)

    first, last = picture(1000, 700, 20, 100, 900, 506), picture(1400, 700, 200, 20, 1000, 562)
    cap = capture.WindowCapture(["v"])
    cap.grab()
    send(picture(800, 600, 60, 100, 640, 360))
    cap.grab()

    def slow(f):
        monkeypatch.setattr(capture, "detect_video_rect", measure)
        got = measure(f)
        send(last)  # the next size comes while this one is being measured
        return got

    send(first)
    monkeypatch.setattr(capture, "detect_video_rect", slow)
    cap.grab()
    for _ in range(3):
        send(last)
        cap.grab()
    assert cap.crop == pytest.approx(measure(last[:, :, :3]), abs=0.01)


# --------------------------------------------------------------------- files and money
def test_a_name_in_another_script_can_be_finished(tmp_path):
    p = ProgressStore(tmp_path / "p.json")
    for name in ("Письмо №12", "手紙 12", "!!!"):
        assert p.mark(name)[1] and p.is_done(name)
    assert normalize("Письмо 12") != normalize("Книга 12") and normalize("Café #3") == "caf 3"
    assert ProgressStore(tmp_path / "p.json").is_done("Письмо №12")


def test_progress_that_cannot_be_read_for_a_moment_is_not_overwritten(tmp_path, monkeypatch, caplog):
    path = tmp_path / "p.json"
    old = ProgressStore(path)
    for i in range(5):
        old.mark(f"Letter {i}")
    real = type(path).read_text
    locked = [True]

    def read(self, *a, **k):
        if locked[0] and self == path:
            raise PermissionError("in use")
        return real(self, *a, **k)

    monkeypatch.setattr(type(path), "read_text", read)
    p = ProgressStore(path)
    p.mark("Letter 8")
    p.mark("Letter 10")
    assert caplog.text.count("could not be saved") == caplog.text.count("Could not read") == 1
    assert len(json.loads(path.read_bytes())["records"]) == 5  # still the old file
    locked[0] = False
    p.mark("Letter 9")
    assert len(json.loads(path.read_bytes())["records"]) == 8


def test_a_damaged_memory_does_not_stop_the_window(tmp_path, caplog):
    db = LearnedSteps(tmp_path / "l.db")

    def broken(*_a, **_k):
        raise sqlite3.DatabaseError("malformed")

    real, db._db = db._db, NS(execute=broken, executemany=broken, __enter__=None)
    db._db = type("Broken", (), {"execute": broken, "executemany": broken, "__enter__": lambda s: s,
                                 "__exit__": lambda *_: False})()
    assert db.count() == 0
    db.clear()
    db.replace_notes("GTA VI", [Note("a", "b", True)])
    assert "could not be saved" in caplog.text
    real.close()


def test_an_answer_that_was_cut_off_is_counted():
    import openai
    whole = NS(usage=NS(prompt_tokens=1000, completion_tokens=16000, prompt_tokens_details=None), choices=[])

    def cut(**_):
        raise openai.LengthFinishReasonError(completion=whole)

    model = ap.PROVIDERS["hetzner"].default_model
    brain = ap.CompatBrain(model, provider="hetzner", client=NS(chat=NS(completions=NS(parse=cut))))
    r = brain.decide(b"j", "o", "", "t", [])
    assert r.decision is None and r.call_cost_usd > 0 and brain.usage.calls == 1

    def half(**_):
        Decision.model_validate_json('{"observation": "a')

    model = ap.PROVIDERS["openai"].default_model
    brain = ap.OpenAIBrain(model, client=NS(responses=NS(parse=half)))
    r = brain.decide(b"j", "o", "", "t", [])
    assert "cut off" in r.error and r.call_cost_usd > 0 and brain.usage.calls == 1
    assert brain.structured("s", "t", Decision).cost > 0
    assert Decision(**DEC)


def test_which_prices_are_known():
    assert ap.price_known("openai", ap.PROVIDERS["openai"].default_model)
    assert not ap.price_known("openai", "gpt-99") and not ap.price_known("custom", "x")


def test_the_rules_only_name_what_the_game_has():
    other, gta = system_rules("l", "BACK", "x", couple=False, workout=False), system_rules("l", "BACK", "x")
    assert not any(w in other for w in ("partner_kiss", "kettlebell", "bench_press")) and len(other) < len(gta) - 1000
    assert "- reps:" in other and "- wait:" in other and "- unstuck_reverse:" in other and "{" not in gta


# --------------------------------------------------------------------------- the window
@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import app
    QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    monkeypatch.setattr(app.MainWindow, "_start_preview", lambda self: None)
    monkeypatch.setattr(app, "QSettings", lambda *a: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    w = app.MainWindow()
    yield w
    w.agent = None
    w.close()


def test_f12_ends_a_controller_test(window, monkeypatch):
    from PySide6.QtTest import QTest
    pad = Pad()
    monkeypatch.setattr(window, "_test_allowed", lambda _t: True)
    monkeypatch.setattr(window, "_ensure_controller", lambda: pad)
    monkeypatch.setattr(window, "_focus_input_window", lambda: 0)
    window.game.setCurrentIndex(window.game.findData("gta_vi"))
    window.controller = pad
    window.combo.setText("DPAD_DOWN:0.7, +START:0.15, B:1.5")
    window._test_combo()
    for _ in range(100):
        QTest.qWait(100)
        if any(s.rt > 0.68 for s in pad.sent):  # what was sent: 0.7 lasts half a second only, a busy computer misses it
            break
    assert max(s.rt for s in pad.sent) == pytest.approx(0.7, abs=0.02) and pad.state.rt > 0
    window.on_emergency()
    n = len(pad.sent)
    QTest.qWait(3500)  # until the first buttons would have come
    assert all(s.rt == 0 and not s.buttons for s in pad.sent[n:]) and window.test_combo_btn.isEnabled()
    window.controller = None


def test_settings_that_count_during_a_run(window):
    window.agent = NS(cfg=NS(max_cost=10.0, keep_distance=True, stream_delay_s=0.1), running=False)
    window.max_cost.setValue(3)
    window.stream_delay.setValue(150)
    window.keep_distance.setChecked(not window.keep_distance.isChecked())
    cfg = window.agent.cfg
    assert cfg.max_cost == 3 and cfg.stream_delay_s == 0.15 and cfg.keep_distance == window.keep_distance.isChecked()


def test_each_platform_keeps_its_own_delay(window):
    first, other = window.platform.currentIndex(), None
    window.stream_delay.setValue(170)
    other = next(i for i in range(window.platform.count()) if i != first)
    window.platform.setCurrentIndex(other)
    window.stream_delay.setValue(30)
    window.platform.setCurrentIndex(first)
    assert window.stream_delay.value() == 170
    window.platform.setCurrentIndex(other)
    assert window.stream_delay.value() == 30


def test_the_session_file_says_how_quick_the_reflexes_are(window, tmp_path):
    lines = []
    window._logfile = NS(write=lines.append, close=lambda: None)
    lines.clear()
    s = {"action": "wait", "fps": 24, "stuck_diff": 0, "gps": False, "err": 0, "compass": False, "compass_err": 0,
         "planner_busy": False, "calls": 0, "in": 0, "out": 0, "cost": 0, "cache_read": 0, "pad": Pad().state,
         "reflexes": "Reflexes: 12 ms"}
    window._reflexes_t = 0.0
    window.on_stats(s)
    window.on_stats(s)
    assert [x for x in lines if "Reflexes" in x] == ["Reflexes: 12 ms"]
    window._logfile = None
