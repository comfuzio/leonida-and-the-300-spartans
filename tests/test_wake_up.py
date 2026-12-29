"""The loop wakes up when a picture comes, reads it once, and goes on without one."""

import threading
import time
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import capture
import vision_gps as v
from claude_brain import Usage
from newest import Newest
from profiles import GAME_PROFILES
from test_agent_targets import decision, make_agent

PICTURE = np.full((576, 1024, 3), 90, np.uint8)


def test_waiting_for_a_picture():
    n = Newest()
    assert n.get() == (None, 0.0) and not n.wait(0.0, 0.01)
    threading.Timer(0.05, n.put, (PICTURE, 7.0)).start()
    t = time.monotonic()
    assert n.wait(0.0, 5) and time.monotonic() - t < 2
    assert n.wait(0.0, 0)  # one that came before the waiting began counts too
    assert not n.wait(7.0, 0.01)


@pytest.mark.parametrize("limit, wanted", [(60, 60), (30, 30), (20, 20)])
def test_no_more_pictures_than_the_limit(limit, wanted):
    rng, n = np.random.default_rng(1), Newest(limit)
    used = sum(n.due(100 + i / 60 + rng.normal(0, 0.001)) for i in range(600))
    assert used / 10 == pytest.approx(wanted, abs=1)


class Camera:
    source_name, backend, error, crop, in_front, frame_t = "x", "fake", None, (0.0, 0.0, 1.0, 1.0), True, 0.0

    def __init__(self):
        self.newest, self.fps = Newest(), None
        self.newest.put(PICTURE, 1.0)

    def grab(self):
        frame, self.frame_t = self.newest.get()
        return frame

    def set_fps(self, fps):
        self.fps = fps

    def wait_new(self, timeout):
        return self.newest.wait(self.frame_t, timeout)

    def close(self):
        pass


@pytest.fixture
def running(tmp_path, monkeypatch):
    """An agent that sprints; ``a.rounds`` and ``a.read`` count the loop's rounds and the pictures it read."""
    a, *_ = make_agent(tmp_path)
    a.brain.usage, a.pad.dry_run, a._capture = Usage(), True, Camera()
    a.action, a.decision, a.rounds, a.read, a.ticks = "sprint", decision(action="sprint"), 0, 0, 0
    apply, analyze = a._apply, a.gps.analyze
    monkeypatch.setattr(a, "_maybe_plan", lambda *_: None)
    monkeypatch.setattr(a, "_apply", lambda *x: (setattr(a, "rounds", a.rounds + 1), apply(*x)))
    monkeypatch.setattr(a.gps, "analyze", lambda f: (setattr(a, "read", a.read + 1), analyze(f))[1])
    monkeypatch.setattr(a.pad, "tick", lambda: setattr(a, "ticks", a.ticks + 1))
    a.cam = a._capture
    a.start()
    yield a
    a.stop()


def until(cond, seconds=10):
    end = time.monotonic() + seconds
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)
    assert cond()


def test_without_a_new_picture_the_timers_go_on_but_nothing_is_read_again(running):
    until(lambda: running.rounds > 8)
    assert running.read == 1 and running.ticks > 8
    assert running.cam.fps == running.cfg.max_fps == 60


def test_every_new_picture_is_read_once(running):
    until(lambda: running.read == 1)
    for i in range(20):
        running.cam.newest.put(PICTURE, 2.0 + i)
        until(lambda: running.read == 2 + i)
    time.sleep(0.1)
    assert running.read == 21


def test_it_does_not_wait_for_the_next_round(running, monkeypatch):
    running.cfg.fps = 1  # the period is read at the start, so slow the waiting down instead
    waits, real = [], running.cam.newest.wait
    monkeypatch.setattr(running.cam, "wait_new", lambda _t: (waits.append(1), real(running.cam.frame_t, 5.0))[1])
    until(lambda: waits)
    before = running.read
    t = time.monotonic()
    running.cam.newest.put(PICTURE, 9.0)
    until(lambda: running.read > before)
    assert time.monotonic() - t < 2.5  # woken up; otherwise the wait takes 5 s
    running.cam.newest.put(PICTURE, 10.0)


def test_nothing_hurries_while_paused(running):
    running.set_paused(True)
    time.sleep(0.2)
    before = running.ticks
    for i in range(40):  # 40 pictures in 0.2 s
        running.cam.newest.put(PICTURE, 100.0 + i)
        time.sleep(0.005)
    assert running.ticks - before < 20


def test_opencv_does_not_take_every_processor():
    import agent  # noqa: F401 - sets it
    assert cv2.getNumThreads() <= 4


def test_a_screen_copy_has_no_event():
    cap = capture.WindowCapture(("x",))
    assert cap.wait_new(5.0) is None
    assert capture.CardCapture("x").wait_new(5.0) is None  # not open yet


def test_the_window_stream_gets_the_limit_and_the_preview_a_lower_one(monkeypatch):
    opened = []

    def open_stream(_hwnd, _width, _crop, _resize, fps):
        opened.append(fps)
        return NS(name="fake", closed=False, resized=0, crop=None, frame_t=0.0, stop=lambda: None, newest=Newest(fps),
                  latest=lambda: PICTURE)

    monkeypatch.setattr(capture._plat, "list_windows", lambda: [(1, "Asobi")])
    monkeypatch.setattr(capture._plat, "open_stream", open_stream)
    monkeypatch.setattr(capture._plat, "window_alive", lambda h: True)
    monkeypatch.setattr(capture._plat, "window_minimised", lambda h: False)
    cap = capture.make_capture("window", ("Asobi",), crop=(0, 0, 1, 1), fps=50)
    cap.set_fps(20)
    cap.grab()
    assert opened == [50] and cap._wgc.newest.fps == 20
    cap.set_fps(50)
    assert cap._wgc.newest.fps == 50


def test_a_hidden_minimap_is_noticed_without_new_pictures(monkeypatch):
    clock = NS(now=100.0)
    monkeypatch.setattr(v, "time", NS(monotonic=lambda: clock.now))
    minimap, compass = GAME_PROFILES["gta_vi"].vision()
    for tracker in (v.GpsTracker(minimap), v.CompassTracker(compass)):
        tracker._presence.seen, tracker._presence._seen_t = True, 100.0
        clock.now = 100.04
        last = tracker.analyze(np.full((576, 1024, 3), 60, np.uint8))
        assert not tracker._presence.hidden
        last.found = True
        assert tracker.again(last).found
        clock.now = 100.6
        assert not tracker.again(last).found and tracker._presence.hidden


def test_an_answer_about_the_road_ends_the_wait():
    n = Newest()
    n.put(PICTURE, 7.0)
    threading.Timer(0.05, n.wake).start()
    t0 = time.monotonic()
    assert n.wait(7.0, 5.0) and time.monotonic() - t0 < 1.0
    assert not n.wait(7.0, 0.02)  # once only
    n.wake()  # it came while the loop was still busy
    assert n.wait(7.0, 0.0)
