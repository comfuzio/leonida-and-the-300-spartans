"""How old a picture is when it becomes a pad command, with a clock that is moved by hand."""

import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

import agent as agent_mod
import capture
from newest import Newest
from claude_brain import Usage
from reflex_timing import ReflexTiming
from test_agent_targets import make_agent

PICTURE = np.full((576, 1024, 3), 90, np.uint8)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_median_and_p95_once_per_second():
    clock = Clock()
    t = ReflexTiming(clock)
    for ms in range(1, 101):
        t.add("pad", ms / 1000)
    clock.now += 0.9
    assert t.report() is None and t.latest == {}
    clock.now += 0.2
    assert "picture to pad command 50 ms (p95 95)" in t.report()
    assert t.latest["pad"] == pytest.approx((0.0505, 0.09505))
    assert t.report() is None  # not again in the same second
    clock.now += 10
    assert t.report() is None and t.latest == {}  # old times are forgotten


class Card(capture.CardCapture):
    """The card's own reader on a pretended device: one picture, which arrives at 100.0."""

    def _open(self):
        first = threading.Event()

        def read():
            if first.is_set():
                self._stop.wait(5)
                return False, None
            first.set()
            return True, PICTURE

        self._cap = NS(read=read, release=lambda: None)
        return True


def window(monkeypatch, clock):
    stream = NS(name="fake", closed=False, resized=0, crop=None, frame_t=0.0, stop=lambda: None, newest=Newest())
    stream.latest = lambda: (setattr(stream, "frame_t", 100.0), PICTURE)[1]
    monkeypatch.setattr(capture._plat, "list_windows", lambda: [(1, "Asobi")])
    monkeypatch.setattr(capture._plat, "open_stream", lambda *a: stream)
    monkeypatch.setattr(capture._plat, "window_alive", lambda h: True)
    monkeypatch.setattr(capture._plat, "window_minimised", lambda h: False)
    return capture.WindowCapture(("Asobi",), crop=(0.0, 0.0, 1.0, 1.0))


@pytest.mark.parametrize("source", ["window", "card"])
def test_both_captures_say_when_the_picture_arrived(tmp_path, monkeypatch, source):
    clock = Clock()
    monkeypatch.setattr(capture, "time", NS(monotonic=clock))
    cap = window(monkeypatch, clock) if source == "window" else Card("card")
    end = time.monotonic() + 5
    while cap.grab() is None and time.monotonic() < end:
        time.sleep(0.01)
    try:
        assert cap.grab() is not None and cap.frame_t == 100.0
        a, *_ = make_agent(tmp_path)
        a.timing = ReflexTiming(clock)
        monkeypatch.setattr(agent_mod, "time", NS(monotonic=clock))
        a._frame_t = cap.frame_t
        clock.now = 100.045  # calculating is done; the picture was taken over at 100.030
        a._measure(100.030, fresh=True)
        a._measure(100.030, fresh=False)  # the same picture once more
        clock.now = 101.1
        assert a.timing.report() == ("Reflexes: picture age when it is used 30 ms (p95 30), calculating 15 ms (p95 15), "
                                     "picture to pad command 45 ms (p95 45)")
    finally:
        cap.close()


def test_from_the_picture_of_a_car_to_the_brake(tmp_path, monkeypatch):
    clock = Clock()
    a, *_ = make_agent(tmp_path)
    a.timing = ReflexTiming(clock)
    monkeypatch.setattr(agent_mod, "time", NS(monotonic=clock))
    a.cfg.keep_distance = True
    jobs = []
    a._look_pool = NS(submit=lambda *_: jobs.append(NS(add_done_callback=lambda _: None, done=lambda: len(jobs) > 1, result=lambda: [])) or jobs[-1])
    reading = NS(roi_px=(0, 0, 1, 1))
    a._frame_t = 100.0
    clock.now = 100.02
    a._watch_traffic(PICTURE, reading, clock.now)
    a._measure(100.02, fresh=False)
    a._frame_t, clock.now = 100.1, 100.12  # by now there is a newer picture, but the answer is about the old one
    jobs.append(None)
    a._watch_traffic(PICTURE, reading, clock.now)
    a._measure(100.12, fresh=False)
    clock.now = 101.1
    a.timing.report()
    assert a.timing.latest["road"][0] == pytest.approx(0.12)


def test_the_running_loop_tells_the_window(tmp_path, monkeypatch):
    a, logs, *_ = make_agent(tmp_path)
    a.brain.usage = Usage()
    a.pad.dry_run = True
    a._capture = NS(source_name="x", backend="fake", error=None, crop=(0.0, 0.0, 1.0, 1.0), in_front=True, frame_t=0.0,
                    close=lambda: None)
    a._capture.grab = lambda cap=a._capture: (setattr(cap, "frame_t", time.monotonic() - 0.02), PICTURE)[1]
    monkeypatch.setattr(a, "_maybe_plan", lambda *_: None)
    seen, got = [], threading.Event()
    a.cb.stats = lambda s: s["delay"] is not None and (seen.append(s["delay"]), got.set())
    a.start()
    try:
        assert got.wait(10)
    finally:
        a.stop()
    assert 0.02 <= seen[0] < 1.0


def test_the_bench_prints_its_table(monkeypatch, capsys):
    from tools import bench_reflex
    monkeypatch.setattr(bench_reflex, "loop", lambda *_: ({"pad": [0.02]}, 24.0, 0.1))
    monkeypatch.setattr(sys, "argv", ["bench_reflex", "--seconds", "4"])
    assert bench_reflex.main() == 0
    out = capsys.readouterr().out
    assert all(name in out for name in ("Minimap route", "Car recognition", "picture to pad command"))
