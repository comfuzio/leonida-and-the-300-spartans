"""The picture goes away in every way it can: Leonida lets go of the controller and says why."""

import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

import agent as agent_mod
import capture
from newest import Newest
from test_agent_targets import decision, make_agent

LIGHT, BLACK = np.full((360, 640, 3), 90, np.uint8), np.zeros((360, 640, 3), np.uint8)


class Camera:
    """A capture whose next answers are set by the test."""

    source_name, backend, error, crop, in_front = "Viewer", "fake", None, (0.0, 0.0, 1.0, 1.0), True

    def __init__(self):
        self.frame, self.frame_t, self.stands = LIGHT, 0.0, False

    def grab(self):
        if not self.stands:
            self.frame_t = time.monotonic()
        return self.frame

    def close(self):
        pass


@pytest.fixture
def running(tmp_path, monkeypatch):
    """An agent that drives with the gas pressed, in the real loop; short times instead of seconds."""
    monkeypatch.setattr(agent_mod, "BLACK_S", 0.2)
    monkeypatch.setattr(agent_mod, "FROZEN_S", 0.3)
    a, *_ = make_agent(tmp_path)
    a.brain.usage = NS(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    a.cam = a._capture = Camera()
    a.logs = []
    a.cb.log = a.logs.append
    state = a.pad.state
    state.rt = 0.0

    def release():
        state.rt = state.lt = state.lx = 0.0

    monkeypatch.setattr(a.pad, "release_all", release, raising=False)
    monkeypatch.setattr(a, "_maybe_plan", lambda *_: None)
    monkeypatch.setattr(a, "_apply", lambda *_: setattr(state, "rt", 0.8))
    a.action, a.decision = "follow_gps", decision(action="follow_gps")
    a.start()
    yield a
    a.stop()


def until(cond, seconds=8):
    end = time.monotonic() + seconds
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)
    assert cond()


def stays_released(a):
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        assert a.pad.state.rt == 0.0
        time.sleep(0.01)


@pytest.mark.parametrize("what, change, words", (
    ("black", {"frame": BLACK}, "is black"),
    ("stands still", {"stands": True}, "No new picture"),
    ("window closed or minimised", {"frame": None}, "window missing or minimised"),
    ("card unplugged", {"frame": None, "error": "unplugged"}, "unplugged"),
))
def test_it_lets_go_says_why_and_goes_on_afterwards(running, what, change, words):
    until(lambda: running.pad.state.rt > 0)
    before = {k: getattr(running.cam, k) for k in change}
    for k, v in change.items():
        setattr(running.cam, k, v)
    until(lambda: any(words in line for line in running.logs))
    until(lambda: running.pad.state.rt == 0)
    stays_released(running)
    assert sum(words in line for line in running.logs) == 1  # said once, not in every round
    for k, v in before.items():
        setattr(running.cam, k, v)
    until(lambda: running.pad.state.rt > 0)


def test_a_short_dark_moment_or_a_still_menu_is_nothing(running):
    until(lambda: running.pad.state.rt > 0)
    running.action = "interact"
    running.cam.stands = True  # a menu: a window sends no pictures while nothing moves in it
    time.sleep(0.5)
    assert not any("WARNING" in line for line in running.logs)


# ------------------------------------------------------------------ the card
class Device:
    """cv2.VideoCapture of a pretended card."""

    plugged, opened = True, 0

    def __init__(self, *_):
        type(self).opened += 1

    def isOpened(self):
        return self.plugged

    def read(self):
        time.sleep(0.005)
        return (True, LIGHT.copy()) if self.plugged else (False, None)

    def release(self):
        pass


@pytest.fixture
def card(monkeypatch):
    device = type("D", (Device,), {})
    monkeypatch.setattr(capture.cv2, "VideoCapture", device)
    monkeypatch.setitem(__import__("sys").modules, "cv2_enumerate_cameras",
                        NS(enumerate_cameras=lambda _b: [NS(name="Card", index=0, backend=0)] if device.plugged else []))
    monkeypatch.setattr(capture.CardCapture, "STALE_S", 0.2)
    monkeypatch.setattr(capture.CardCapture, "REOPEN_S", 0.3)
    c = capture.CardCapture("Card")
    c.device = device
    yield c
    c.close()


def test_a_card_that_is_unplugged_and_comes_back(card):
    until(lambda: card.grab() is not None)
    card.device.plugged = False
    until(lambda: card.grab() is None)  # and not the last picture for ever
    assert "unplugged" in card.error
    until(lambda: "not found" in (card.error or ""))
    card.device.plugged, opened = True, card.device.opened
    until(lambda: card.grab() is not None)
    assert card.error is None and card.device.opened == opened + 1


def test_a_driver_that_hangs(card, monkeypatch):
    until(lambda: card.grab() is not None)
    monkeypatch.setattr(card.device, "read", lambda self: (time.sleep(0.8), (True, LIGHT.copy()))[1])
    until(lambda: card.grab() is None)
    assert "stopped" in card.error


# ---------------------------------------------------------------- the window
@pytest.fixture
def window(monkeypatch):
    """A viewer window that is copied from the screen. ``w.rect``: where it is."""
    w = NS(rect=(10, 20, 640, 360), alive=True, small=False, broken=False, asked=[])

    def grab(area):
        w.asked.append(area)
        if w.broken:
            raise OSError("locked")
        img = np.full((area["height"], area["width"], 4), 32, np.uint8)
        x, y, vw, vh = w.video(area["width"], area["height"])
        img[y:y + vh, x:x + vw, :3] = np.random.default_rng(1).integers(80, 255, (vh, vw, 3))
        return img

    w.video = lambda _w, _h: (100, 60, 480, 270)
    plat = NS(open_stream=lambda *_: None, window_alive=lambda _h: w.alive, window_minimised=lambda _h: w.small,
              foreground_window=lambda: 5)
    monkeypatch.setattr(capture, "_plat", plat)
    monkeypatch.setattr(capture, "find_window", lambda _t: capture.WindowInfo(5, "Viewer") if w.alive else None)
    monkeypatch.setattr(capture, "client_rect_on_screen", lambda _h: w.rect)
    monkeypatch.setattr(capture.mss, "MSS", lambda: NS(grab=grab, close=lambda: None))
    w.cap = capture.WindowCapture(["viewer"])
    return w


def test_a_window_that_moves_to_another_screen_and_changes_its_size(window):
    assert window.cap.grab().shape == (270, 480, 3)
    window.rect = (-1900, -40, 640, 360)  # a screen to the left
    assert window.cap.grab().shape == (270, 480, 3) and window.asked[-1]["left"] == -1900
    window.rect, window.video = (0, 0, 1000, 700), lambda _w, _h: (20, 100, 900, 506)
    assert window.cap.grab().shape[:2] == pytest.approx((506, 900), abs=3)  # not the old area of the new window


def test_a_window_that_is_minimised_closed_or_cannot_be_copied(window):
    assert window.cap.grab() is not None
    window.small = True
    assert window.cap.grab() is None
    window.small, window.alive = False, False
    assert window.cap.grab() is None
    window.alive, window.broken = True, True
    assert window.cap.grab() is None and "locked" in window.cap.error
    window.broken = False
    assert window.cap.grab() is not None and window.cap.error is None


def test_a_stream_whose_window_changed_its_size(window):
    old, new = LIGHT, np.full((400, 900, 3), 60, np.uint8)
    new[20:380, 100:740] = np.random.default_rng(2).integers(90, 255, (360, 640, 3))
    stream = NS(newest=Newest(), closed=False, name="s", resized=0, crop=(0.1, 0.1, 0.9, 0.9), latest=None, frame_t=1.0, stop=lambda: None)
    window.cap.grab()
    window.cap._wgc, window.cap.crop = stream, stream.crop
    stream.latest = lambda: old
    assert window.cap.grab() is old
    stream.latest, stream.crop = lambda: new, None  # what WgcStream does after the change
    assert window.cap.grab().shape[:2] == pytest.approx((360, 640), abs=4)
    assert stream.crop == window.cap.crop != (0.1, 0.1, 0.9, 0.9)


@pytest.mark.parametrize("gone, back", (
    (lambda a: setattr(a.cam, "frame", BLACK), lambda a: setattr(a.cam, "frame", LIGHT)),
    (lambda a: setattr(a, "_no_pad", True), lambda a: setattr(a, "_no_pad", False))))
def test_a_dive_is_in_doubt_after_no_picture_or_no_controller(running, monkeypatch, gone, back):
    """It may be another scene by then. The meter says whether the character is still below."""
    a = running
    monkeypatch.setattr(a, "_watch_pad", lambda: None)
    a.air.dive(time.monotonic() - 60)  # no air left, as far as known
    assert a.air.low(time.monotonic())
    gone(a)
    until(lambda: not a.air.sure)
    back(a)
    assert a.air.underwater and not a.air.low(time.monotonic())
    a.air.report(True, 0.2, time.monotonic())
    assert a.air.low(time.monotonic())
