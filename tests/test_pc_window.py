"""PC games: finding the game's own window, its whole picture, and what happens in the background."""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

import capture
from newest import Newest
from profiles import window_titles_for
from test_agent_targets import make_agent

GTA6 = window_titles_for("pc", "gta_vi")
GTA5 = window_titles_for("pc", "gta_v_enhanced")


@pytest.fixture
def desktop(monkeypatch):
    """A made-up desktop: desktop([(title, program), ...]) -> window ids 1, 2, ..."""
    def setup(windows, pids=None):
        monkeypatch.setattr(capture._plat, "list_windows", lambda: [(i, t) for i, (t, _) in enumerate(windows, 1)])
        monkeypatch.setattr(capture._plat, "window_process",
                            lambda h: ((pids or {}).get(h, 90000 + h), windows[h - 1][1]))
    return setup


def test_videos_chats_and_folders_are_not_the_game(desktop):
    desktop([("GTA VI autonomous player - Claude", "claude"), ("GTA VI trailer - YouTube", "chrome"),
             ("Grand Theft Auto VI", "explorer.x"), ("#gta vi | Discord", "discord")])
    assert capture.find_game_window(GTA6).hwnd == 3
    desktop([("GTA VI autonomous player - Claude", "claude"), ("GTA V Enhanced", "explorer")])
    assert capture.find_game_window(GTA6) is None and capture.find_game_window(GTA5) is None


def test_exact_title_wins_and_leonida_itself_never_counts(desktop):
    desktop([("Mod tool for Grand Theft Auto V", "tool"), ("Grand Theft Auto V Launcher", "launcher"),
             ("Grand Theft Auto V", "gta5_enhanced")])
    assert capture.find_game_window(GTA5).hwnd == 3
    desktop([("Leonida - GTA VI", "python")], pids={1: os.getpid()})
    assert capture.find_game_window(GTA6) is None


def test_a_browser_counts_when_its_whole_title_was_asked_for(desktop):
    desktop([("My game - Google Chrome", "chrome")])
    assert capture.find_game_window(["My game"]) is None
    assert capture.find_game_window(["my game - google chrome"]).hwnd == 1


class FakeStream:
    name, closed, crop, frame_t, resized = "fake", False, None, 0.0, 0

    def __init__(self, frame):
        self.frame, self.newest = frame, Newest()

    def latest(self):
        return capture.crop_frac(self.frame, self.crop)

    def stop(self):
        pass


def test_whole_picture_without_title_bar_at_any_shape(desktop, monkeypatch):
    desktop([("Grand Theft Auto V", "gta5")])
    frame = np.random.default_rng(0).integers(0, 255, (1230, 1920, 3), np.uint8)  # 30 px title bar + 16:10
    crop = [(0.0, 30 / 1230, 1.0, 1.0)]
    monkeypatch.setattr(capture._plat, "open_stream", lambda *a: FakeStream(frame))
    monkeypatch.setattr(capture._plat, "window_alive", lambda h: True)
    monkeypatch.setattr(capture._plat, "window_minimised", lambda h: False)
    monkeypatch.setattr(capture._plat, "client_crop", lambda h: crop[0])
    cap = capture.make_capture("window", GTA5, game=True)
    assert cap.grab().shape[:2] == (1200, 1920) and not cap.crop_detected
    crop[0] = (0.0, 0.0, 1.0, 1.0)  # switched to borderless while running
    assert cap.grab().shape[:2] == (1230, 1920)
    monkeypatch.setattr(capture._plat, "foreground_window", lambda: 1)
    assert cap.in_front
    monkeypatch.setattr(capture._plat, "foreground_window", lambda: 7)
    assert not cap.in_front
    monkeypatch.setattr(capture._plat, "foreground_window", lambda: None)
    assert cap.in_front  # unknown: carry on


class FakeCapture:
    source_name, backend, error, crop = "Grand Theft Auto V", "fake", None, (0.0, 0.0, 1.0, 1.0)
    in_front = False

    def grab(self):
        return np.full((576, 1024, 3), 90, np.uint8)

    def close(self):
        pass


@pytest.mark.parametrize("pc", [True, False])
def test_no_ai_calls_while_a_pc_game_is_in_the_background(tmp_path, monkeypatch, pc):
    a, logs, *_ = make_agent(tmp_path)
    a.brain.usage = SimpleNamespace(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    a.cfg.game_window = pc
    a.pad.dry_run = False  # the pad itself is a dry one: nothing is plugged in
    plans = []
    monkeypatch.setattr(a, "_maybe_plan", lambda *args: plans.append(1))
    cap = FakeCapture()
    a._capture = cap
    a.start()
    try:
        time.sleep(0.5)
        assert bool(plans) is not pc
        assert ("not in front" in " ".join(logs)) is pc
        cap.in_front = True
        time.sleep(0.4)
        assert plans
    finally:
        a.stop()
