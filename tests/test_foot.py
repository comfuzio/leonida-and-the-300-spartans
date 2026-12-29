"""On-foot precision: target tracking, the approach controller and the agent's walk/approach/look."""

import time
from concurrent.futures import Future
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import foot
from agent import look_stick
from claude_brain import BrainResult, clamp_decision, system_rules
from foot import ApproachController, TargetTracker, TrackResult, draw_target
from test_agent_targets import FakePad, decision, make_agent

W, H = 640, 360


def _scene(cx: int, cy: int, decoy: tuple[int, int] | None = None, seed: int = 3) -> np.ndarray:
    """A noisy ground texture with a distinctive item (a ringed, striped badge) at (cx, cy)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 90, (H, W, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    for x, y in [(cx, cy)] + ([decoy] if decoy else []):
        cv2.circle(img, (x, y), 13, (40, 200, 240), -1)
        cv2.circle(img, (x, y), 13, (255, 255, 255), 2)
        cv2.line(img, (x - 8, y - 4), (x + 8, y - 4), (20, 20, 20), 2)
        cv2.line(img, (x - 8, y + 4), (x + 8, y + 4), (20, 20, 20), 2)
    return img


def test_tracker_follows_the_item_as_the_view_moves():
    t = TargetTracker(_scene(300, 150), 300 / W, 150 / H)
    for cx, cy in [(315, 155), (335, 160), (360, 170), (380, 180)]:
        r = t.update(_scene(cx, cy))
        assert r.found and abs(r.x * W - cx) <= 3 and abs(r.y * H - cy) <= 3
    assert not t.lost


def test_tracker_is_lost_when_the_item_leaves_and_ignores_far_lookalikes():
    t = TargetTracker(_scene(300, 150), 300 / W, 150 / H, max_misses=3)
    blank = _scene(-100, -100)  # item gone
    for i in range(3):
        assert not t.lost and not t.update(blank, 100.0 + i / 24).found
    assert t.lost
    # a lookalike far outside the search window does not steal the track
    t2 = TargetTracker(_scene(150, 180), 150 / W, 180 / H, search=0.15, max_misses=2)
    far = _scene(-100, -100, decoy=(560, 180))
    assert not t2.update(far).found


def test_flat_patch_cannot_be_tracked():
    flat = np.full((H, W, 3), 70, np.uint8)
    t = TargetTracker(flat, 0.5, 0.5, max_misses=1)
    assert not t.update(flat).found and t.lost


def _track(x, y, found=True):
    return TrackResult(found, x, y, 0.9, (0, 0, 1, 1))


def test_approach_turns_first_then_walks_then_stops_at_the_feet():
    ctl = ApproachController()
    far_right = ctl.update(_track(0.85, 0.5))
    assert far_right.rx > 0.3 and far_right.ly == 0  # turn in place, do not curve past it
    left = ctl.update(_track(0.2, 0.5))
    assert left.rx < -0.3 and left.ly == 0
    ahead = ctl.update(_track(0.52, 0.5))
    assert ahead.ly > 0.3 and abs(ahead.rx) < 0.1
    near = ctl.update(_track(0.5, 0.75))
    assert 0 < near.ly < ahead.ly  # eases off when close
    assert ctl.update(_track(0.5, 0.85)).arrived
    lost = ctl.update(_track(0.5, 0.5, found=False))
    assert (lost.lx, lost.ly, lost.rx, lost.ry, lost.arrived) == (0, 0, 0, 0, False)


class AxesPad(FakePad):
    def set_axes(self, **kw):
        for k, v in kw.items():
            setattr(self.state, k, v)


def _feed_with_frame(agent, d, frame):
    f: Future = Future()
    f.set_result(BrainResult(clamp_decision(d), 0.1, 0.0, 1, 1, "m"))
    agent._pending, agent._pending_jpeg, agent._pending_frame = f, b"jpg", frame
    agent._collect_planner()


def test_agent_approach_centres_walks_and_asks_again_when_reached(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.pad = AxesPad()
    seen = _scene(470, 170)  # the item is right of centre in the frame the AI saw
    _feed_with_frame(a, decision(action="approach", target_x=470 / W, target_y=170 / H, hold_seconds=6), seen)
    assert a.action == "approach"
    a._apply(None, None, False, _scene(470, 170))
    assert a.pad.state.rx > 0.2 and a.pad.state.ly == 0  # turning right toward it
    a._apply(None, None, False, _scene(330, 200))  # now ahead
    assert a.pad.state.ly > 0.2
    a._apply(None, None, False, _scene(325, 250))  # closer: lower in the view
    assert a.pad.state.ly > 0 and a._approach is not None
    a._apply(None, None, False, _scene(322, 300))  # at the feet
    assert a.pad.state.ly == 0 and a._approach is None
    assert "target reached" in a._foot_event and any("reached the target" in s for s in logs)
    # the planner is asked straight away with the reason in its telemetry
    submitted = []
    a._pool.submit = lambda *args: submitted.append(args) or Future()
    a._last_plan_t = time.monotonic() - 5
    a._maybe_plan(seen, _no(), _no(), False)
    fn, jpeg, objective, telemetry, history = submitted[0]
    assert "trigger: approach: target reached" in telemetry and "approach_target: tracked" in telemetry
    assert a._foot_event is None
    a._pool.shutdown(wait=False)


def test_agent_approach_lost_and_needs_the_frame(tmp_path, monkeypatch):
    clock = iter(range(1000))
    monkeypatch.setattr(foot, "time", SimpleNamespace(monotonic=lambda: next(clock) / 24))
    a, logs, *_ = make_agent(tmp_path)
    a.pad = AxesPad()
    _feed_with_frame(a, decision(action="approach", target_x=0.5, target_y=0.4, hold_seconds=6), _scene(320, 144))
    blank = _scene(-100, -100)
    for _ in range(5):
        a._apply(None, None, False, blank)
    assert "lost sight" in a._foot_event and a.pad.state.ly == 0
    # without the frame the AI saw, approach falls back to walking
    b, *_ = make_agent(tmp_path)
    _feed_with_frame(b, decision(action="approach"), None)
    assert b.action == "walk"
    a._pool.shutdown(wait=False)
    b._pool.shutdown(wait=False)


class _no:
    found = False
    error = 0.0
    color = None


def test_agent_walk_and_look(tmp_path):
    a, *_ = make_agent(tmp_path)
    a.pad = AxesPad()
    _feed_with_frame(a, decision(action="look", stick_x=-1, stick_y=0.5, hold_seconds=1), None)
    a._apply(_no(), _no(), False, None)
    s = a.pad.state
    assert s.rx < 0 and s.ry > 0 and s.ly == 0 and s.lx == 0
    _feed_with_frame(a, decision(action="walk", speed=0.5, hold_seconds=2), None)
    a._apply(_no(), _no(), False, None)
    assert 0 < a.pad.state.ly < 0.5 and a.pad.taps == []  # never taps sprint
    # a given direction is walked as it is: the pin (here: far right) does not turn the camera
    from vision_gps import GpsReading
    pin = GpsReading(True, 1.5, 0.9, 99, (0, 0, 1, 1), (0, 0))
    _feed_with_frame(a, decision(action="walk", hold_seconds=2, stick_x=0.0, stick_y=1.0), None)
    a._apply(pin, _no(), False, None)
    assert a.pad.state.ly == 1 and a.pad.state.rx == 0 and a.pad.state.lx == 0
    a._action_until = 0.0  # time is up: stand still until the next decision
    a._apply(pin, _no(), False, None)
    assert a.pad.state.ly == 0
    a._pool.shutdown(wait=False)


def test_on_foot_stuck_does_not_reverse(tmp_path):
    a, *_ = make_agent(tmp_path)
    a.action = "walk"
    a._pool.submit = lambda *args: Future()
    a._maybe_plan(_scene(1, 1), _no(), _no(), True)
    assert a._unstuck_until == 0.0  # reversing is for vehicles
    a._pool.shutdown(wait=False)


def test_rules_and_overlay():
    rules = system_rules("legend", "BACK", "A")
    assert "- approach:" in rules and "- walk:" in rules and "- look:" in rules and "last metres" in rules
    d = clamp_decision(decision(action="approach", target_x=1.7, target_y=-2))
    assert (d.target_x, d.target_y) == (1.0, 0.0)
    img = _scene(320, 180)
    draw_target(img, _track(0.5, 0.5))
    assert draw_target(img, None) is img


def test_dry_run_is_in_the_telemetry(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.pad = AxesPad()
    a.pad.dry_run = True
    submitted = []
    a._pool.submit = lambda *args: submitted.append(args) or Future()
    a._last_plan_t = time.monotonic() - 60
    a._maybe_plan(_scene(1, 1), _no(), _no(), False)
    telemetry = submitted[0][3]
    assert "dry_run: True" in telemetry and "not a failed press" in telemetry
    a.pad.dry_run = False
    submitted.clear()
    a._pending = None  # the first request is still 'in flight'
    a._last_plan_t = time.monotonic() - 60
    a._maybe_plan(_scene(1, 1), _no(), _no(), False)
    assert "dry_run" not in submitted[0][3]
    a._pool.shutdown(wait=False)


def test_driver_hint_explains_missing_driver():
    from controller import Controller, driver_hint
    assert driver_hint(None) == "" and driver_hint("Dry-run requested") == ""
    win = driver_hint("vgamepad unavailable: Error: VIGEM_ERROR_BUS_NOT_FOUND", platform="win32")
    assert "winget install Alia5.VIIPER" in win  # the driver that is still developed comes first
    assert "winget install --id ViGEm.ViGEmBus" in win and "restart Leonida" in win
    assert "/dev/uinput" in driver_hint("Cannot create a virtual gamepad", platform="linux")
    c = Controller(dry_run=True)  # a requested dry run is not a missing driver
    assert c.dry_run and not c.missing_driver and c.hint == ""


def test_next_picture_waits_until_the_action_shows(tmp_path):
    a, *_ = make_agent(tmp_path)
    calls = []
    a._pool.submit = lambda *args: calls.append(args) or Future()
    for action in ("map_cursor", "interact"):
        calls.clear()
        a._pending = None
        a.action = action
        a._last_plan_t = time.monotonic() - 60  # the interval is long over
        a._action_until = time.monotonic() - 0.1  # just finished: the stream still shows the old screen
        a._maybe_plan(_scene(1, 1), _no(), _no(), False)
        assert calls == []
        a._action_until = time.monotonic() - a.cfg.settle_s - 0.1
        a._maybe_plan(_scene(1, 1), _no(), _no(), False)
        assert len(calls) == 1
    a._pool.shutdown(wait=False)


def test_slow_steps_still_move_the_character(tmp_path):
    for y in (0.5, 0.6, 0.75):
        assert ApproachController().update(_track(0.5, y), speed=0.2).ly >= 0.35
    a, *_ = make_agent(tmp_path)
    a.pad = AxesPad()
    _feed_with_frame(a, decision(action="walk", speed=0.3, hold_seconds=2), None)
    a._apply(_no(), _no(), False, None)
    assert a.pad.state.ly >= 0.35
    a._pool.shutdown(wait=False)


def test_small_camera_turns_are_strong_enough_to_show():
    assert look_stick(0.0) == 0.0 and look_stick(0.02) == 0.0
    assert look_stick(0.4) > 0.6 and look_stick(-0.4) < -0.6  # 0.4 itself hardly moves the camera
    assert look_stick(1.0) == 1.0 and look_stick(-1.0) == -1.0


def test_interact_taps_or_holds_the_button(tmp_path):
    for seconds, held in ((0.3, False), (1.0, False), (1.5, True)):
        a, *_ = make_agent(tmp_path)
        a.pad = AxesPad()
        presses = []
        a.pad.tap = lambda name, duration=0.12: presses.append((name, duration))
        _feed_with_frame(a, decision(action="interact", button="B", hold_seconds=seconds), None)
        assert presses == [("B", 1.5 if held else 0.15)]
        a._pool.shutdown(wait=False)


def test_talk_holds_l2_and_presses_the_button_once(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    import agent as agent_mod
    clock = [100.0]
    monkeypatch.setattr(agent_mod, "time", NS(monotonic=lambda: clock[0], time=lambda: clock[0]))
    a, *_ = make_agent(tmp_path)
    a.pad, taps = AxesPad(), []
    a.pad.tap = lambda b, s=0.1: taps.append((b, clock[0] - 100, a.pad.state.lt))
    _feed_with_frame(a, decision(action="talk", button="Y", hold_seconds=0.3), None)
    held = []
    for _ in range(40):
        a._apply(NS(found=False, color="", error=0.0), NS(found=False, color="", error=0.0), False)
        held.append(a.pad.state.lt)
        clock[0] += 0.1
    (button, after, l2), = taps
    assert button == "Y" and 0.9 < after < 1.2 and l2 == 1.0  # L2 was already down
    assert 20 <= sum(held) <= 24 and held[-1] == 0.0
    a._pool.shutdown(wait=False)


def test_reps_squeeze_and_release_both_triggers(tmp_path):
    a, *_ = make_agent(tmp_path)
    a.pad = AxesPad()
    _feed_with_frame(a, decision(action="reps", hold_seconds=15), None)

    def triggers(after):
        a._action_start = time.monotonic() - after
        a._action_until = a._action_start + 15
        a._apply(_no(), _no(), False, None)
        return a.pad.state.lt, a.pad.state.rt

    assert triggers(0.5) == (1.0, 1.0) and triggers(2.3) == (0.0, 0.0)  # up, then down
    assert triggers(3.7) == (1.0, 1.0) and triggers(15.5) == (0.0, 0.0)  # again; finished
    a._pool.shutdown(wait=False)


@pytest.mark.parametrize("wanted, clicks", [(False, 1), (True, 2)])
def test_runs_with_the_left_stick(tmp_path, wanted, clicks):
    a, *_ = make_agent(tmp_path)
    a.cfg.run_button = "L3"
    a.danger.wanted = wanted
    for i in range(60):  # three seconds of running
        a._press_run(100.0 + i * 0.05)
    assert a.pad.taps == ["L3"] * clicks
    for i in range(20):  # it stood for a while: starts to run again
        a._press_run(110.0 + i * 0.05)
    assert a.pad.taps == ["L3"] * 2 * clicks


def test_other_games_keep_tapping_their_run_button(tmp_path):
    a, *_ = make_agent(tmp_path)
    for i in range(21):
        a._press_run(100.0 + i * 0.05)
    assert set(a.pad.taps) == {"A"} and len(a.pad.taps) >= 3


def test_gta_vi_runs_with_the_left_stick():
    from profiles import GAME_PROFILES
    assert GAME_PROFILES["gta_vi"].run_button == "L3"
