"""The game's own autodrive, in an imitation of GTA VI that follows the rules seen on a PS5."""

from concurrent.futures import Future
from functools import lru_cache
from types import SimpleNamespace as NS

import numpy as np
import pytest

import agent as agent_mod
from agent import Agent, AgentConfig, Callbacks
from autodrive import GTA_VI_COMBO, OLD_COMBO, cinematic, combo_text, press_plan, prompt_shown
from claude_brain import BrainResult
from profiles import GAME_PROFILES, parse_combo
from test_agent_targets import FakePad, decision
from vision_gps import GpsReading, MapSpeed


@lru_cache(maxsize=64)
def picture(seed=0, bars=False, prompt=False, minimap=False, h=360, w=640):
    f = np.random.default_rng(seed).integers(40, 220, (h // 40, w // 40, 3), np.uint8).repeat(40, 0).repeat(40, 1)
    if bars:
        f[:int(0.055 * h)] = f[int(0.945 * h):] = 0
    if prompt:
        f[int(0.952 * h):int(0.972 * h), int(0.86 * w):int(0.98 * w):2] = 255
    if minimap:
        f[int(0.76 * h):int(0.97 * h), int(0.017 * w):int(0.234 * w)] = 150
    return f


def test_the_bars_and_the_prompt():
    assert not cinematic(picture()) and not cinematic(np.zeros((720, 1280, 3), np.uint8))
    for h, w in ((360, 640), (720, 1280), (1080, 1920), (2160, 3840)):
        assert cinematic(picture(bars=True, h=h, w=w)) and not prompt_shown(picture(bars=True, h=h, w=w))
        shown = picture(bars=True, prompt=True, minimap=True, h=h, w=w)
        assert cinematic(shown) and prompt_shown(shown)


def test_options_is_pressed_while_dpad_down_is_held():
    steps = parse_combo(GTA_VI_COMBO)
    assert steps == [("DPAD_DOWN", 0.7), ("+START", 0.15), ("B", 1.5)] == list(AgentConfig().autodrive_combo)
    assert parse_combo(combo_text(steps)) == steps
    assert [p[:2] for p in press_plan(steps, 0.6)] == [
        ("hold", "DPAD_DOWN"), ("hold", "START"), ("release", "START"), ("release", "DPAD_DOWN"), ("hold", "B"),
        ("release", "B")]
    assert press_plan(parse_combo("A, B:2"), 0.6) == [
        ("hold", "A", 0.15), ("release", "A", 0.6), ("hold", "B", 2.0), ("release", "B", 0.0)]
    with pytest.raises(ValueError):
        parse_combo("DPAD_DOWN+FLY")
    assert GAME_PROFILES["gta_vi"].autodrive_bars and GAME_PROFILES["gta_vi"].autodrive_combo != OLD_COMBO


class Pad(FakePad):
    def __init__(self):
        super().__init__()
        self.state = NS(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0, buttons=set())

    def release_all(self):
        self.state = NS(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0, buttons=set())

    def hold(self, b): self.state.buttons.add(b)
    def release(self, b): self.state.buttons.discard(b)

    def set_axes(self, **kw):
        for k, v in kw.items():
            setattr(self.state, k, v)


class World:
    """One vehicle on a straight road, and a player's view of it."""

    def __init__(self, monkeypatch, answer="follow_gps", distance=2000.0, color="teal", works=True, camera=True,
                 blocked=False, dry_run=False, **cfg):
        self.now, self.calls, self.logs = 1000.0, [], []
        self.left, self.color, self.works, self.camera, self.blocked = distance, color, works, camera, blocked
        self.rolls = self.driving = self.bars = False
        self.route = True
        self.prompt_until, self.removed_destination, self.frame_no = 0.0, False, 0
        self.held: dict[str, float] = {}
        monkeypatch.setattr(agent_mod, "time", NS(monotonic=lambda: self.now, time=lambda: self.now))
        monkeypatch.setattr(agent_mod, "destination_on_minimap", lambda _f, _r: self.left < 150)
        monkeypatch.setattr(agent_mod, "destination_close", lambda _f, _r: False)
        monkeypatch.setattr("vision_gps.time", NS(monotonic=lambda: self.now))
        cfg = {"autodrive_bars": True, "objective": "go", **cfg}
        self.pad = Pad()
        self.pad.dry_run = dry_run
        self.a = Agent(AgentConfig(**cfg), self.pad, NS(usage=NS(calls=0, cost_usd=0.0), model="m"), None,
                       Callbacks(log=self.logs.append))
        self.a.stuck = NS(moving=False, last_diff=9.0, threshold=2.2, reset=lambda: None)
        self.answer = answer if callable(answer) else lambda _w: decision(action=answer, hold_seconds=3, speed=0.8)

        def submit(_fn, _jpeg, _objective, telemetry, _history):
            self.calls.append((self.now, telemetry.splitlines()[0]))
            f = Future()
            f.set_result(BrainResult(self.answer(self), 0.1, 0.0, 1, 1, "m"))
            return f
        self.a._pool = NS(submit=submit)

    def _buttons(self):
        down = self.pad.state.buttons
        for b in down - self.held.keys():
            self.held[b] = self.now
            if b == "START":
                assert "DPAD_DOWN" in down, "that opens the pause menu"
                self.bars_t = self.now
                self.bars = self.camera
            self.bars_at_press = self.bars
        for b in list(self.held):
            t = self.now - self.held[b]
            if b == "B" and t > 1.0:
                if not self.bars:
                    self.removed_destination = True
                elif self.rolls and self.works and not self.driving:
                    self.driving, self.prompt_until = True, self.now + 5
            if b == "DPAD_DOWN" and t > 0.85 and self.bars and self.bars_at_press and self.now - self.bars_t > 2:
                self.bars = self.driving = False
            if b not in down:
                del self.held[b]

    def run(self, seconds, until=None):
        end = self.now + seconds
        while self.now < end and not self.a.paused and not (until and until()):
            self.now += 0.1
            self._buttons()
            s = self.pad.state
            if self.driving:
                self.left -= 2.0
                if self.left <= 5:
                    self.driving = False
            elif s.rt > 0.2 and not self.blocked:
                self.left -= 1.0
            self.rolls = self.driving or (s.rt > 0.2 and not self.blocked)
            self.a.stuck.moving = self.rolls and s.rt > 0.2 and not self.bars
            self.frame_no += 1
            prompt = self.bars and (not self.driving or self.now < self.prompt_until)
            frame = picture(self.frame_no % 7, self.bars, prompt)
            seen = self.route and not self.bars and self.left > 5
            reading = GpsReading(seen, 0.0, 0.0, 99, (20, 540, 300, 700), (160, 660), self.color if seen else None)
            compass = NS(found=seen, error=0.0, distance=None)
            self.a._collect_planner()
            if self.a.paused:
                return
            self.a._watch_autodrive(frame, reading, compass)
            self.a._maybe_plan(frame, reading, compass, False)
            if self.a._macro or self.a._macro_held:
                self.a._run_macro(reading)
            else:
                self.a._apply(reading, compass, False, frame)

    def text(self):
        return "\n".join(self.logs)


def test_a_long_trip_from_start_to_arrival(monkeypatch):
    w = World(monkeypatch)
    w.run(300, until=lambda: w.left <= 5)
    assert "Long trip" in w.text() and "the game is driving" in w.text()
    before = len(w.calls)
    assert before <= 3  # the first look, and hardly any on the way
    w.run(12)
    assert not w.bars and not w.a.autodriving and not w.removed_destination
    assert "destination is reached" in w.calls[before][1]


@pytest.mark.parametrize("presses", (0, 1, 2))
def test_faster_once_the_game_drives(monkeypatch, presses):
    w = World(monkeypatch, autodrive_faster=presses)
    pulls, before = [], [0.0]

    def set_axes(**kw):
        if w.driving and w.a.autodriving:
            if kw["rt"] > 0.5 and before[0] <= 0.5:
                pulls.append(w.now)
            assert kw["lx"] == 0 and kw["lt"] == 0
            before[0] = kw["rt"]
        Pad.set_axes(w.pad, **kw)
    w.pad.set_axes = set_axes
    w.run(300, until=lambda: w.left <= 5)
    assert "the game is driving" in w.text() and len(pulls) == presses


def test_the_ai_asks_for_autodrive_in_a_parked_car(monkeypatch):
    w = World(monkeypatch, answer="autodrive", autodrive_long=False)
    w.run(12, until=lambda: w.driving)
    assert w.driving and w.a.action == "autodrive"
    n = len(w.calls)
    w.run(60)
    assert w.a.autodriving and len(w.calls) == n  # not asked every few seconds any more


def test_circle_is_not_pressed_without_the_camera(monkeypatch):
    w = World(monkeypatch, camera=False)
    w.run(120)
    assert not w.removed_destination and not w.a.autodriving
    assert w.text().count("camera did not come up") == 2 and w.a._autodrive_failed  # two attempts, then none
    assert any("a menu may be open" in c[1] for c in w.calls)


def test_when_the_game_does_not_take_over(monkeypatch):
    w = World(monkeypatch, works=False)
    w.run(200)
    assert w.text().count("did not take over") == 2 and w.a._autodrive_failed
    assert not w.bars and w.a.action == "follow_gps" and w.pad.state.rt > 0.2  # back in the normal camera


@pytest.mark.parametrize("why", ["short", "mission", "off", "hazard", "no autodrive"])
def test_when_leonida_keeps_driving_itself(monkeypatch, why):
    answer = (lambda _w: decision(action="follow_gps", speed=0.8, hazards_seen=["pedestrian"])) if why == "hazard" else "follow_gps"
    w = World(monkeypatch, answer=answer, distance=100.0 if why == "short" else 5000.0,
              color="yellow" if why == "mission" else "teal", autodrive_long=why != "off",
              autodrive_available=why != "no autodrive")
    w.run(8 if why == "short" else 60)
    assert not w.a.autodriving and "sending" not in w.text()


def test_a_blocked_vehicle_does_not_start_it(monkeypatch):
    w = World(monkeypatch, answer="autodrive", blocked=True)
    w.run(70)
    assert "sending" not in w.text() and w.a._autodrive_failed
    assert "did not get rolling" in w.text()


def test_the_map_is_opened_after_leaving_the_camera(monkeypatch):
    answers = iter(["follow_gps", "open_map"])
    w = World(monkeypatch, answer=lambda _w: decision(action=next(answers, "wait"), speed=0.8))
    w.run(60, until=lambda: w.a.autodriving)
    w.a._foot_event = "test"
    w.run(3, until=lambda: "BACK" in w.pad.state.buttons)
    assert "BACK" in w.pad.state.buttons and not w.bars and not w.a.autodriving


def test_a_vehicle_that_stands_during_autodrive_is_reported(monkeypatch):
    w = World(monkeypatch, distance=1e6, answer=lambda _w: decision(
        action="autodrive" if _w.driving else "follow_gps", speed=0.8))
    w.run(60, until=lambda: w.a._autodrive_engaged)
    w.a.stuck.last_diff = 0.5
    n = len(w.calls)
    w.run(50)
    assert len(w.calls) == n
    w.run(20)
    assert "has not moved for a minute" in w.calls[n][1] and w.a.autodriving
    w.a.stuck.last_diff = 9.0
    n = len(w.calls)
    w.run(700)
    assert 1 <= len(w.calls) - n <= 3 and "still autodriving?" in w.calls[-1][1]


def test_brakes_when_the_camera_ends_on_the_way(monkeypatch):
    w = World(monkeypatch, answer=lambda w: decision(action="wait" if w.a._brake_t else "follow_gps", speed=0.8))
    w.a.gps = NS(shown=True)
    speed = [30.0]
    w.a._map_speed = NS(reset=lambda: None, update=lambda *_: speed[0])
    w.run(60, until=lambda: w.a._autodrive_engaged)
    w.run(5)
    assert "RB" not in w.pad.state.buttons
    w.bars = w.driving = False
    w.run(1.5)
    assert w.pad.state.lt > 0.5 and w.pad.state.rt == 0 and "RB" not in w.pad.state.buttons
    speed[0] = 3.0
    w.run(0.3)
    assert "RB" in w.pad.state.buttons and w.pad.state.lt == 0  # L2 would reverse
    w.run(1.8)
    assert "RB" in w.pad.state.buttons and any("look why" in c[1] for c in w.calls)
    w.run(1.5)
    assert "RB" not in w.pad.state.buttons
    w.answer = lambda _w: decision(action="follow_gps", speed=0.8)
    w.run(300, until=lambda: w.left <= 5)
    assert w.text().count("braking") == 1  # not on a normal arrival


def test_no_foot_brake_when_the_vehicle_stands_or_the_speed_is_unknown(monkeypatch):
    for speed in (0.2, None):
        w = World(monkeypatch, answer=lambda w: decision(action="wait" if w.a._brake_t else "follow_gps", speed=0.8))
        w.a.gps = NS(shown=True)
        w.a._map_speed = NS(reset=lambda: None, update=lambda *_, v=speed: v)
        w.run(60, until=lambda: w.a._autodrive_engaged)
        w.bars = w.driving = False
        for _ in range(30):
            w.run(0.1)
            assert w.pad.state.lt == 0  # it would reverse into the car behind
        assert "RB" in w.pad.state.buttons


def test_the_speed_is_read_from_the_minimap():
    chart = np.random.default_rng(3).integers(60, 200, (40, 40, 3), np.uint8).repeat(12, 0).repeat(12, 1)
    for per_second in (0, 40):
        m, got = MapSpeed(), None
        for k in range(8):
            y = 100 - round(per_second * k * 0.1)
            got = m.update(k * 0.1, chart[y:y + 124, 100:324], (0, 0, 224, 124), (112, 93))
        assert got == pytest.approx(per_second, abs=4)


def test_drives_on_as_soon_as_the_ai_has_looked(monkeypatch):
    w = World(monkeypatch)
    w.a.gps = NS(shown=True)
    w.a._map_speed = NS(reset=lambda: None, update=lambda *_: 20.0)
    w.run(60, until=lambda: w.a._autodrive_engaged)
    w.bars = w.driving = False
    w.run(3)
    assert "braking" in w.text() and "RB" not in w.pad.state.buttons and w.pad.state.rt > 0.2


def test_pausing_lets_go_of_the_buttons(monkeypatch):
    w = World(monkeypatch)
    w.run(60, until=lambda: "DPAD_DOWN" in w.pad.state.buttons)
    w.a.set_paused(True)
    assert not w.pad.state.buttons and not w.a._macro and not w.a._macro_held


def test_a_dry_run_only_plays_the_sequence(monkeypatch):
    w = World(monkeypatch, answer="autodrive", dry_run=True)
    w.pad.hold = lambda b: None
    w.run(12)
    assert "sequence sent" in w.text() and "NOT engage" in w.text()


def test_a_game_without_black_bars(monkeypatch):
    w = World(monkeypatch, autodrive_bars=False)
    w.run(300, until=lambda: w.left <= 5)
    assert w.a.autodriving and w.text().count("sequence sent") == 1 and len(w.calls) <= 3
    w.left, w.bars = 100.0, False  # the minimap comes back
    n = len(w.calls)
    w.run(5)
    assert "minimap returned" in w.calls[n][1]


def test_what_happened_is_told_even_after_a_long_gap(monkeypatch):
    w = World(monkeypatch, autodrive_long=False)
    w.run(20)
    w.a._foot_event = "something happened"
    w.run(1)
    assert "something happened" in w.calls[-1][1]
