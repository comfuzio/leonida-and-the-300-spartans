"""Scanning with the phone, against a drawn phone and scan camera that react to the controller."""

import math
import time
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import agent as agent_mod
import scan
from claude_brain import system_rules
from profiles import GAME_PROFILES
from scan import MID, Scan, app_chosen, camera_open, back_shown, find_ring, name_shown, ready
from test_agent_targets import decision, feed, make_agent

PINK, BLUE = (230, 160, 230), (225, 190, 90)


def ring(f, x, y, colour=(200, 200, 200)):
    big = np.zeros((17 * 8, 17 * 8), np.uint8)  # drawn large, then made small, as the game does
    fx, fy = x - round(x), y - round(y)
    for k in range(6):
        a, b = (tuple(round((8.5 + o + r * t(k * math.pi / 3)) * 8) for o, t in ((fx, math.sin), (fy, math.cos)))
                for r in (2.2, 4.6))
        cv2.line(big, a, b, 255, 10, cv2.LINE_AA)
    strokes = cv2.resize(big, (17, 17), interpolation=cv2.INTER_AREA)[..., None] / 255
    x, y = round(x), round(y)
    y0, y1, x0, x1 = max(0, y - 8), min(576, y + 9), max(0, x - 8), min(1024, x + 9)
    part = strokes[y0 - y + 8:y1 - y + 8, x0 - x + 8:x1 - x + 8]
    f[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 2
    f[y0:y1, x0:x1] = f[y0:y1, x0:x1] * (1 - part) + np.array(colour) * part


def camera(marker=None, white=False, message=False, back=45, colour=(200, 200, 200), near=True):
    f = np.full((576, 1024, 3), back, np.uint8)
    if near and not message:
        f[518:532, 913:921], f[518:532, 921:930] = BLUE, PINK
        f[518:534, 935:978:3] = 190 if white else 100
        cv2.circle(f, (992, 525), 10, (15, 15, 15), -1)
        f[520:531, 986:998] = 215 if white else 100
    f[546:560, 952:992:3] = 215
    if message:  # the bar with the name instead of the prompt
        f[491:529, 782:1003] = np.clip(np.int16(back) + 60, 0, 255)
        f[504:516, 790:900:4] = 245
    if marker is not None:
        ring(f, *marker, colour)
    return f


def phone(row, last=4):
    """The home screen: ``row`` is chosen, the WAiNK icon is in row ``last``."""
    f = np.full((576, 1024, 3), (180, 175, 120), np.uint8)
    cv2.circle(f, (640, 385), 14, BLUE, -1)
    f[378:400, 640:655][np.hypot(*np.mgrid[-7:15, 0:15]) < 14] = PINK
    if row == last:
        cv2.circle(f, (640, 385), 17, (250, 250, 250), 2)
    return f


class Game:
    """Phone, camera and a marker ``yaw``/``pitch`` pixels away from where the camera looks."""

    def __init__(self, yaw=900.0, pitch=-120.0, visible=True, counts=True, detected=False, app_row=4, rate=(760, 700),
                 shortcut=True, near=True):
        self.x, self.y, self.visible, self.counts, self.detected = yaw, pitch, visible, counts, detected
        self.app_row, self.rate, self.shortcut, self.near = app_row, rate, shortcut, near
        self.state, self.row, self.shown, self.pressed = "world", 0, False, []

    def offset(self):
        return (self.x + 1900) % 3800 - 1900, self.y

    def step(self, p, dt):
        if p.press:
            self.pressed.append(p.press)
            dx, dy = self.offset()
            if p.press == "DPAD_UP":
                self.state = "camera" if self.detected or self.shortcut and p.hold > 1 else "phone" if p.hold < 1 else "world"
            elif p.press == "DPAD_DOWN":
                self.row += 1
            elif p.press == "A" and self.row == self.app_row:
                self.state = "camera"
            elif p.press == "RB" and p.hold > 1 and abs(dx) < 34 and abs(dy) < 24:
                self.shown = self.counts
            elif p.press == "B":
                self.state = {"camera": "phone", "phone": "world"}.get(self.state, "world")
        if self.state == "camera":
            self.x -= p.rx * self.rate[0] * dt
            self.y += p.ry * self.rate[1] * dt

    def picture(self):
        if self.state == "phone":
            return phone(self.row)
        if self.state == "world":
            return np.full((576, 1024, 3), 45, np.uint8)
        dx, dy = self.offset()
        x, y = MID[0] + dx, MID[1] + dy
        seen = self.visible and 12 < x < 1012 and 70 < y < 480
        return camera((x, y) if seen else None, seen and abs(dx) < 30 and abs(dy) < 20, self.shown, near=self.near)


def play(game, s=None, dt=0.04, seconds=140):
    s, t = s or Scan(0.0), 0.0
    while not s.done and t < seconds:
        game.step(s.update(game.picture(), t), dt)
        t += dt
    return s


@pytest.mark.parametrize("back", (5, 45, 120))
def test_the_marker_is_found(back):
    x, y, _ = find_ring(camera((300, 220), back=back))
    assert abs(x - 300) <= 1 and abs(y - 220) <= 1


def test_the_marker_on_a_floodlit_tower():
    f = camera()
    f[:, :297], f[205:209, 280:320] = 150, 120  # a bright wall on the left, a beam above
    ring(f, 300, 220, (190, 190, 190))
    x, y, _ = find_ring(f)
    assert abs(x - 300) <= 1 and abs(y - 220) <= 1


def test_what_is_not_the_marker():
    assert find_ring(camera()) is None
    assert find_ring(camera((300, 220), colour=(200, 220, 100))) is None  # the green destination pin
    assert find_ring(camera((500, 40))) is None  # on the compass
    noise = np.random.default_rng(1).integers(20, 200, (576, 1024, 3), np.uint8)
    assert find_ring(cv2.GaussianBlur(noise, (5, 5), 0)) is None


def test_reading_the_screen():
    assert camera_open(camera()) and not ready(camera()) and ready(camera(white=True))
    assert not camera_open(phone(0)) and not camera_open(np.zeros((576, 1024, 3), np.uint8))
    assert name_shown(camera(message=True)) and name_shown(camera(message=True, back=5))
    assert not name_shown(camera()) and not name_shown(camera(white=True)) and not name_shown(phone(0))
    for start in (782, 784):  # the bar does not always begin at the same place: bright sand beside it is not the bar
        sand = camera(message=True, back=170)
        sand[491:529, 782:1003] = 170
        sand[491:529, start:1007] = 50
        sand[504:516, 791:900:4] = 245
        assert name_shown(sand), start
    leaves = cv2.GaussianBlur(np.random.default_rng(2).integers(0, 256, (576, 1024, 3), np.uint8), (5, 5), 0)
    leaves[546:560, 952:992:3] = 215
    assert not name_shown(leaves)
    assert app_chosen(phone(4)) is True and app_chosen(phone(3)) is False
    assert app_chosen(np.full((576, 1024, 3), 45, np.uint8)) is None


@pytest.mark.parametrize("yaw,pitch", ((0, 0), (300, -100), (-420, 90), (900, -120), (1850, -260), (-1200, 40)))
def test_a_whole_scan(yaw, pitch):
    g = Game(yaw, pitch)
    s = play(g)
    assert s.done and s.ok, s.why
    assert g.pressed.count("RB") == 1 and g.state == "world"


@pytest.mark.parametrize("rate", ((400, 300), (1100, 1100), (760, 300)))
def test_it_learns_how_fast_the_camera_turns(rate):  # the game has a setting for it
    s = play(Game(700, -180, rate=rate))
    assert s.ok, s.why


class Slow(Game):
    """As it was seen through a stream: a push first does nothing (``idle`` s), and the picture is ``late`` s old."""

    def __init__(self, *a, idle, late, **k):
        super().__init__(*a, **k)
        self.idle, self.late, self.pushed, self.t, self.past = idle, late, [0.0, 0.0], 0.0, []

    def step(self, p, dt):
        self.pushed = [on + dt if v else 0.0 for on, v in zip(self.pushed, (p.rx, p.ry))]
        rx, ry = (v if on > self.idle else 0.0 for v, on in zip((p.rx, p.ry), self.pushed))
        super().step(replace(p, rx=rx, ry=ry), dt)
        self.t += dt
        self.past.append((self.t, self.x, self.y, self.state, self.row, self.shown))
        while len(self.past) > 1 and self.past[1][0] <= self.t - self.late:
            self.past.pop(0)

    def picture(self):
        if not self.past:
            return super().picture()
        now = self.x, self.y, self.state, self.row, self.shown
        _, self.x, self.y, self.state, self.row, self.shown = self.past[0]
        f = super().picture()
        self.x, self.y, self.state, self.row, self.shown = now
        return f


@pytest.mark.parametrize("rate, idle, late", (((900, 250), 0.05, 0.3), ((800, 130), 0.06, 0.35), ((800, 1200), 0.03, 0.3),
                                              ((750, 700), 0.02, 0.35)))
@pytest.mark.parametrize("yaw, pitch", ((6, -62), (300, 110)))
def test_a_slow_view_and_a_late_picture(rate, idle, late, yaw, pitch):
    """On 31 December a short push up moved the view by a few pixels only: it gave up beside the right marker."""
    s = play(Slow(yaw, pitch, rate=rate, idle=idle, late=late))
    assert s.ok and not s._skipped, s.why


def test_without_the_shortcut_it_goes_through_the_phone():
    g = Game(shortcut=False)
    s = play(g)
    assert s.ok, s.why
    assert g.pressed[:2] == ["DPAD_UP"] * 2 and g.pressed[2:6] == ["DPAD_DOWN"] * 4 and g.pressed[6] == "A"
    g = Game()
    assert play(g).ok and g.pressed[:2] == ["DPAD_UP", "RB"]


def test_a_cloud_behind_the_prompt():
    f = camera(back=250)
    assert camera_open(f) and not ready(f)
    assert ready(camera(back=250, white=True))


def test_the_camera_opens_directly_when_the_game_offers_it():
    g = Game(detected=True)
    assert play(g).ok and "A" not in g.pressed


@pytest.mark.parametrize("shortcut", (True, False))
def test_nothing_near_enough_ends_after_one_round(shortcut):
    g, s, t = Game(visible=False, near=False, shortcut=shortcut), Scan(0.0), 0.0
    while not s.done and t < 60:
        g.step(s.update(g.picture(), t), 0.04)
        t += 0.04
    assert s.done and not s.ok and "go closer" in s.why and g.state == "world" and t < (13 if shortcut else 19)


def test_back_alone_is_the_camera_too():
    assert back_shown(camera(near=False)) and not camera_open(camera(near=False))
    assert not back_shown(np.full((576, 1024, 3), 230, np.uint8)) and not back_shown(phone(0))


def test_no_marker_anywhere():
    g = Game(visible=False)
    s = play(g)
    assert s.done and not s.ok and "no marker" in s.why and "RB" not in g.pressed and g.state == "world"


def test_a_vehicle_with_a_marker_does_not_hold_it_up():
    g = Game(1300, -60)

    def picture():  # Lucia's bike stands in the way of the search and carries a marker as well
        f = Game.picture(g)
        if g.state == "camera":
            x = MID[0] + (g.x - 800 + 1900) % 3800 - 1900
            if 12 < x < 1012 and 70 < MID[1] + g.y + 60 < 480:
                ring(f, x, MID[1] + g.y + 60)
        return f
    g.picture = picture
    s = play(g)
    assert s.ok, s.why


def test_the_game_does_not_count_it():
    s = play(Game(counts=False))
    assert s.done and not s.ok and "did not take" in s.why


def test_a_refused_scan_does_not_end_the_search():
    g = Game(1100, -60)
    plain = g.step

    def step(p, dt):  # the first offer comes from a vehicle that drives off
        plain(p, dt)
        g.van = g.van and "RB" not in g.pressed
    g.van, g.step, picture = True, step, g.picture

    def look():
        f = picture()
        return camera(white=True) if g.van and g.state == "camera" and 500 < g.x < 800 else f
    g.picture = look
    s = play(g)
    assert s.ok, s.why
    assert g.pressed.count("RB") >= 2


def test_the_app_is_missing():
    g = Game(app_row=99)
    s = Scan(0.0)
    g.picture = lambda: phone(0) if g.state == "phone" else np.full((576, 1024, 3), 45, np.uint8)
    play(g, s)
    assert s.done and not s.ok and "not found" in s.why and "A" not in g.pressed


def test_other_picture_sizes():
    s = Scan(0.0)
    s.update(cv2.resize(camera(), (1920, 1080)), 0.0)
    assert s._step == s._search


def scanning_agent(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.cfg.scan = True
    a.pad.axes, a.pad.taps, a.pad.rumble = [], [], None
    a.pad.set_axes = lambda **kw: a.pad.axes.append(kw)
    a.pad.tap = lambda b, d=0.12: a.pad.taps.append((b, d))
    return a, logs


@pytest.mark.parametrize("spoil", ("game", "dry", "police", "enemy"))
def test_when_there_is_no_scan(tmp_path, spoil):
    a, logs = scanning_agent(tmp_path)
    a.cfg.scan = spoil != "game"
    a.pad.dry_run = spoil == "dry"
    a.danger.wanted = spoil == "police"
    feed(a, decision(action="scan", hazards_seen=["hostile_npc"] if spoil == "enemy" else []))
    assert a.scan is None and a.action == "wait" and any("No scan" in s for s in logs)


def test_the_agent_scans_and_then_asks(tmp_path, monkeypatch):
    a, logs = scanning_agent(tmp_path)
    now, g = [100.0], Game()
    monkeypatch.setattr(agent_mod.time, "monotonic", lambda: now[0])
    feed(a, decision(action="scan"))
    while a.scan is not None and now[0] < 240:
        n = len(a.pad.taps)
        a._scan_on(g.picture())
        press, hold = a.pad.taps[n] if len(a.pad.taps) > n else ("", 0.0)
        g.step(SimpleNamespace(rx=a.pad.axes[-1]["rx"], ry=a.pad.axes[-1]["ry"], press=press, hold=hold), 0.04)
        now[0] += 0.04
    assert a.scan is None and a.action == "wait" and "the scan worked" in a._foot_event
    assert any("Scan done" in s for s in logs) and a.pad.axes[-1]["rx"] == 0


def test_the_real_loop_runs_it(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "MAX_S", 0.5)
    a, logs = scanning_agent(tmp_path)
    a._capture = SimpleNamespace(crop=None, source_name="test", backend="none", close=lambda: None, grab=lambda: camera())
    a.brain.usage = SimpleNamespace(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    monkeypatch.setattr(a, "_maybe_plan", lambda *x: None)  # no AI
    a.start()
    time.sleep(0.2)
    a.scan = Scan(time.monotonic())
    end = time.monotonic() + 10
    while a.scan is not None and time.monotonic() < end:
        time.sleep(0.02)
    a.stop()
    assert a.scan is None and any("took too long" in s for s in logs) and not any("ERROR" in s for s in logs)


@pytest.mark.parametrize("how", ("emergency", "pause", "stop"))
def test_every_way_of_stopping_ends_it(tmp_path, how):
    a, _ = scanning_agent(tmp_path)
    feed(a, decision(action="scan"))
    {"emergency": a.emergency, "pause": lambda: a.set_paused(True), "stop": a.stop}[how]()
    a.pad.axes.clear()
    assert a.scan is None
    a._scan_on(camera())
    assert a.pad.axes == []


def test_only_gta_vi_and_the_ai_is_told():
    assert [k for k, g in GAME_PROFILES.items() if g.scan] == ["gta_vi"]
    assert "scan_available" in system_rules("l", "BACK", "x")
