"""Riding on the back wheel, on drawn pictures: a bike from behind whose number plate sinks as the wheel rises."""

import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import agent as agent_mod
import wheelie
from claude_brain import system_rules
from profiles import GAME_PROFILES
from test_agent_targets import decision, feed, make_agent
from wheelie import LOST_S, ROLL_S, STOP_S, Balance, WheelHeight, Wheelie, race_marker

PINK = (150, 60, 225)


def road(plate=100, light=1.0, shirt=(90, 90, 90), marker=None):
    """1024x576: ``plate``: its middle in the crop (None = no bike); ``marker``: x of a pink race marker."""
    f = np.full((576, 1024, 3), 150, np.uint8)
    if plate is not None:
        y = 340 + plate
        f[340:max(341, y - 30), 485:545] = shirt
        f[max(340, y - 30):y - 5, 502:528] = 30  # seat, lamp
        f[y + 6:min(576, y + 60), 506:524] = 25  # tyre
        f[y - 5:y + 6, 502:528] = 215
    f = np.clip(f * light, 0, 255).astype(np.uint8)
    if marker is not None:
        f[80:96, marker - 8:marker + 8] = PINK
    return f


@pytest.mark.parametrize("light,shirt", ((1.0, (90, 90, 90)), (0.35, (90, 90, 90)), (1.15, (40, 90, 60)), (0.8, (200, 200, 200))))
def test_the_plate_is_found_in_any_light_and_clothes(light, shirt):
    w, heights = WheelHeight(), []
    for i, y in enumerate(range(70, 141, 5)):
        h, seen = w(road(y, light, shirt), 5 + i)
        assert seen and abs(w.y - y) <= 3
        heights.append(h)
    assert heights == sorted(heights) and heights[-1] - heights[0] > 40


def test_no_bike_no_plate():
    assert not WheelHeight()(road(None), 5)[1]


def test_a_plate_gone_at_the_bottom_means_nearly_upright():
    w = WheelHeight()
    for y in (110, 120, 130, 138):
        w(road(y), 5)
    h, seen = w(road(None), 5)
    assert not seen and h > 145


def test_race_marker():
    assert race_marker(road(marker=512)) == pytest.approx(0, abs=0.002)
    assert race_marker(road(marker=600)) > 0.05 and race_marker(road(marker=420)) < -0.05
    assert race_marker(road()) is None


def test_gas():
    b = Balance()
    assert abs(b.throttle(b.aim, 0) - b.gas) < 0.02
    assert b.throttle(120, 0) < b.throttle(b.aim, 0) < b.throttle(101, 0)
    assert b.throttle(118, 60) < 0.2  # not high yet, but on the way over
    assert b.throttle(90, 0) == 1.0


def test_it_learns_what_a_bike_needs():
    b = Balance()
    before = b.throttle(105, 0)
    for _ in range(1000):
        b.throttle(105, 0, 0.01)
    assert before < b.throttle(105, 0) <= 1.0
    for _ in range(20000):
        b.throttle(100, 0, 0.01)
    assert b.learnt == b.learn  # not without end


def test_the_settings_of_one_ride_do_not_leak_into_the_next():
    a = Wheelie(0.0)
    a.balance.throttle(90, 0, 0.05)
    assert a.balance.learnt > 0 and Wheelie(0.0).balance.learnt == 0


def simulate(seconds, bike=True, marker=512, dt=0.025, **kw):
    """A crude bike: gas lifts the wheel, weight pulls it down. Above 160 it goes over backwards."""
    ride, now, h, v, fallen, out = Wheelie(0.0), 0.0, 85.0, 0.0, None, []
    rng = np.random.default_rng(3)
    while now < seconds and not ride.done:
        up = now - ROLL_S
        flat = 83 + 17 * max(0.0, min(1.0, 1 - (up - 0.4) / 1.4))
        plate = int(round(flat + (h - 108) / 0.66)) if bike and fallen is None else None
        p = ride.update(road(plate if plate is None or plate < 160 else None, marker=marker), now, **kw)
        lift = p.gas if p.ly < -0.9 else 0.0
        v += dt * (350 * (lift - 0.64) - 3 * (h - 108) - 1.6 * v + rng.normal(0, 60))
        h = max(85.0, h + dt * v)
        if h > 160 and fallen is None:
            fallen = now
        out.append((now, h, p))
        now += dt
    return ride, out, fallen


def test_a_whole_ride(monkeypatch):
    monkeypatch.setattr(wheelie, "MAX_S", 12.0)
    ride, out, fallen = simulate(30)
    assert fallen is None and ride.done and ride.why == "time is up" and ride.seconds > 11
    late = [h for t, h, _ in out if 8 < t < ROLL_S + 12]
    assert 100 < np.mean(late) < 120 and min(late) > 88
    assert all(p.ly == 0 for t, _, p in out if t < ROLL_S)  # rolls first
    assert out[-1][2].gas == 0 and out[-1][2].brake == 0  # lets go at the end


def test_it_stops_when_the_bike_is_gone():
    ride, now = Wheelie(0.0), 0.0
    while not ride.done and now < 20:
        p = ride.update(road(100 if now < ROLL_S + 3 else None), now)
        if now > ROLL_S + 3 + LOST_S + 0.1:
            assert p.gas == 0
        now += 0.02
    assert ride.done and "fell over" in ride.why and 2.5 < ride.seconds < 3.5
    assert now < ROLL_S + 3 + LOST_S + STOP_S + 0.2


def test_not_on_a_motorbike():
    ride, out, _ = simulate(20, bike=False)
    assert ride.done and "motorbike" in ride.why and ride.seconds == 0 and all(p.ly == 0 for _, _, p in out)


def test_steers_towards_the_marker_and_without_one_towards_the_destination():
    for marker, pin, side in ((560, None, 1), (464, None, -1), (None, 0.2, 1), (None, -0.2, -1), (512, 0.5, 0)):
        ride = Wheelie(0.0)
        p = [ride.update(road(100, marker=marker), i * 0.03, lambda: pin) for i in range(10)][-1]
        assert np.sign(p.lx) == side


def test_other_picture_sizes():
    ride = Wheelie(0.0)
    big = cv2.resize(road(100, marker=560), (1920, 1080))
    assert ride.update(big, 0.0).lx > 0


def riding_agent(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.cfg.wheelie = True
    a.pad.axes = []
    a.pad.set_axes = lambda **kw: a.pad.axes.append(kw)
    return a, logs


@pytest.mark.parametrize("spoil", ("game", "dry", "police", "hazard"))
def test_when_there_is_no_wheelie(tmp_path, spoil):
    a, logs = riding_agent(tmp_path)
    a.cfg.wheelie = spoil != "game"
    a.pad.dry_run = spoil == "dry"
    a.danger.wanted = spoil == "police"
    feed(a, decision(action="wheelie", hazards_seen=["vehicle"] if spoil == "hazard" else []))
    assert a.ride is None and a.action == "wait" and any("No wheelie" in s for s in logs)


def test_the_agent_rides_and_then_asks(tmp_path, monkeypatch):
    a, logs = riding_agent(tmp_path)
    now = [100.0]
    monkeypatch.setattr(agent_mod.time, "monotonic", lambda: now[0])
    feed(a, decision(action="wheelie"))
    assert a.ride is not None
    while a.ride is not None and now[0] < 120:
        a._ride_on(road(100 if now[0] < 106 else None))
        now[0] += 0.03
    assert any(x["ly"] == -1.0 and x["rt"] > 0 for x in a.pad.axes) and a.pad.axes[-1]["rt"] == 0
    assert a.action == "wait" and "wheelie is over" in a._foot_event


def test_the_real_loop_keeps_running(tmp_path, monkeypatch):
    monkeypatch.setattr(wheelie, "ROLL_S", 0.2)
    monkeypatch.setattr(wheelie, "STOP_S", 0.1)
    monkeypatch.setattr(wheelie, "MAX_S", 0.6)
    a, logs = riding_agent(tmp_path)
    grabs = []
    cap = SimpleNamespace(crop=None, source_name="test", backend="none", close=lambda: None,
                          grab=lambda: grabs.append(time.monotonic()) or road(100))
    a._capture = cap
    a.brain.usage = SimpleNamespace(calls=0, cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read=0)
    monkeypatch.setattr(a, "_maybe_plan", lambda *x: None)  # no AI
    a.start()
    time.sleep(0.3)
    a.ride = Wheelie(time.monotonic())
    end = time.monotonic() + 10
    while a.ride is not None and time.monotonic() < end:
        time.sleep(0.02)
    after = len(grabs)
    time.sleep(0.4)
    a.stop()
    assert a.ride is None and any("time is up" in s for s in logs) and not any("ERROR" in s for s in logs)
    assert len(grabs) > after  # goes on as usual


@pytest.mark.parametrize("how", ("emergency", "pause", "stop"))
def test_every_way_of_stopping_ends_it(tmp_path, how):
    a, _ = riding_agent(tmp_path)
    feed(a, decision(action="wheelie"))
    {"emergency": a.emergency, "pause": lambda: a.set_paused(True), "stop": a.stop}[how]()
    assert a.ride is None
    a._ride_on(road())
    assert a.pad.axes == []


def test_only_gta_vi_and_the_ai_is_told():
    assert [k for k, g in GAME_PROFILES.items() if g.wheelie] == ["gta_vi"]
    assert "wheelie_available" in system_rules("l", "BACK", "x")


def test_brake_tap_only_when_about_to_tip_over():
    b = Balance()
    assert not b.tipping(108, 0)
    assert not b.tipping(130, 30)
    assert b.tipping(141, 0)
    assert b.tipping(125, 120)  # still lower, but rising fast


def test_it_brakes_when_the_destination_is_reached():
    def ride_with(pin_until, marker=None):
        ride, now = Wheelie(0.0), 0.0
        while not ride.done and now < ROLL_S + 8:
            ride.update(road(100, marker=marker), now, lambda: 0.0 if now < pin_until else None)
            now += 0.03
        return ride
    ride = ride_with(ROLL_S + 3)
    assert ride.done and "destination" in ride.why and 3 < ride.seconds < 5
    assert not ride_with(99).done
    assert not ride_with(0).done  # no destination set at all
