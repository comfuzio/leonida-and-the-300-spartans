"""Keeping distance: a camera behind a vehicle on a straight road, drawn as boxes instead of pictures."""

from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

import agent_parts
from agent import Agent, AgentConfig, Callbacks
from test_agent_targets import FakePad, decision
from traffic import (ASK_S, FOCAL, LOOK_S, LOOK_STANDING_S, METRES, OWN_FRONT_M, OWN_M, WAIT_S, Box, Detector, Sight, Traffic, Walker, distance, in_the_way,
                     own_vehicle)
from vision_gps import GpsReading

OWN = Box("car", 0.9, 0.36, 0.55, 0.64, 0.88)


def seen(gap, beside=0.0, kind="car", scale=1.0, wide=1.0):
    """What the camera shows of something ``gap`` metres before the bumper and ``beside`` metres to the right."""
    far = gap + OWN_FRONT_M
    w, h = (METRES[kind][0] * wide * FOCAL / far * scale, METRES[kind][1] * FOCAL / far * 16 / 9 * scale)
    x = 0.5 + beside * FOCAL / far
    low = 0.43 + 1.75 * FOCAL / far * 16 / 9
    return Box(kind, 0.8, x - w / 2, low - h, x + w / 2, low)


def test_the_model_loads_and_sees_nothing_in_an_empty_picture():
    d = Detector()
    for shape in ((576, 1024, 3), (1080, 1920, 3), (720, 960, 3)):
        assert d(np.full(shape, 90, np.uint8), (10, 400, 200, 500)) == []


def test_the_players_own_vehicle():
    assert own_vehicle([seen(20), OWN, seen(3, 4)]) == OWN
    assert own_vehicle([seen(20)]) is None
    aside = Box("car", 0.8, 0.18, 0.54, 0.75, 0.93)  # the camera looks at its side after getting in
    assert own_vehicle([aside]) == aside and in_the_way([aside], aside) is None


@pytest.mark.parametrize("gap", (3, 10, 25))
def test_distance(gap):
    assert distance(seen(gap), OWN) - OWN_FRONT_M == pytest.approx(gap, abs=0.5)
    assert distance(seen(gap, 4, wide=2.4), OWN) - OWN_FRONT_M == pytest.approx(gap, abs=0.5)  # from the side


def test_what_is_in_the_way():
    assert in_the_way([OWN, seen(12)], OWN).gap == pytest.approx(12, abs=0.5)
    assert in_the_way([OWN, seen(12), seen(6, kind="person")], OWN).box.kind == "person"
    for beside in (-3.6, 3.6):  # the next lane, the kerb
        assert in_the_way([OWN, seen(12, beside)], OWN) is None
    assert in_the_way([seen(12)], None) is None  # perhaps that is itself
    rider, bike = Box("person", 0.9, 0.45, 0.5, 0.55, 0.8), Box("motorcycle", 0.6, 0.47, 0.6, 0.53, 0.9)
    assert in_the_way([rider, bike], own_vehicle([rider, bike])) is None


def test_a_car_crossing_in_front_of_the_bike():
    """Sizes from a recorded picture: a pickup right in front, its wheels as low as the rider's feet."""
    rider = Box("person", 0.7, 0.46, 0.51, 0.54, 0.80)
    assert in_the_way([rider, Box("car", 0.7, 0.47, 0.50, 0.92, 0.82)], rider).gap < 2
    far = in_the_way([rider, Box("car", 0.4, 0.42, 0.46, 0.54, 0.55)], rider)  # half hidden, across the junction
    assert far.gap > 15


def drive(gap, lead, speed=14.0, seconds=30.0, miss=0.15, beside=0.0, seed=1):
    """The controller in a simple vehicle behind another one. -> (smallest gap, last gap, last speed, brake used)"""
    rng, t, now, smallest, used, lead_v = np.random.default_rng(seed), Traffic(), 100.0, gap, 0.0, 0.0
    looks = 0
    while now < 100.0 + seconds:
        now += 0.04
        looks += 1
        if looks % 3 == 0 and rng.random() > miss:
            boxes = [OWN]
            if 0 < gap < 60:
                boxes.append(seen(gap, beside, scale=1 + rng.normal(0, 0.03)))
            t.see(boxes, 0.0, now - 0.05)
        gas, brake = t.limit(0.65, 0.0, now)
        used = max(used, brake)
        lead_v = lead(now - 100.0)
        speed = max(0.0, speed + 0.04 * (6.0 * gas - 9.0 * brake - 0.25 * speed))
        gap += 0.04 * (lead_v - speed)
        smallest = min(smallest, gap)
    return smallest, gap, speed, used


@pytest.mark.parametrize("seed", range(4))
def test_stops_behind_a_standing_car(seed):
    smallest, gap, speed, _ = drive(40, lambda _t: 0.0, seed=seed)
    assert smallest > 0.8 and gap < 9 and speed < 0.5


@pytest.mark.parametrize("seed", range(4))
def test_follows_a_slower_car(seed):
    smallest, gap, speed, _ = drive(35, lambda _t: 7.0, seed=seed)
    assert smallest > 1.5 and gap < 45 and speed == pytest.approx(7.0, abs=3.5)


def test_the_car_in_front_brakes_and_drives_on():
    smallest, _, speed, _ = drive(18, lambda t: 13.0 if t < 5 else max(0.0, 13 - 5 * (t - 5)) if t < 14 else 12.0)
    assert smallest > 0.5 and speed > 5


def test_no_brake_for_the_next_lane_or_a_faster_car():
    assert drive(40, lambda _t: 0.0, seconds=3, beside=3.6)[3] == 0.0
    assert drive(15, lambda _t: 20.0)[3] == 0.0


def test_the_ai_is_asked_and_then_it_goes():
    t, now, events = Traffic(), 0.0, []
    while now < WAIT_S + 5:
        now += 0.12
        t.see([OWN, seen(2.0)], 0.0, now)
        t.limit(0.6, 0.0, now)
        events.append((round(now), t.event(now)))
    asked = [e for e in events if e[1]]
    assert [e[1] for e in asked] == ["ask", "go"]
    assert asked[0][0] == pytest.approx(ASK_S, abs=1.5) and asked[1][0] == pytest.approx(WAIT_S, abs=1.5)
    assert t.limit(0.6, 0.0, now) == (0.6, 0.0)  # for ten seconds it may try to get past


def test_half_of_its_own_vehicle_is_not_another_car():
    t = Traffic()
    for i in range(8):
        t.see([OWN], 0.0, i * 0.12)
    low, cab = Box("car", 0.8, 0.36, 0.68, 0.64, 0.88), Box("car", 0.6, 0.42, 0.55, 0.58, 0.69)
    t.see([low, cab], 0.0, 1.0)
    t.see([low, cab], 0.0, 1.1)
    assert t.ahead is None


class Pad(FakePad):
    def set_axes(self, **kw):
        for k, v in kw.items():
            setattr(self.state, k, v)


def make(monkeypatch, boxes, growth=0.0, **cfg):
    clock, logs = NS(now=100.0), []
    agent_parts.replace(monkeypatch, "time", NS(monotonic=lambda: clock.now, time=lambda: clock.now))
    monkeypatch.setattr("vision_gps.time", NS(monotonic=lambda: clock.now))
    a = Agent(AgentConfig(objective="go", **{"keep_distance": True, **cfg}), Pad(),
              NS(usage=NS(calls=0, cost_usd=0.0), model="m"), None, Callbacks(log=logs.append))

    def submit(what, *_):
        f = Future()
        if isinstance(boxes, Exception):
            f.set_exception(boxes)
        else:
            f.set_result(boxes if what == a._look_ahead else growth)
        return f
    a._look_pool = NS(submit=submit)
    a.action, a.decision = "follow_gps", decision(action="follow_gps", speed=0.9)
    reading = GpsReading(True, 0.0, 0.0, 99, (20, 540, 300, 700), (160, 660), "teal")
    frame = np.zeros((90, 160, 3), np.uint8)

    def run(seconds):
        end = clock.now + seconds
        while clock.now < end:
            clock.now += 0.05
            a._apply(reading, NS(found=False, error=0.0, distance=None), False, frame)
    return a, run, logs


def test_the_agent_brakes_for_something_unknown(monkeypatch):
    a, run, logs = make(monkeypatch, [OWN], growth=0.9)
    run(1)
    assert a.pad.state.rt == 0.0 and a.pad.state.lt > 0.5
    assert any("comes closer fast" in line for line in logs)


def test_the_agent_waits_behind_a_car(monkeypatch):
    a, run, logs = make(monkeypatch, [OWN, seen(2.0)])
    run(2)
    assert a.pad.state.rt == 0.0 and a.traffic.waiting
    run(ASK_S)
    assert "standing behind a car" in a._foot_event
    run(WAIT_S - ASK_S - 1.4)
    assert a._unstuck_until > 0 and any("blocked for a long time" in line for line in logs)


@pytest.mark.parametrize("boxes, cfg", (([OWN], {}), ([OWN, seen(2.0)], {"keep_distance": False}),
                                        (RuntimeError("no model"), {})))
def test_the_agent_drives(monkeypatch, boxes, cfg):
    a, run, logs = make(monkeypatch, boxes, **cfg)
    run(2)
    assert a.pad.state.rt > 0.2 and a.pad.state.lt == 0.0
    assert sum("recognition failed" in line for line in logs) == isinstance(boxes, Exception)


def test_a_car_that_appears_close_in_front_is_braked_for_at_once():
    t, now = Traffic(), 0.0
    while now < 6.0:
        now += 0.03
        t.see([OWN], 0.0, now)
        assert t.limit(0.6, 0.0, now) == (0.6, 0.0)
    for _ in range(2):
        now += 0.12
        t.see([OWN, seen(8)], 0.0, now)
    gas, brake = t.limit(0.6, 0.0, now)
    assert gas == 0.0 and brake > 0.5
    slow = Traffic()  # not when it hardly moves
    for i in range(2):
        slow.see([OWN, seen(8)], 0.0, i * 0.12)
    assert slow.limit(0.6, 0.0, 0.2) == (0.3, 0.0)


def test_somebody_beside_the_door_is_not_the_own_vehicle():
    by_the_door = Box("person", 0.9, 0.36, 0.56, 0.48, 0.95)
    assert own_vehicle([by_the_door], OWN) is None
    assert own_vehicle([by_the_door, seen(4, -3)], OWN) is None


def test_a_car_beside_it_is_not_in_the_way():
    beside = Box("truck", 0.8, 0.63, 0.46, 0.98, 0.86)
    assert in_the_way([OWN, beside], OWN) is None
    touching = Box("car", 0.8, 0.53, 0.47, 0.98, 0.88)  # parked at the kerb, so near that the boxes overlap
    assert in_the_way([OWN, touching], OWN) is None


def test_it_waits_when_the_model_takes_both_cars_for_one():
    t, now = Traffic(), 0.0
    for _ in range(8):
        now += 0.12
        t.see([OWN, seen(3)], 0.0, now)
        t.limit(0.6, 0.0, now)
    both = Box("truck", 0.7, 0.33, 0.44, 0.67, 0.9)
    for i in range(60):  # seven seconds, now and then nothing at all
        now += 0.12
        t.see([both] if i % 8 else [], 0.0, now)
        assert t.limit(0.6, 0.0, now)[0] == 0.0
    assert t.own == OWN
    for _ in range(25):  # it has driven off
        now += 0.12
        t.see([OWN], 0.0, now)
        gas, _ = t.limit(0.6, 0.0, now)
    assert gas == 0.6


def test_steers_round_what_is_parked_at_the_side(monkeypatch):
    camper = Box("truck", 0.8, 0.53, 0.25, 0.86, 0.65)  # as seen on the PS5
    a, run, logs = make(monkeypatch, [OWN, camper])
    run(1)
    assert a.pad.state.rt == 0.0 and a.traffic.waiting
    run(2)
    assert a.pad.state.lx < -0.5 and a.pad.state.rt > 0.3
    assert any("on the left" in line for line in logs)


@pytest.mark.parametrize("others", ([seen(2.0)], [Box("truck", 0.8, 0.53, 0.25, 0.86, 0.65), Box("car", 0.8, 0.1, 0.5, 0.33, 0.75)]))
def test_stays_behind_a_queue_or_while_somebody_passes(monkeypatch, others):
    a, run, _ = make(monkeypatch, [OWN, *others])
    run(5)
    assert a.pad.state.rt == 0.0 and a.traffic.dodge(100.0) == 0.0


def test_the_brake_is_let_go_once_it_stands():
    """A brake that is held turns into reverse gear."""
    t, now = Traffic(), 0.0
    t._speed = 6.0
    for i in range(40):
        now += 0.05
        t.see([OWN, seen(max(3.0, 8 - 6 * now))], 0.0, now)
        gas, brake = t.limit(0.6, 0.0, now)
        assert brake > 0 or now < 0.2 or now > 1.0
    assert gas == 0.0 and brake == 0.0
    for _ in range(25):  # and not longer than any stop takes when nothing is recognised any more
        now += 0.05
        assert t.limit(0.6, 0.0, now)[1] == 0.0


@pytest.mark.parametrize("kind", ("person", "car"))
@pytest.mark.parametrize("gap", (30.0, 45.0))
@pytest.mark.parametrize("speed", (10.0, 15.0, 20.0, 22.0))
def test_it_stops_also_when_it_was_faster_than_it_thinks(speed, gap, kind):
    """The player or the game drove before, so its own guess of the speed is 0."""
    t, now, looked = Traffic(), 0.0, -9.0
    while now < 20 and speed > 0.05:
        if now - looked >= (LOOK_STANDING_S if t.standing else LOOK_S):
            looked = now
            t.see([OWN, seen(gap, kind=kind)], 0.0, now, 0.0)
        gas, brake = t.limit(0.6, 0.0, now)
        speed = max(0.0, speed + (5 * gas - 8 * brake - 0.2 * speed) / 60)
        gap -= speed / 60
        now += 1 / 60
        assert gap > 0.3


@pytest.mark.parametrize("gap, beside, steer", ((3.0, -0.5, 1.0), (3.5, -0.5, -0.4), (2.5, 0.0, 0.7), (3.0, 0.0, 0.0)))
def test_a_person_in_the_way_is_waited_for_and_never_pushed(gap, beside, steer):
    t, now, events, gases = Traffic(), 0.0, [], []
    while now < 2 * WAIT_S:
        now += 0.05
        t.see([OWN, seen(gap, beside, kind="person")], steer, now, 0.0)
        gases.append(t.limit(0.6, 0.0, now)[0])
        events.append(t.event(now))
    creeps = max(gases[20:]) > 0  # past somebody who is only near the way
    assert creeps or events.count("ask") >= 1 and "go" in events
    assert not creeps or (gap, beside, steer) == (3.0, -0.5, 1.0)


def test_a_person_right_before_the_bumper_is_not_forgotten():
    t, now, gap = Traffic(), 0.0, 2.0
    while now < 6:
        now += 0.05
        gap = max(0.3, gap - 0.03)
        t.see([OWN, seen(gap, kind="person")], 0.0, now, 0.0)
        gas, _ = t.limit(0.6, 0.0, now)
        assert gas == 0.0 or now < 0.3


def test_rocking_behind_the_same_car_is_one_wait():
    t, now, events = Traffic(), 0.0, []
    while now < WAIT_S + 5 and "go" not in events:
        now += 0.12
        t.see([OWN, seen(3.0 if now % 3 < 2 else 5.5)], 0.0, now)
        t.limit(0.6, 0.0, now)
        events.append(t.event(now))
    assert events.count("ask") == 1 and events[-1] == "go"


def test_when_slow_the_bend_is_as_tight_as_the_wheels():
    ahead = seen(6.0, 0.6)
    assert in_the_way([OWN, ahead], OWN, -0.5) is not None
    assert in_the_way([OWN, ahead], OWN, -0.5, slow=True) is None
    assert in_the_way([OWN, ahead], OWN, 0.0, slow=True) is not None


def test_one_look_alone_does_not_brake():
    t = Traffic()
    t._speed = 10.0
    t.grows(1.0, 1.0)
    assert t.limit(0.6, 0.0, 1.0) == (0.0, 0.0)  # only off the gas
    t.grows(1.0, 1.15)
    assert t.limit(0.6, 0.0, 1.15) == (0.0, 1.0)
    t.grows(0.0, 1.3)
    assert t.limit(0.6, 0.0, 1.3) == (0.6, 0.0)


# ------------------------------------------------------------------ when it is hard to see
def bad(t, now=0.0):
    """A dark picture and a bad stream."""
    for _ in range(40):
        t.sight.light(20.0)
        t.sight.looked(1, 0)
    t.poor = t.sight.poor(now)
    return t


def test_how_badly_it_sees():
    s = Sight()
    for i in range(300):
        s.picture(i / 30)
        s.light(110.0)
        s.looked(1, int(i % 10 > 0))
    assert s.poor(10.0) == 0.0  # a good picture, and now and then a miss: nothing changes
    for _ in range(30):
        s.light(25.0)
    assert s.poor(10.0) > 0.9
    late = Sight()
    for i in range(12):
        late.picture(i * 0.25)
    assert late.poor(3.0) == 1.0 and late.poor(60.0) == 0.0  # forgotten after a while
    late.picture(500.0)
    assert late.poor(500.0) == 0.0  # a pause is no bad stream


def test_with_a_good_picture_nothing_is_held_back():
    t = Traffic()
    for i in range(100):
        t.see([seen(9.0, beside=0.0, kind="car")] if i == 90 else [], 0.0, i * 0.05)
        assert t.poor == 0.0 and t.limit(0.8, 0.0, i * 0.05)[0] == 0.8


def test_with_a_bad_picture_it_drives_slowly_and_steadily():
    t = bad(Traffic())
    gas = [t.limit(1.0, 0.0, i * 0.05) for i in range(400)]
    assert all(g <= 0.56 for g, _ in gas) and all(s == 0.0 for _, s in gas)
    assert min(g for g, _ in gas[200:]) > 0.25  # not to and fro
    assert t._fast < 13.0


@pytest.mark.parametrize("looks", (1, 3))
def test_seen_only_now_and_then_it_still_slows_down(looks):
    t = bad(Traffic())
    for i in range(200):
        t.limit(1.0, 0.0, i * 0.05)
    t._glimpses.extend((10.0 + 0.2 * k, 9.0) for k in range(looks))
    gas, stop = t.limit(1.0, 0.0, 10.0 + 0.2 * looks)
    assert gas == 0.0 and (stop > 0.0) == (looks > 1)


def test_a_wet_road_does_not_make_it_think_that_it_has_stopped():
    """The person still comes nearer at 8 m/s, so the vehicle is not standing."""
    t = bad(Traffic())
    own = OWN
    w = Walker()
    for i in range(10):
        w.seen.append((i * 0.1, 0.0, 20.0 - 0.8 * i, 0.0))
    t.own, t._walkers, t._speed, t._limit_t = own, [w], 0.0, 0.85
    t.limit(0.0, 1.0, 0.95)
    assert t._speed > 5.0
