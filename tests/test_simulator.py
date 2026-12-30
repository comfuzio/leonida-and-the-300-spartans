"""Short drives in the simulator (tools/sim): the whole way from the picture to the pad and back into the picture."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "sim"))

import agent_parts  # noqa: E402
import drive as sim  # noqa: E402
import vision_gps as v  # noqa: E402
from picture import GAME, Picture, boxes  # noqa: E402
from traffic import OWN_FRONT_M, distance, in_the_way  # noqa: E402
from world import LANE, LENGTH, Other, OwnCar, Route, bend, room  # noqa: E402

STRAIGHT = Route(bend([(200, 0), (130, 0)]))


@pytest.mark.parametrize("seed", (1, 2, 7))
def test_it_stays_on_the_road_and_arrives(seed):
    r = sim.drive(seed, length=130, traffic=False)
    assert r["goal"] and r["most"] < 4.0 and r["off"] < 1.6 and not r["crashes"]


def test_the_same_number_is_the_same_drive_and_the_clock_comes_back():
    clocks = lambda: [m.time for m in (*agent_parts.MODULES, v)]  # noqa: E731
    before = clocks()
    a, b = (sim.drive(3, length=60) for _ in range(2))
    assert a == b and clocks() == before


def test_a_late_and_rare_picture_still_works():
    r = sim.drive(2, rate=15, delay=0.2, length=90, traffic=False)
    assert r["goal"] and r["most"] < 5.0


def test_it_stops_behind_a_car_that_brakes(monkeypatch):
    monkeypatch.setattr(sim, "others", lambda *_: [(10.0, "brakes")])
    r = sim.drive(10, length=130)
    assert r["crashes"] == []


@pytest.mark.parametrize("seed", (12, 45))
def test_at_night_in_the_rain_with_a_bad_stream_it_drives_slowly_and_hits_nobody(seed):
    """Both drives ended in a crash before Leonida knew how badly it sees."""
    r = sim.drive(seed, condition="all")
    assert r["goal"] and r["crashes"] == []


@pytest.mark.parametrize("turn", (-90, 90))
def test_the_real_readers_understand_the_drawn_picture(turn):
    route = Route(bend([(60, 0), (14, turn), (100, 0), (130, 0)]))
    car, (minimap, compass) = OwnCar(*route.at(35, 0.0)), GAME.vision()
    frame = Picture(np.random.default_rng(1)).draw(car, route, 35)
    r, c = v.GpsTracker(minimap).analyze(frame, 1.0), v.CompassTracker(compass).analyze(frame, 1.0)
    assert r.found and abs(r.error) < 0.1 and np.sign(r.turn) == np.sign(turn) and abs(r.heading) < 0.1
    assert c.found and np.sign(c.error) == np.sign(turn)


def test_cars_are_where_the_agent_thinks_they_are():
    car, rng = OwnCar(*STRAIGHT.at(20, 0.0)), np.random.default_rng(2)
    ahead = Other("brakes", 20 + LENGTH + 12, 0.0, 0.0, rng)
    beside = Other("oncoming", 40, -LANE, 0.0, rng)
    gaps, seen = [], 0
    for _ in range(60):
        got = boxes(car, [ahead, beside], STRAIGHT, rng)
        found = in_the_way(got, got[0])
        if len(got) == 3 and found is not None:
            gaps.append(distance(found.box, got[0]) - OWN_FRONT_M)
            seen += 1
    assert seen > 30 and np.median(gaps) == pytest.approx(12, abs=1.5)
    assert room(car, *ahead.where(STRAIGHT), "car") == pytest.approx(12, abs=0.3)


def test_nobody_stays_for_ever():
    for plan in ("brakes", "turns off", "cuts in", "person", "oncoming"):
        o = Other(plan, 60.0, {"person": 5.0, "cuts in": -LANE, "oncoming": -LANE}.get(plan, 0.0), 3.0, np.random.default_rng(1))
        for _ in range(3000):
            o.move(0.02, STRAIGHT)
        assert o.gone, plan
