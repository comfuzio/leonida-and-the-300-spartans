"""How soon it brakes for a car, with the agent's own code, a pretended model that takes 12 ms, 60 pictures a second
and a clock that is moved by hand."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

import agent as agent_mod
from test_traffic import OWN, make, seen
from vision_gps import GpsReading

ROUTE = GpsReading(True, 0.0, 0.0, 99, (20, 540, 300, 700), (160, 660), "teal")
FRAME, NO_PIN = np.zeros((90, 160, 3), np.uint8), NS(found=False, error=0.0, distance=None)


def brakes(monkeypatch, boxes, seconds, speed=14.0, start=100.0):
    """The times at which it steps on the brake. ``boxes(t)``: what the model sees besides the own vehicle."""
    a, *_ = make(monkeypatch, [])
    clock, jobs, out = NS(now=start), [], []
    for where in (agent_mod, "vision_gps"):
        fake = NS(monotonic=lambda: clock.now, time=lambda: clock.now)
        monkeypatch.setattr(where, "time", fake) if where is agent_mod else monkeypatch.setattr("vision_gps.time", fake)

    def submit(what, *_):
        took, result = (0.012, [OWN, *boxes(clock.now - start)]) if what == a._look_ahead else (0.011, 0.0)
        end = max(clock.now, jobs[-1] if jobs else 0.0) + took
        jobs.append(end)
        return NS(add_done_callback=lambda _: None, done=lambda: clock.now >= end, result=lambda: result)

    a._look_pool, was = NS(submit=submit), False
    while clock.now < start + seconds:
        clock.now += 0.002
        picture = int((clock.now - start) * 60)
        if picture == a._frame_t and not (a._looking is not None and a._looking.done()):
            continue  # asleep
        a._frame_t, a.traffic._speed = picture, speed
        a._apply(ROUTE, NO_PIN, False, FRAME)
        now = a.pad.state.lt > 0
        if now and not was:
            out.append(clock.now - start)
        was = now
    return out


def test_a_car_that_cuts_in(monkeypatch):
    late = [brakes(monkeypatch, lambda t: [seen(10)] if t > 1 + s else [], 1.8)[0] - 1 - s for s in np.arange(0, 0.1, 0.01)]
    assert 0.08 < np.median(late) < 0.2 and max(late) < 0.25


def test_the_car_in_front_brakes_hard(monkeypatch):
    def car(t, rng=np.random.default_rng(1)):  # 20 m ahead and as fast; from 2 s on it brakes with 7 m/s2
        return [seen(20 - 3.5 * max(0.0, t - 2) ** 2, scale=1 + rng.normal(0, 0.03))]

    late = [brakes(monkeypatch, car, 3.8, 20.0)[0] - 2 for _ in range(8)]
    assert 0.6 < np.median(late) < 1.15  # by then it has lost 6 m/s; the picture alone cannot tell much sooner


def test_what_the_model_sees_for_a_moment_is_not_braked_for(monkeypatch):
    rng = np.random.default_rng(3)
    ghosts = [(t, t + rng.uniform(0.01, 0.07), rng.uniform(5, 20)) for t in np.cumsum(rng.uniform(0.2, 1.5, 200))]
    assert brakes(monkeypatch, lambda t: [seen(d) for a, b, d in ghosts if a < t < b], 60) == []


@pytest.mark.parametrize("gap", (10, 15, 25))
def test_following_a_car_at_the_same_speed(monkeypatch, gap):
    rng = np.random.default_rng(4)
    when = brakes(monkeypatch, lambda _t: [seen(gap, scale=1 + rng.normal(0, 0.03))] * (rng.random() > 0.1), 60)
    assert [t for t in when if t > 1] == []  # at first sight it takes a near car for a standing one


def test_it_looks_less_often_while_it_stands(monkeypatch):
    for speed, looks in ((14.0, 20), (0.0, 8)):
        n = []
        brakes(monkeypatch, lambda _t: n.append(1) or [], 5, speed)
        assert len(n) / 5 == pytest.approx(looks, abs=2)
