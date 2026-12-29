"""Turning round when the route starts behind the vehicle. A small simulated car, no game and no AI."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import agent as agent_mod
import vision_gps as vg
from test_agent_targets import decision, make_agent
from test_foot import AxesPad
from vision_gps import GpsReading, TurnAround, destination_close

EDGE = 0.49  # the marker at the edge of the picture, on the compass scale


class Pad(AxesPad):
    dry_run = False


class Street:
    """A car that turns with the stick, and what Leonida sees: the route line only when the route is less than
    100 degrees off, and the marker, which waits at the left or right edge when it is out of view."""

    def __init__(self, monkeypatch, tmp_path, behind=170.0, wall_at=()):
        self.now, self.off, self.speed, self.wall_at, self.log = 100.0, behind, 0.0, list(wall_at), []
        clock = NS(monotonic=lambda: self.now, time=lambda: self.now)
        monkeypatch.setattr(agent_mod, "time", clock)
        monkeypatch.setattr(vg, "time", clock)
        self.a, self.logs, *_ = make_agent(tmp_path)
        self.a.pad = Pad()
        self.a.gps._presence.seen = True
        self.a.action, self.a.decision = "follow_gps", decision(action="follow_gps")
        self.a._last_plan_t, self.a._auto_reverse_t = 1e9, 95.0
        self.engine = False

    def see(self):
        off = math.remainder(self.off, 360)
        route = GpsReading(abs(off) < 100, math.radians(off), max(-1, min(1, off / 90)), 500, (0, 0, 10, 10), (5, 5))
        err = off / 83 if abs(off) < 40 else math.copysign(1.0, off)
        return route, NS(found=True, error=err, marker_px=None, roi_px=(0, 0, 1, 1), center_x_px=0, color="teal")

    def run(self, seconds):
        for _ in range(int(seconds * 20)):
            route, pin = self.see()
            stuck = bool(self.wall_at) and self.now >= self.wall_at[0]
            if stuck:
                self.wall_at.pop(0)
            self.a._maybe_plan(np.zeros((9, 16, 3), np.uint8), route, pin, stuck)
            self.a._apply(route, pin, stuck, None)
            s = self.a.pad.state
            self.engine = self.engine or s.rt > 0.6
            gas = s.rt if self.engine and s.rt >= 0.25 else 0.0
            # The brake pedal stops the car; without gas it then reverses.
            want = 12 * (gas - s.lt) if not (gas and s.lt) else 0.0
            self.speed += (want - self.speed) * 0.1
            self.off -= s.lx * self.speed * 0.6  # degrees per step; reversing with opposite lock helps
            self.log.append((s.lx, s.rt, s.lt))
            self.now += 0.05


@pytest.mark.parametrize("behind", [160.0, -160.0, 120.0, -120.0])  # nearer to 180 it may turn either way
def test_turns_round_until_the_route_is_back(monkeypatch, tmp_path, behind):
    g = Street(monkeypatch, tmp_path, behind)
    g.run(20)
    assert abs(math.remainder(g.off, 360)) < 45 and g.engine
    assert any("turning round" in x for x in g.logs) and any("Turned round" in x for x in g.logs)
    turning = [lx for lx, *_ in g.log[20:60]]
    assert all(lx * behind > 0 for lx in turning)


def test_backs_away_from_a_fence_without_asking_the_ai(monkeypatch, tmp_path):
    g = Street(monkeypatch, tmp_path, 160.0, wall_at=(103.0, 108.0))
    asked = []
    g.a._pool = NS(submit=lambda *a: asked.append(a))
    g.run(25)
    assert g.a.turn_round.side == 0 and abs(math.remainder(g.off, 360)) < 45
    assert any(lt == 0.9 and lx < 0 for lx, _, lt in g.log) and not asked


PIN = NS(found=True, error=1.0)


def test_keeps_its_side_when_the_marker_jumps_or_disappears():
    t = TurnAround()
    assert t.update(None, PIN, 0) is None and t.update(None, PIN, 0.5) is None  # a flicker
    assert t.update(None, PIN, 1).steer == 1
    assert t.update(None, NS(found=True, error=-1.0), 3).steer == 1
    assert t.update(None, NS(found=False, error=0.0), 4).steer == 1
    assert t.update(None, NS(found=True, error=0.3), 5) is None and not t.active


def test_turns_on_until_the_route_is_well_ahead():
    t = TurnAround()
    t.update(None, PIN, 0)
    assert t.update(None, PIN, 1).steer == 1
    assert t.update(0.98, PIN, 2).steer == 1  # at the side: soon lost again
    assert t.update(0.6, PIN, 3) is None and not t.active


def test_never_circles_forever():
    t = TurnAround()
    seen = [(s, t.update(None, PIN, s), t.gave_up) for s in range(0, 40)]
    assert sum(g for *_, g in seen) == 1
    stopped = next(s for s, _, g in seen if g)
    assert stopped <= 1 + t.LIMIT + 1 and all(o is None for s, o, _ in seen if stopped <= s < stopped + t.REST)


@pytest.mark.parametrize("route, pin", [(0.9, PIN), (None, NS(found=False, error=0.0)),
                                        (None, NS(found=True, error=EDGE))])
def test_no_turn_with_a_route_or_a_marker_ahead_or_none(route, pin):
    t = TurnAround()
    assert all(t.update(route, pin, s / 10) is None for s in range(100))


def test_a_hidden_minimap_is_no_reason_to_turn(monkeypatch, tmp_path):
    g = Street(monkeypatch, tmp_path, 170.0)
    g.a.gps._presence.hidden = True
    g.run(5)
    assert not any("turning round" in x for x in g.logs)


def _minimap(dx, dy):
    """GTA VI's dynamic minimap with the real destination drop, its tip at (dx, dy) from the player."""
    img = np.full((576, 1024, 3), (90, 50, 60), np.uint8)
    drop = cv2.imread(str(Path(__file__).parent / "fixtures" / "gta_vi_destination.png"))[147:157, 45:55]
    drop = cv2.resize(drop, (12, 13), interpolation=cv2.INTER_CUBIC)
    x, y = 130 + dx - 6, 530 + dy - 12
    img[y:y + 13, x:x + 12] = drop
    return img, GpsReading(False, 0.0, 0.0, 0, (18, 472 - 40, 241, 561), (130, 530))


def test_a_destination_right_beside_the_vehicle(monkeypatch, tmp_path):
    assert destination_close(*_minimap(20, -5)) and destination_close(*_minimap(-15, 12))
    assert not destination_close(*_minimap(60, -40))
    g = Street(monkeypatch, tmp_path)
    frame, reading = _minimap(20, 5)
    for i in range(20):
        g.now += 0.1
        g.a._apply(reading, PIN, False, frame)
    assert not g.a.turn_round.active and "close by" in g.a._foot_event
