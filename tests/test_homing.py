"""Going closer by the vibration, in a small world that pulses as the game did on a PS5."""

import math

import pytest

import homing
from homing import Homing, Hunt
from scan import FAR, HIDDEN, REFUSED, VEHICLES, Pad
from viiper_pad import Rumble


class World:
    """The character at 0, 0; the camera's direction in degrees; a place that vibrates, or none."""

    def __init__(self, place, yaw=0.0, wall=False):
        self.place, self.yaw, self.wall = place, yaw, wall
        self.x = self.y = 0.0
        self.rumble, self.now = Rumble(), 100.0

    @property
    def distance(self):
        return math.hypot(self.place[0] - self.x, self.place[1] - self.y)

    def strength(self):
        if self.place is None:
            return 0.0
        off = math.radians(self.yaw) - math.atan2(self.place[0] - self.x, self.place[1] - self.y)
        s = 0.9 * math.exp(-self.distance / 17) * (0.7 + 0.3 * math.cos(off))
        return s if s >= 0.1 else 0.0  # softer vibration does not get through

    def step(self, p, dt=0.05):
        self.now += dt
        self.yaw += p.rx * 90 / homing.QUARTER_S * dt
        if p.ly:
            if not self.wall:
                self.x += 1.4 * dt * math.sin(math.radians(self.yaw))
                self.y += 1.4 * dt * math.cos(math.radians(self.yaw))
            self.rumble.add(0.8 if int(self.now * 4) % 2 else 0.0, self.now)  # footsteps, bushes
        else:
            phase = self.now % 4.0
            self.rumble.add(self.strength() * (1 - phase / 1.1) if phase < 1.0 else 0.0, self.now)

    def run(self, h, seconds=400):
        end = self.now + seconds
        while not h.done and self.now < end:
            self.step(h.update(self.now))
        assert h.done
        return h


def listening(r, start):
    h = Homing(r, start - homing.STILL_S)
    return h._listen


def test_a_pulse_is_heard_whole():
    r = Rumble()
    for t, s in ((1.0, 0.3), (1.1, 0.8), (1.4, 0.0), (1.5, 0.2), (1.6, 0.0), (5.0, 0.5), (5.5, 0.0)):
        r.add(s, t)
    first, second = listening(r, 0.5), listening(r, 1.2)
    assert first(1.8) is None  # it may go on
    assert first(2.1) == 0.8 and first(3.0) == 0.8
    assert second(4.9) is None  # began before
    assert second(6.0) == 0.5
    assert listening(r, 7.0)(7.0 + homing.LISTEN_S) == 0


def test_a_passing_train_is_not_the_place():
    r = Rumble()
    for t, s in ((1.0, 1.0), (9.5, 0.0), (12.0, 0.4), (12.9, 0.0)):
        r.add(s, t)
    heard = listening(r, 2.0)
    assert heard(8.0) is None and heard(11.0) is None and heard(13.5) == 0.4
    assert listening(r, 20.0)(20.0 + homing.LISTEN_S) == 0
    r.add(1.0, 30.0)  # it never ends
    assert listening(r, 31.0)(31.0 + homing.PATIENCE_S) == 0


@pytest.mark.parametrize("bearing", range(0, 360, 45))
@pytest.mark.parametrize("far", (14, 25))
def test_it_comes_closer(bearing, far):
    w = World((far * math.sin(math.radians(bearing)), far * math.cos(math.radians(bearing))), yaw=20)
    h = w.run(Homing(w.rumble, w.now))
    assert h.ok and w.distance < far - 3


def test_silence_on_all_sides_ends_it_on_the_spot():
    w = World(None)
    assert not w.run(Homing(w.rumble, w.now), 40).ok and (w.x, w.y) == (0, 0)


def test_a_wall_ends_it():
    w = World((0, 20), wall=True)
    assert not w.run(Homing(w.rumble, w.now), 120).ok


def fake_scans(monkeypatch, *whys):
    left = list(whys)

    class Fake:
        def __init__(self, now):
            self.done, self.log, self.why = True, [], left.pop(0)
            self.ok = self.why == "found"

        def update(self, frame, now):
            return Pad()
    monkeypatch.setattr(homing, "Scan", Fake)
    return left


def hunt(w, rumble):
    h = Hunt(w.now, rumble)
    while not h.done:
        w.step(h.update(None, w.now))
    return h


@pytest.mark.parametrize("why", (FAR, HIDDEN, REFUSED, VEHICLES))
def test_the_hunt_goes_closer_and_scans_again(monkeypatch, why):
    left = fake_scans(monkeypatch, why, "found")
    w = World((15, 15))
    h = hunt(w, w.rumble)
    assert h.ok and h.why == "found" and not left and w.distance < 16
    assert any("strongest" in s for s in h.log)


@pytest.mark.parametrize("why, feels", ((FAR, False), ("the phone rang", True)))
def test_when_it_does_not_walk(monkeypatch, why, feels):
    fake_scans(monkeypatch, why)
    w = World((15, 15))
    h = hunt(w, w.rumble if feels else None)
    assert not h.ok and h.why == why and (w.x, w.y) == (0, 0)


def test_nothing_felt_is_told(monkeypatch):
    fake_scans(monkeypatch, FAR)
    w = World(None)
    h = hunt(w, w.rumble)
    assert not h.ok and "vibration" in h.why and (w.x, w.y) == (0, 0)
