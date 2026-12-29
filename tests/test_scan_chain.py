"""From a scan that fails, by the vibration to the hidden place, to the scan that works: phone, camera, walls and
fences in one small world. The strengths are the ones measured on a PS5, see homing.py."""

import math

import numpy as np
import pytest

import homing
from homing import Hunt
from scan import MID
from test_scan import camera, phone
from viiper_pad import Rumble

PIXELS = 3800 / 360  # of the scan camera's picture for a degree
SPEED = 1.4  # m/s


def crosses(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


class Town:
    """The character at 0, 0. ``walls``: nobody walks or looks through them; ``fences``: only looks. ``noise``:
    (x, y, radius, strength) that shakes the controller all the time while the character is that near, such as a bush
    or an engine; ``cars``: (x, y, strength) that pulse just like a place, but cannot be scanned."""

    def __init__(self, place, yaw=0.0, walls=(), fences=(), noise=(), cars=(), reach=9.0, scanned=False):
        self.place, self.yaw, self.pitch = place, yaw, -60.0
        self.walls, self.fences, self.noise, self.cars = walls, fences, noise, cars
        self.reach, self.scanned = reach, scanned
        self.x = self.y = 0.0
        self.state, self.shown, self.held = "world", False, []
        self.rumble, self.now, self.walked = Rumble(), 100.0, 0.0

    def off(self, x, y):
        """Degrees from the middle of the view."""
        return math.degrees(math.remainder(math.atan2(x - self.x, y - self.y) - math.radians(self.yaw), math.tau))

    def far(self, x, y):
        return math.hypot(x - self.x, y - self.y)

    @property
    def distance(self):
        return self.far(*self.place)

    def near(self):
        clear = not any(crosses((self.x, self.y), self.place, *w) for w in self.walls)
        return self.distance < self.reach and clear and not self.scanned

    def shaking(self):
        s = [0.0]
        phase = self.now % 4.0
        beat = max(0.0, 1 - phase / 1.1) if phase < 1.0 else 0.0
        for x, y, k in ([] if self.scanned else [(*self.place, 0.9)]) + list(self.cars):
            v = k * math.exp(-self.far(x, y) / 17) * (0.7 + 0.3 * math.cos(math.radians(self.off(x, y))))
            s.append(v * beat if v >= 0.1 else 0.0)
        s += [k for x, y, r, k in self.noise if self.far(x, y) < r]
        return max(s)

    def step(self, p, dt=0.05):
        self.now += dt
        if p.press == "DPAD_UP":
            self.state = "camera" if p.hold > 1 else "phone"
        elif p.press == "B":
            self.state = {"camera": "phone", "phone": "world"}.get(self.state, "world")
        elif p.press == "RB" and self.state == "camera" and p.hold > 1 and self.aimed():
            self.shown = self.scanned = True
        if self.state == "camera":
            self.yaw += p.rx * 750 / PIXELS * dt
            self.pitch += p.ry * 700 * dt
        elif self.state == "world":
            self.yaw += p.rx * 90 / homing.QUARTER_S * dt
        assert not (p.ly and self.state != "world"), "it walks with the phone in the hand"
        if p.ly:
            to = (self.x + SPEED * dt * math.sin(math.radians(self.yaw)), self.y + SPEED * dt * math.cos(math.radians(self.yaw)))
            if not any(crosses((self.x, self.y), to, *w) for w in (*self.walls, *self.fences)):
                self.x, self.y = to
                self.walked += SPEED * dt
            self.rumble.add(0.8 if int(self.now * 4) % 2 else 0.0, self.now)  # footsteps
        else:
            self.rumble.add(self.shaking(), self.now)

    def aimed(self):
        return self.near() and abs(self.off(*self.place)) * PIXELS < 34 and abs(self.pitch) < 24

    def picture(self):
        if self.state != "camera":
            return phone(0) if self.state == "phone" else np.full((576, 1024, 3), 45, np.uint8)
        x, y = MID[0] + self.off(*self.place) * PIXELS, MID[1] + self.pitch
        seen = self.near() and 12 < x < 1012 and 70 < y < 480
        return camera((x, y) if seen else None, seen and self.aimed(), self.shown, near=self.near())


def hunt(town, minutes=12):
    h, start = Hunt(town.now, town.rumble), town.now
    while not h.done and town.now < start + 60 * minutes:
        looks = h._homing is None and town.now >= h._scan._next  # else nobody looks at the picture
        town.step(h.update(town.picture() if looks else None, town.now))
    assert h.done, "it never gives up"
    assert h.why and town.state == "world" and (h.ok or "vibration" in h.why)
    h.took = town.now - start
    return h


def at(bearing, far):
    return far * math.sin(math.radians(bearing)), far * math.cos(math.radians(bearing))


@pytest.mark.parametrize("bearing, far", ((0, 14), (100, 18), (180, 22), (250, 24)))
def test_a_hidden_place_is_found_and_scanned(bearing, far):
    t = Town(at(bearing, far))
    h = hunt(t)
    assert h.ok and t.scanned, h.log


def test_bushes_on_the_way():
    t = Town(at(0, 22), noise=((0, 8.4, 3, 0.7),))  # it stands in them after the first leg
    h = hunt(t)
    assert h.ok, h.log


def test_the_reason_names_the_shaking():
    assert "shook" in hunt(Town(at(0, 15), noise=((0, 0, 100, 0.6),))).why


def test_a_parked_car_that_pulses_too():
    t = Town(at(0, 20), cars=((6, 0, 0.35),))
    assert hunt(t).ok


@pytest.mark.parametrize("town", (
    lambda: Town(at(0, 20), walls=(((-60, 5), (60, 5)),)),
    lambda: Town(at(0, 20), walls=(((-2, 10), (12, 10)),)),  # it does not know how to walk round it
    lambda: Town(at(0, 20), fences=(((-60, 5), (60, 5)),)),
    lambda: Town(at(0, 25), walls=(((-3, -3), (-3, 8)), ((-3, 8), (3, 8)), ((3, 8), (3, -3)))),
    lambda: Town(at(0, 60)),
    lambda: Town(at(0, 5), scanned=True),
    lambda: Town(at(0, 60), cars=((10, 10, 0.9),)),
    lambda: Town(at(0, 15), noise=((0, 0, 100, 0.6),)),
), ids=("wall", "short wall", "fence", "dead end", "too far", "scanned before", "only a car", "it shakes all the time"))
def test_it_gives_up_and_says_so(town):
    t = town()
    h = hunt(t)
    assert not h.ok and h.took < 8 * 60 and t.walked < 80
    assert not h._homing and t.distance < 65  # and it has not run away
