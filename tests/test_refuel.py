"""Refuelling, with a pretended pump. How the game shows it was only described, so what counts is: R2 is the accelerator, and
is never held without the R2 sign, and never while the vehicle moves."""

import cv2
import numpy as np
import pytest
from test_mapindex import write
from test_savegame import bar, put

import menutext
from refuel import Refuel, gauge
from savegame import Screen

W, H = 1280, 720


def ring(f, x, y, share, r=17, colour=(240, 240, 240), wide=3):
    """The fuel ring in a picture 1280 wide: filled from the top on, a small pump in it."""
    cv2.circle(f, (x, y), r + 4, (35, 32, 30), -1, cv2.LINE_AA)
    cv2.circle(f, (x, y), r, (85, 85, 85), wide, cv2.LINE_AA)
    if share > 0:
        cv2.ellipse(f, (x, y), (r, r), -90, 0, 360 * share, colour, wide, cv2.LINE_AA)
    cv2.rectangle(f, (x - 5, y - 6), (x + 2, y + 6), (240, 240, 240), -1)
    cv2.line(f, (x + 5, y - 4), (x + 5, y + 4), (240, 240, 240), 2)


class Pump:
    """``early``: so many fills end after 4 s without filling. ``deaf``: these presses (counted) are lost."""

    def __init__(self, tank=0.15, early=0, deaf=(), spoil="", style="bar", rows=("REPAIR", "REFUEL", "WASH"), seed=1):
        self.tank, self.early, self.deaf, self.spoil, self.style, self.rows = tank, early, set(deaf), spoil, style, rows
        self.at, self.i, self.t, self.n, self.shown_t = "road", 0, 0.0, 0, -99.0
        self.filled, self.paid, self.wrong, self.drove, self.speed = 0.0, [], [], 0.0, 0.0
        self.down_t, self.away_t = None, None
        self.ground = cv2.resize(np.random.default_rng(seed).integers(30, 130, (18, 32, 3), np.uint8), (W + 400, H), interpolation=cv2.INTER_CUBIC)

    def press(self, b, hold):
        self.n += 1
        if self.n in self.deaf:
            return
        if b == "DPAD_DOWN" and self.at == "road":
            self.shown_t = self.t
        elif self.at == "road" and b == "A":
            if hold >= 0.9 and self.spoil != "blocked":
                self.at, self.i = "list", 0
        elif self.at == "list":
            if b == "DPAD_DOWN" and self.style == "bar":
                self.i = (self.i + 1) % len(self.rows)
            elif b == "B":
                self.at = "road"
            elif b == "A":
                what = self.rows[self.i] if self.style == "bar" else "REFUEL"
                self.paid.append(what)
                self.at = "road" if self.spoil == "no sign" else "fill"
                self.filled = 0.0
        else:
            self.wrong.append(b)

    def go(self, dt, rt):
        self.t += dt
        if self.spoil == "rolls" and self.at == "fill" and self.filled > 2:
            self.drove += 8 * dt
        self.speed = max(0.0, self.speed + (5 * rt if self.at != "fill" else 0) * dt - 1.5 * dt)
        self.drove += self.speed * dt
        if self.at != "fill":  # it is the accelerator
            pass
        elif rt > 0.5:
            self.filled += dt
            if self.early and self.filled > 4:
                self.early, self.at, self.shown_t = self.early - 1, "road", self.t
            elif not self.early:
                self.tank = min(1.0, self.tank + dt / 10)
                if self.tank >= 1.0:
                    self.at, self.shown_t = "road", self.t

    def picture(self):
        x = round(self.drove * 25) % 400
        f = self.ground[:, x:x + W].copy()
        f[560:700, 25:255] = 60  # the minimap
        if (self.at == "fill" or self.t - self.shown_t < 6) and self.spoil != "no ring":
            ring(f, 60, 520, self.tank, colour=(60, 120, 250) if self.tank < 0.25 else (240, 240, 240))
            write(f, "Vapid Dominator", 90, 520, 17)
        if self.at == "road" and self.spoil != "blocked" and self.drove < 1:
            put(f, "A", 560, 640)
            f[626:654, 576:680] = 25
            write(f, "SERVICES", 582, 640, 17)
        elif self.at == "list":
            f[200:380, 60:420] = 30
            for j, name in enumerate(self.rows if self.style == "bar" else ("REFUEL",)):
                y = 230 + 44 * j
                if self.style == "bar" and j == self.i:
                    bar(f, 70, y, 330, 36)
                elif self.style != "bar":
                    put(f, "A", 90, y)
                write(f, name, 110, y, 20, dark=self.style == "bar" and j == self.i)
            put(f, "B", 90, 360)
            write(f, "BACK", 110, 360, 17)
        elif self.at == "fill" and self.spoil != "other sign":
            put(f, "RT", 560, 640)
        return f


def play(g, rate=20, late=0.1, seconds=120, noise=0):
    """The pictures come ``late`` seconds late, and so do the presses."""
    s, sent, shown, n = Refuel(0.0), [], [], 0
    dirt = [np.random.default_rng(k).normal(0, noise, (H, W, 1)).astype(np.int16) for k in range(5 * bool(noise))]
    ended = None
    while not s.done and g.t < seconds:
        shown.append(g.picture())
        n += 1
        f = shown.pop(0) if len(shown) > late * rate else shown[0]
        if noise:
            f = np.clip(f + dirt[n % 5], 0, 255).astype(np.uint8)
        p = s.update(f, g.t)
        assert p.lx == p.ly == p.lt == 0 and p.keep == "" and p.press in ("", "A", "B", "DPAD_DOWN")
        ended = None if g.at == "fill" else ended if ended is not None else g.t
        assert not p.rt or g.t - ended < 0.5 if ended is not None else True, "it accelerates"
        if p.press:
            sent.append((g.t + late + (p.hold if p.hold > 0.5 else 0), p.press, p.hold))
        while sent and sent[0][0] <= g.t:
            g.press(*sent.pop(0)[1:])
        g.go(1 / rate, p.rt)
    assert s.done and set(g.paid) <= {"REFUEL"} and not g.wrong, (s.why, g.paid, g.wrong)
    return s


@pytest.mark.parametrize("colour", ((240, 240, 240), (60, 120, 250), (90, 220, 90)))
@pytest.mark.parametrize("share", (0.08, 0.3, 0.5, 0.77, 1.0))
def test_how_full_the_tank_is(share, colour):
    f = Pump().picture()
    ring(f, 61, 517, share, colour=colour)
    assert gauge(f) == pytest.approx(share, abs=0.05)


def test_no_ring_is_no_tank():
    assert all(gauge(Pump(seed=n, spoil="no ring").picture()) is None for n in range(12))


@pytest.mark.parametrize("how", (dict(), dict(early=1), dict(style="sign"), dict(deaf=(2,)), dict(deaf=(1, 4)), dict(tank=0.6), dict(rows=("REFUEL",))), ids=str)
def test_from_low_to_full(how):
    g = Pump(**how)
    s = play(g)
    assert s.ok and "is full" in s.why and g.tank == 1.0 and g.drove < 0.5, s.why


def test_a_noisy_picture():
    g = Pump(early=1)
    assert play(g, noise=7).ok and g.tank == 1.0


@pytest.mark.parametrize("how, why", ((dict(spoil="blocked"), "free pump"), (dict(early=5), "after two tries"), (dict(rows=("REPAIR", "WASH")), "did not appear"),
                                      (dict(spoil="no sign"), "R2 was not pressed"), (dict(spoil="other sign"), "R2 was not pressed"),
                                      (dict(spoil="rolls"), "moved"), (dict(spoil="no ring"), "could not be read")), ids=str)
def test_what_stops_it(how, why):
    g = Pump(**how)
    s = play(g)
    assert not s.ok and why in s.why, s.why
    assert g.drove < (3 if how.get("spoil") == "rolls" else 0.5)


@pytest.mark.parametrize("light", (0.3, 0.12))
def test_a_rolling_vehicle_is_noticed_at_night(light):
    g = Pump(spoil="rolls")
    g.ground = (g.ground * light).astype(np.uint8)
    s = play(g)
    assert not s.ok and g.drove < 5, (s.why, g.drove)


def test_two_marked_rows_are_not_clear():
    g = Pump()
    s = Refuel(0.0)
    row = lambda text, y: menutext.Line(text, 100, y, 200, 20, 0.9)  # noqa: E731
    s.screen = Screen(bars=[row("REFUEL", 60), row("REPAIR", 200)])
    assert not s._chosen()
    s.screen = Screen(bars=[row("REFUEL", 200)])
    assert s._chosen()


def test_a_full_tank_needs_nothing():
    g = Pump(tank=1.0)
    g.shown_t = 0.0
    assert play(g).ok and not g.paid


def test_a_moving_vehicle_is_left_alone():
    g = Pump()
    real = g.go

    def go(dt, rt):
        real(dt, rt)
        g.drove += 10 * dt
    g.go = go
    s = play(g)
    assert not s.ok and "stand still" in s.why and not g.n


def test_without_new_pictures_r2_is_let_go():
    g = Pump()
    s = Refuel(0.0)
    s._signs, s._frame = {"RT"}, g.picture()
    s._look_t, s._unread = 0.0, False
    s._run = s._fill()
    pads = [s.update(g.picture(), 0.05 * n, fresh=n < 3) for n in range(20)]
    assert pads[2].rt == 1.0 and pads[-1].rt == 0.0
