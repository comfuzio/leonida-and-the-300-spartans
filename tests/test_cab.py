"""A RydeMe cab without AI, with a drawn phone and a pretended street. Where things are and how they look was compared
with real pictures from public guides (they are not in this repository); the order of the steps comes from one real ride."""

import math
from functools import cached_property
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import cab
import minimap_icons
from capture import CORNER, PHONE, Shot, resize_max_width
from cab import Cab, View, only_car
from goals import posture
from mapindex import LABEL_STEP, LABEL_Y
from test_mapindex import words
from traffic import Box

W, H = 1024, 576
READING = NS(roi_px=(18, 471, 178, 561), center_px=(98, 540))
PERSON = Box("person", 0.8, 0.46, 0.45, 0.54, 0.80)
CAR = Box("car", 0.8, 0.30, 0.45, 0.75, 0.75)
APPS = ["WhatUp", "Scooter Bros", "RydeMe", "WAiNK", "BuckMe", "Fitness", "Camera", "Settings"]


def put(f, text, x, y, size, bright=245, squeeze=1.0, right=False):
    """Text in a picture W wide, with its middle at ``y``."""
    a = words(text, size * 3, bright, 0.7)
    a = cv2.resize(a, None, fx=squeeze / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
    x0, y0 = round(x - a.shape[1] * right), round(y - a.shape[0] / 2)
    spot = f[y0:y0 + a.shape[0], x0:x0 + a.shape[1]].astype(np.float32)
    k = (a[:spot.shape[0], :spot.shape[1]] / 255.0)[..., None]
    f[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = spot * (1 - k) + 245 * k


def label(f, i, text):
    """In narrow capitals, as the game has them."""
    a = cv2.resize(words(text, 38, 245, 1), (round(cab.LABELS[text] * W / 1211), round(12.5 * W / 1211)), interpolation=cv2.INTER_AREA)
    x, y = round(0.9585 * W) - a.shape[1], round((LABEL_Y + i * LABEL_STEP) * H) - a.shape[0] // 2
    f[y - 2:y + a.shape[0] + 2, x - 2:x + a.shape[1] + 2] //= 2
    spot = f[y:y + a.shape[0], x:x + a.shape[1]]
    spot[:] = np.maximum(spot, a[..., None])


class Street:
    """``tap`` and ``move`` are what the controller does; ``draw`` is what the game shows."""

    def __init__(self, spoil="", start=(0, 0), apps=APPS, at=(9.0, -14.0), lost=()):
        self.spoil, self.apps, self.lost = spoil, apps, list(lost)
        self.phone, self.at, self.button = "", start, 0
        self.booked = self.sat = self.out = None  # when
        self.booking = 0  # how often "Book Ryde" was pressed
        self.t, self.taps, self.wrong = 0.0, 0, []
        self.me, self.way = np.zeros(2), 0.0
        self.place = np.array(at)  # of the cab, metres
        self.sharp, self.phone_part = False, None  # a picture of 1920 x 1080 keeps the phone as sharp as it was
        self.price = 190 if spoil == "expensive" else 46
        self.come, self.ride_s, self.waits = 8.0, 12.0, 60.0

    # -- what is there
    @property
    def buttons(self):
        if self.booked is not None:
            return ["Cancel Ryde"]
        return ["Change Destination"] if self.spoil == "too close" else ["Book Ryde", "Choose Ryde", "Change Destination"]

    @property
    def since(self):
        return -1.0 if self.booked is None else self.t - self.booked

    @property
    def here(self):
        return self.sat is None and self.come <= self.since < self.come + self.waits and self.spoil not in ("no cab", "canceled")

    @property
    def icon(self):
        """The cab seen from the player: right, ahead, in metres."""
        if not 2.0 <= self.since < self.come + self.waits or self.sat is not None or self.spoil in ("no cab", "canceled"):
            return None
        d = self.place + (0, max(0.0, self.come - self.since) * 8) - self.me
        c, s = math.cos(self.way), math.sin(self.way)
        return d[0] * c - d[1] * s, d[0] * s + d[1] * c

    @property
    def notice(self):
        t = self.since
        if self.spoil == "no driver" and 0 <= self.t - getattr(self, "refused", 1e9) < 5:
            return "No drivers nearby"
        if self.sat is not None or t < 0 or self.spoil == "no cab" and t > 5:
            return ""
        end = {"canceled": 7.0}.get(self.spoil, self.come + self.waits)
        return "Your driver is on the way" if 0.5 < t < 5 else "Trip canceled" if end < t < end + 6 \
            else "Your driver has arrived" if self.come < t < self.come + 5 and self.spoil != "no message" else ""

    @property
    def prompt(self):
        return self.here and self.spoil not in ("no prompt", "two cars", "blocked") and np.hypot(*(self.place - self.me)) < 5 and not self.phone

    @property
    def riding(self):
        return self.sat is not None and self.t - self.sat > 3 and self.out is None

    def boxes(self):
        if self.sat is not None and self.out is None:
            return [Box("car", 0.9, 0.36, 0.55, 0.64, 0.92)]
        if self.phone:
            return []
        if self.here and np.hypot(*(self.place - self.me)) < 7:
            return [PERSON, CAR] + [Box("car", 0.8, 0.02, 0.4, 0.29, 0.7)] * (self.spoil == "two cars")
        return [PERSON]

    # -- what the controller does
    def tap(self, b):
        self.taps += 1
        if self.taps in self.lost:
            return
        if b == "DPAD_UP" and not self.phone:
            if self.spoil != "no phone" and self.sat is None:
                self.phone = "home"
        elif self.phone == "home":
            r, c = self.at
            dr, dc = {"DPAD_UP": (-1, 0), "DPAD_DOWN": (1, 0), "DPAD_LEFT": (0, -1), "DPAD_RIGHT": (0, 1)}.get(b, (0, 0))
            if 0 <= c + dc < 4 and 0 <= r + dr and 4 * (r + dr) + c + dc < len(self.apps):
                self.at = r + dr, c + dc
            if b == "B":
                self.phone = ""
            elif b == "A":
                name = self.apps[4 * self.at[0] + self.at[1]]
                self.phone, self.button = ("rydeme" if name == "RydeMe" else "other"), int(self.spoil == "second button")
                if name != "RydeMe":
                    self.wrong.append(name)
            elif not b.startswith("DPAD"):
                self.wrong.append(b)
        elif self.phone:
            if b == "B":
                self.phone = "home"
            elif b in ("DPAD_UP", "DPAD_DOWN"):
                self.button = min(max(self.button + (1 if b == "DPAD_DOWN" else -1), 0), len(self.buttons) - 1)
            elif b == "A" and self.phone == "rydeme" and self.spoil not in ("list", "suspended") and self.buttons[self.button] == "Book Ryde":
                self.booking += 1
                if self.spoil == "no driver":
                    self.refused, self.phone = self.t, ""
                elif self.spoil != "not taken":
                    self.booked, self.button = self.t, 0
            else:
                self.wrong.append(b)
        elif b == "Y" and self.here and np.hypot(*(self.place - self.me)) < 6:
            self.sat = self.t if self.spoil != "never sits" else None
        else:
            self.wrong.append(b)

    def move(self, lx, ly, rx, dt):
        self.t += dt
        if self.sat is not None:
            if self.out is None and self.t - self.sat > 3 + self.ride_s:
                self.out = self.t
            return
        if (lx or ly) and self.phone:
            self.wrong.append("walks with the phone")
        self.way += 1.5 * rx * dt
        if self.spoil != "blocked":
            c, s = math.cos(self.way), math.sin(self.way)
            self.me = self.me + 2.0 * dt * np.array((lx * c + ly * s, -lx * s + ly * c))

    # -- what is on the screen
    def draw(self, f, reading=READING):
        f = f.copy()
        if self.phone:
            self.draw_phone(f)
        if self.riding and self.spoil != "dark":
            label(f, 4, "DRIVER")
        if self.notice:
            f[517:560, 795:1005] = 50
            put(f, "RydeMe", 843, 529, 12)
            put(f, self.notice, 843, 547, 12)
        if self.prompt:
            f[154:180, 18:208] = 45
            put(f, "Press", 26, 167, 14)
            cv2.circle(f, (71, 167), 7, (245, 245, 245), -1)
            put(f, "to get in your ride.", 85, 167, 14)
        shot = f.view(Shot)
        shot.phone, self.phone_part = self.phone_part, None
        x1, y0 = round(CORNER[2] * 1920), round(CORNER[1] * 1080)
        big = cv2.resize(f[y0 * H // 1080:, :x1 * W // 1920], (x1, 1080 - y0), interpolation=cv2.INTER_LINEAR)
        if self.icon is not None:
            x, y = (v * 1.875 for v in reading.center_px)
            left, top, right, low = (v * 1.875 for v in reading.roi_px)
            x, y = min(max(x + self.icon[0] * 8, left), right), min(max(y - self.icon[1] * 8 * minimap_icons.FLAT, top), low)
            t, m = minimap_icons._cab(1.0)
            h, w = t.shape
            x, y = max(0, round(x - w / 2)), min(1080 - h, round(y - h / 2)) - y0
            spot = big[y:y + h, x:x + w]
            m = (m > 0) & (np.abs(t - 0.45) > 0.04)
            spot[m] = (t[m] * 245)[:, None]
        shot.corner = big
        f[y0 * H // 1080:, :x1 * W // 1920] = cv2.resize(shot.corner, (x1 * W // 1920, H - y0 * H // 1080), interpolation=cv2.INTER_AREA)
        return shot

    def draw_phone(self, f):
        k = 3
        page, up = np.full((280 * k, 250 * k, 3), 60, np.uint8), 130 * k  # so much more above the buttons
        label(f, 4, "BACK" if self.phone != "home" else "EXIT")
        if self.phone == "home":
            label(f, 3, "SELECT")
            f[330:570, 575:760] = 120
            name = self.apps[4 * self.at[0] + self.at[1]]
            pill = np.full((22 * 4, 70 * 4, 3), 120, np.uint8)
            cv2.rectangle(pill, (10, 10), (270, 78), (70, 70, 70), -1)
            a = words(name, 40, 235, 0.7)
            a = cv2.resize(a, (round(cab._text(name)[1] / cab._text("RydeMe")[1] * 30.9 * 4), 32), interpolation=cv2.INTER_AREA) if len(name) < 9 else a[:32, :200]
            x = 140 - a.shape[1] // 2
            pill[28:28 + a.shape[0], x:x + a.shape[1]] = np.maximum(pill[28:28 + a.shape[0], x:x + a.shape[1]], a[..., None])
            m = cv2.getRotationMatrix2D((140, 44), -3.5, 0.25)
            m[:, 2] += 35 - 140, 13 - 44
            f[473:499, 629:699] = cv2.warpAffine(pill, m, (70, 26), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
            return
        f[80:560, 360:620] = 50
        if self.phone == "other" or self.spoil == "suspended":
            return
        label(f, 3, "SELECT")
        if self.spoil == "list":
            cv2.rectangle(page, (12 * k, up + 20 * k), (190 * k, up + 80 * k), (190, 80, 220), 2 * k)
        else:
            for i, b in enumerate(self.buttons):
                y = up + (10 + 36 * i) * k
                cv2.rectangle(page, (12 * k, y), (190 * k, y + 27 * k), (35, 30, 30), -1)
                if i == self.button:
                    cv2.rectangle(page, (12 * k, y), (190 * k, y + 27 * k), (190, 80, 220), round(1.5 * k))
                a = words(b + f" (${self.price})" * (b == "Book Ryde"), 38, 235, 0)
                wide = round(0.27 * 178 * k * cab._text(b)[1] / cab._text("Book Ryde")[1] * a.shape[1] / words(b, 38, 235, 0).shape[1])
                a = cv2.resize(a, (wide, round(a.shape[0] * wide / a.shape[1])), interpolation=cv2.INTER_AREA)
                x, y = (24 + 12 * b.startswith("Change")) * k, y + 14 * k - a.shape[0] // 2
                page[y:y + a.shape[0], x:x + wide] = np.maximum(page[y:y + a.shape[0], x:x + wide], a[..., None])
            if self.booked is None and self.spoil != "too close":
                a = cv2.resize(words(f"${self.price}", 38, 255, 2), None, fx=0.25 * k, fy=0.25 * k, interpolation=cv2.INTER_AREA)
                spot = page[up - 84 * k - a.shape[0] // 2:, round(38.7 * k):][:a.shape[0], :a.shape[1]]
                spot[:] = spot * (1 - a[..., None] / 255.0) + np.array((125, 50, 215)) * (a[..., None] / 255.0)
                if self.spoil in ("price covered", "cost covered"):  # by a finger, for example
                    x, y = (104, 24) if self.spoil == "price covered" else (52, -84)
                    cv2.circle(page, (x * k, up + y * k), 11 * k, (110, 140, 190), -1)
        m = cv2.getRotationMatrix2D((0, up), -6.5, 1 / k)
        m[:, 2] += 385, 380 - up
        cv2.warpAffine(page, m, (W, H), dst=f, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT)
        if self.sharp:
            x0, y0, x1, y1 = (round(v * n) for v, n in zip(PHONE, (1920, 1080) * 2))
            m *= 1920 / W
            m[:, 2] -= x0, y0
            self.phone_part = cv2.warpAffine(page, m, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA, borderValue=(60, 60, 60))


GROUND = cv2.resize(np.random.default_rng(5).integers(70, 130, (60, 100, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
GROUND[471:561, 18:178] = 110


def play(g, seconds=1300, dt=0.13, looks=True, stop=None, limit=50):
    """-> the finished Cab."""
    c = Cab(0.0, limit)
    g.pressed = []
    while not c.done and g.t < seconds and not (stop and stop(g)):
        boxes = g.boxes() if looks and c.looks and round(g.t / dt) % 3 == 0 else None
        if boxes is not None:
            c.see(boxes, posture(boxes))
        p = c.update(g.draw(GROUND), g.t, True, READING)
        if p.press:
            g.pressed.append(p.press)
            g.tap(p.press)
        assert not p.lt and not p.rt and p.press not in ("X", "LB", "RB")
        g.move(p.lx, p.ly, p.rx, dt)
    assert c.done or stop
    return c


# ------------------------------------------------------------------ what the pictures show
def test_the_screens_are_told_apart():
    g = Street()
    assert View(g.draw(GROUND)).phone == "" and not View(g.draw(GROUND)).driver
    g.phone = "home"
    for i, name in enumerate(APPS):
        g.at = divmod(i, 4)
        v = View(g.draw(GROUND))
        assert v.phone == "home" and v.on_rydeme == (name == "RydeMe"), name
    g.phone = "rydeme"
    for i, b in enumerate(("Book Ryde", "Choose Ryde", "Change Destination")):
        g.button = i
        v = View(g.draw(GROUND))
        assert v.phone == "app" and v.button == b
    g.booked, g.button = 0.0, 0
    assert View(g.draw(GROUND)).button == "Cancel Ryde"
    g.spoil = "list"
    assert View(g.draw(GROUND)).button == "list"


@pytest.mark.parametrize("part", range(4))
def test_prices_are_read_and_never_too_low(part):
    """In noise and compression. What is nearly as likely counts too, so the highest of those must not be below the price."""
    r, right = np.random.default_rng(part), 0
    for _ in range(12):
        g = Street()
        g.phone, g.price = "rydeme", int(r.integers(5, 100) if r.random() < 0.7 else r.integers(100, 400))
        f = np.clip(g.draw(GROUND) + r.normal(0, r.uniform(0, 6), (H, W, 1)), 0, 255).astype(np.uint8)
        price = View(cv2.imdecode(cv2.imencode(".jpg", f, [1, int(r.integers(55, 95))])[1], 1)).price
        best = max(price.values(), default=0)
        right += bool(price) and max(price, key=price.get) == g.price
        assert not price or max(v for v, like in price.items() if like > best - cab.NOT_SURE / 2) >= g.price, (g.price, price)
    assert right >= 9


@pytest.mark.parametrize("price, limit, books", ((46, 50, True), (12, 50, True), (190, 50, False), (190, 250, True), (64, 50, False),
                                                 (46, 45, False), (46, 0, False)))
def test_a_cab_is_booked_only_within_the_limit(price, limit, books):
    g = Street()
    g.price = price
    c = play(g, limit=limit, stop=lambda g: g.booking and not g.phone)
    assert g.booking == books and not g.phone and not g.wrong
    if books:
        assert any(f"it costs ${price}" in s for s in c.log)
    else:
        assert not c.ok and ("may not book" if not limit else f"${price}") in c.why, c.why


@pytest.mark.parametrize("spoil", ("price covered", "cost covered"))
def test_no_price_no_cab(spoil):
    g = Street(spoil)
    c = play(g)
    assert not c.ok and g.booking == 0 and not g.phone and "price was not readable" in c.why


@pytest.mark.parametrize("shift", (0, 1))
def test_the_price_changes_all_the_time(shift):
    g = Street()
    draw = g.draw
    g.draw = lambda *a: (setattr(g, "price", (46, 146)[(round(g.t / 0.13) + shift) % 2]), draw(*a))[1]
    assert not play(g).ok and g.booking == 0


@pytest.mark.parametrize("after", range(1, 11))
def test_the_price_goes_up_while_it_is_read(after):
    g, seen = Street(), []
    draw = g.draw

    def picture(*a):
        if g.phone == "rydeme" and g.buttons[g.button] == "Book Ryde":
            seen.append(1)
        g.price = 46 if len(seen) <= after else 146
        return draw(*a)
    g.draw = picture
    play(g, stop=lambda g: g.booking and not g.phone)
    assert not g.booking or g.price == 46


def test_the_messages_are_told_apart():
    for text, means in cab.NOTICES.items():
        f = GROUND.copy()
        f[517:560, 795:1005] = 50
        put(f, text, 843, 547, 12)
        assert View(f).notice == means
    f = GROUND.copy()
    f[517:560, 795:1005] = 50
    put(f, "You have a new message", 843, 547, 12)
    assert View(f).notice == ""


def test_the_cab_on_the_minimap_but_no_other_car():
    g = Street(at=(5.0, 6.0))
    g.booked, g.t = 0.0, 20.0
    s = View(g.draw(GROUND), READING).cab
    assert s.inside and abs(s.dx - 40) < 4 and abs(s.dy + 6 * 8 * minimap_icons.FLAT) < 4
    assert View(g.draw(GROUND)).cab is None  # no minimap, no icon
    g.place = np.array((80.0, 0.0))
    assert not View(g.draw(GROUND), READING).cab.inside
    shot = g.draw(GROUND)
    f = shot.corner
    for colour in ((160, 160, 160), (170, 220, 60)):  # the player's own cars: grey, teal
        g.booked = None
        f = g.draw(GROUND)
        t, m = minimap_icons._cab(1.0)
        f.corner[150:169, 100:120][m > 0] = (t[m > 0][:, None] * colour)
        assert View(f, READING).cab is None


def ring(f, x, y, colour=(180, 215, 100)):
    for a in (0, 90, 180, 270):
        cv2.ellipse(f, (x, y), (19, 19), 0, a - 28, a + 28, colour, 4, cv2.LINE_AA)
    cv2.rectangle(f, (x - 10, y - 10), (x + 10, y + 10), (150, 70, 230), -1)


def test_the_ring_round_a_destination():
    big = cv2.resize(GROUND, (1920, 1080))
    assert minimap_icons.destination_ring(resize_max_width(big), READING) is None
    ring(big, 184 + 40, 1012 - 60)
    s = minimap_icons.destination_ring(resize_max_width(big), READING)
    assert s.inside and abs(s.dx - 40) < 3 and abs(s.dy + 60) < 3 and 0.3 < s.side < 0.6
    big = cv2.resize(GROUND, (1920, 1080))
    cv2.circle(big, (220, 950), 19, (180, 215, 100), 4)
    cv2.circle(big, (220, 950), 11, (180, 215, 100), -1)  # filled: some other teal icon
    assert minimap_icons.destination_ring(resize_max_width(big), READING) is None
    assert minimap_icons.destination_ring(np.zeros((1080, 2560, 3), np.uint8), READING) is None


def test_which_car_is_the_cab():
    far = Box("car", 0.9, 0.4, 0.4, 0.5, 0.5)
    left = Box("car", 0.8, 0.0, 0.4, 0.35, 0.7)
    assert only_car([PERSON, CAR, far], 0.0) and only_car([left], -1.0)
    assert not only_car([CAR, left], 0.0) and not only_car([PERSON], 0.0) and not only_car([], 0.0)
    assert not only_car([CAR], math.radians(150)) and not only_car([left], 1.0)  # it is somewhere else


# ------------------------------------------------------------------ from the phone to the destination
@pytest.mark.parametrize("g", (
    Street(), Street(start=(1, 3)), Street(start=(1, 0), at=(-9.0, 6.0)), Street("second button"), Street("no message", at=(4.0, 5.0)),
    Street("no prompt"), Street(apps=["RydeMe"]), Street(apps=APPS[3:] + APPS[:3], start=(1, 1))),
    ids=("as in the guides", "another app is chosen", "it stands ahead", "the second button is chosen", "message missed", "no prompt",
         "one app", "other order"))
def test_a_ride(g):
    c = play(g)
    assert c.ok, (c.why, g.pressed)
    assert g.booking == 1 and g.out is not None and not g.phone and not g.wrong
    assert g.pressed.count("Y") == 1 and "X" not in g.pressed


def test_a_cab_beside_the_camera_is_looked_at():
    """It stopped right beside it, where the camera does not see it."""
    g = Street("no prompt", at=(3.0, 0.3))
    assert play(g).ok and g.booking == 1 and not g.wrong


def test_bad_pictures_in_between_do_not_end_the_booking(monkeypatch):
    """The button was readable now and then, but never in two pictures one after the other."""
    real, n = View.button.func, iter(range(10 ** 6))
    flicker = cached_property(lambda v: real(v) if next(n) % 2 else "")
    flicker.__set_name__(View, "button")
    monkeypatch.setattr(View, "button", flicker)
    g = Street()
    assert play(g).ok and g.booking == 1 and not g.wrong


@pytest.mark.parametrize("spoil, why", (
    ("no phone", "phone was not recognised"), ("suspended", "takes no booking"), ("too close", "no ride to there"), ("list", "does not know"),
    ("not taken", "did not take"), ("no driver", "no driver"), ("canceled", "cancelled"), ("no cab", "no cab came"), ("two cars", "not clear which car"),
    ("blocked", "in the way"), ("never sits", "not clear whether")))
def test_when_something_is_wrong_it_stops_and_puts_the_phone_away(spoil, why):
    g = Street(spoil)
    c = play(g)
    assert not c.ok and why in c.why and not g.phone and g.booking <= 1 and g.sat is None and not g.wrong
    assert "Y" not in g.pressed or spoil == "never sits"


def test_without_the_app_nothing_is_opened():
    g = Street(apps=["WhatUp", "BuckMe", "Settings", "Camera", "Fitness"])
    c = play(g)
    assert not c.ok and "not found" in c.why and "A" not in g.pressed and not g.phone and not g.wrong


@pytest.mark.parametrize("n", range(1, 9))
def test_a_lost_press_never_books_twice(n):
    g = Street(lost=(n,), start=(1, 1))
    c = play(g)
    assert g.booking <= 1 and not g.wrong and not g.phone
    assert c.ok or "RydeMe" in c.why  # only a lost Cross ends it: it is never pressed again


def test_a_driver_who_does_not_wait():
    g = Street(at=(60.0, 0.0))
    g.waits = 10.0
    c = play(g)
    assert not c.ok and ("did not wait" in c.why or "gone" in c.why) and "Y" not in g.pressed


def test_after_a_pause_it_finds_out_how_far_it_was():
    g = Street()
    play(g, stop=lambda g: g.since > 3)  # booked: "Cancel Ryde" is not pressed
    c = play(g)
    assert c.ok and g.booking == 1 and not g.wrong, c.why
    g = Street()
    play(g, stop=lambda g: g.riding)
    c = play(g)
    assert c.ok and not g.pressed, c.why  # it sits in it: only wait


def test_a_ride_ends_only_when_it_stands_outside():
    g = Street("dark")  # DRIVER cannot be read
    g.booked, g.sat, g.spoil = -30.0, -5.0, ""
    g.ride_s = 60.0
    c = play(g, stop=lambda g: g.t > 5 and setattr(g, "spoil", "dark"))
    assert c.ok and g.out is not None and g.t > g.out
    g = Street()
    g.booked, g.sat, g.ride_s = -30.0, -5.0, 1e9
    c = play(g, dt=0.4)
    assert not c.ok and "15 minutes" in c.why and not g.pressed
