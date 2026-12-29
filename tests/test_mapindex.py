"""The way through the map's Index, with a drawn one that answers the D-pad. Its places on the screen are those of real
pictures; how it moves is not known for sure, so it is drawn in several ways."""

from functools import lru_cache

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import mapindex
import menutext
from capture import resize_max_width
from mapindex import GROUPS, Find, Finder, look

W, H = 1280, 720
GYMS = [("Dynamix Fitness", 0.62), ("Muscle Sands", 2.57), ("Zenith", 0.19), ("Ajax Gym", 1.44)]
GAS = [(f"{n} Gas - {a}", d) for n, a, d in (("247", "Key Lento", 3.1), ("Arrow", "Hamlet", 0.85), ("Alpha", "Kelly", 4.02),
                                             ("Eager Beaver", "Gellhorn", 7.5))]
INDEX = {3: {"Raceways": [("Gellhorn Raceway", 3.3)], "Gyms": GYMS, "Clubs": [("Venus", 1.1)]},
         5: {"Mod Shops": [("Rideout Customs", 0.4)], "Gas Stations": GAS, "Train Stations": [("Bayside", 0.7)]},
         8: {"Convenience Stores": [("24/7", 0.05)], "Fast Food": [("Taco Bomb", 0.93), ("Burger Shot", 0.51)],
             "Bars": [("Pier 9", 0.02)], "Street Food": [("Hot Dogs", 0.35)]}}


@lru_cache(maxsize=2000)
def words(text, size, bright, bold):
    im = Image.new("L", (700, 60), 0)
    draw, font, x = ImageDraw.Draw(im), ImageFont.load_default(size), 5.0
    for c in text if bold else [text]:  # the capitals stand apart
        draw.text((x, 10), c, fill=bright, font=font, stroke_width=0.4 * bold)
        x += draw.textlength(c, font=font) + 2
    a = np.array(im)
    x, y, w, h = cv2.boundingRect((a > 40).astype(np.uint8))
    return a[y:y + h, x:x + w]


def write(f, text, x, y, size=17, bright=245, right=False, bold=0, dark=False):
    """With the middle of the capitals at ``y``; ``x``: where it begins, or ends."""
    if not text:
        return
    a = words(text, size, bright, bold)
    cap = words("H", size, bright, bold).shape[0]
    top = words("H" + text, size, bright, bold).shape[0]
    y0 = round(y - cap / 2) - max(0, a.shape[0] - top)
    x0 = x - a.shape[1] if right else x
    part = f[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
    a = a[:part.shape[0], :part.shape[1], None].astype(np.float32) / 255
    part[:] = (part * (1 - a) + (20 if dark else 255) * a).astype(np.uint8)


@lru_cache
def large(c):
    im = Image.new("L", (400, 160), 0)
    ImageDraw.Draw(im).text((40, 20), c, fill=255, font=ImageFont.load_default(90), stroke_width=1)
    return np.array(im)


def sign(f, text):
    """The distance below the chosen place: narrow, white, with a dark rim."""
    big, x = 60, 0  # large first, every letter as wide as in the recorded pictures
    page = np.zeros((big + 20, 700), np.uint8)
    number, _, unit = text.partition(" ")
    for c in [*number, " ", unit]:
        wide = {"1": 0.26, ".": 0.13, " ": 0.12, "mi": 1.15, "ft": 0.88, "km": 1.25, "m": 0.72}.get(c, 0.47)
        if c.strip():
            ink, zero = large(c), large("0")
            cap = cv2.boundingRect(zero)[3]
            px, py, pw, ph = cv2.boundingRect(ink)
            high = max(2, round(ph / cap * big))
            page[5 + big - high:5 + big, x:x + round(wide * big)] = cv2.resize(ink[py:py + ph, px:px + pw], (round(wide * big), high))
        x += round((wide + 0.13) * big)
    k = mapindex.DIGIT * H / big
    a = cv2.resize(page[:, :x], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    a = cv2.copyMakeBorder(a, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    rim = cv2.dilate(a, np.ones((4, 4), np.uint8)).astype(np.float32)[..., None] / 255
    x0, y0 = W // 2 - a.shape[1] // 2, round(0.516 * H) - a.shape[0] // 2
    part = f[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
    ink = a.astype(np.float32)[..., None] / 255
    part[:] = ((part * (1 - rim) + 35 * rim) * (1 - ink) + 250 * ink).astype(np.uint8)


class Map:
    """``rail``: the signs on the left move at once, or only with the Index open. ``wrap``: the lists go round."""

    def __init__(self, index=INDEX, rail="closed", wrap=False, first=1, spoil=""):
        self.index, self.rail, self.wrap, self.group, self.spoil = index, rail, wrap, first, spoil
        self.map = self.open = False
        self.kind, self.i, self.focus = None, 0, "rail" if rail == "open" else "rows"
        self.destination, self.pressed, self.wrong = None, [], []
        self.ground = cv2.resize(np.random.default_rng(5).integers(110, 215, (12, 20, 3), np.uint8), (W, H))
        self.world = cv2.resize(np.random.default_rng(6).integers(30, 90, (9, 16, 3), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

    # -- what it does
    def rows(self):
        g = self.index.get(self.group, {"Nothing": []})
        return [n for n, _ in g[self.kind]] if self.kind else list(g)

    def place(self):
        """The chosen place, or None."""
        return self.index[self.group][self.kind][self.i] if self.open and self.kind else None

    def tap(self, b):
        self.pressed.append(b)
        if not self.map:
            if b == "BACK" and self.spoil != "no map":
                self.map, self.open = True, False
            elif b != "BACK":
                self.wrong.append(b)
            return
        if b == "B":
            if self.spoil == "stays":
                return
            if self.open:
                self.open, self.kind = False, None
            else:
                self.map = False
        elif b in ("DPAD_DOWN", "DPAD_UP"):
            step = 1 if b == "DPAD_DOWN" else -1
            if self.open and self.focus == "rows":
                n = len(self.rows())
                self.i = (self.i + step) % n if self.wrap else min(n - 1, max(0, self.i + step))
            elif self.spoil != "no groups" and (self.rail == "closed" and not self.open or self.rail == "open" and self.open):
                self.group = min(8, max(0, self.group + step))
                self.i = 0
        elif b == "DPAD_RIGHT":
            if not self.open:
                self.open, self.i, self.kind = True, 0, None
                self.focus = "rail" if self.rail == "open" and self.group == 1 else "rows"
            elif self.focus == "rail":
                self.focus = "rows"
            elif self.kind is None and self.index.get(self.group):
                self.kind, self.i = self.rows()[self.i], 0
        elif b == "DPAD_LEFT" and self.open:
            if self.kind:
                self.i, self.kind = list(self.index[self.group]).index(self.kind), None
            elif self.rail == "open":
                self.focus = "rail"
        elif b == "A":
            if self.place() is None:
                self.wrong.append(b)
            elif self.spoil != "not taken":
                self.destination = None if self.destination == self.place()[0] else self.place()[0]

    # -- how it looks
    def picture(self):
        if not self.map:
            return self.world
        f, chosen = self.ground.copy(), self.place()
        cross = "" if self.open and chosen is None or self.spoil == "no cross" else (
            "REMOVE DESTINATION" if chosen and chosen[0] == self.destination else "SET DESTINATION")
        if self.open:
            f[:, :round(mapindex.PANEL * W)] = (48, 38, 34)
            title = "STYLE" if self.spoil == "wrong title" else GROUPS[self.group]
            write(f, title, 22, round(0.056 * H), 24, bold=1)
            n, rows = self.i, self.rows()
            top = max(0, n - 12)
            for j, row in enumerate(rows[top:top + 14]):
                y = round((0.1307 + j * mapindex.ROW_H) * H)
                mine = top + j == n and self.focus == "rows"
                if mine:
                    a, b = round(y - 0.029 * H), round(y + 0.029 * H)
                    f[a:b, 68:341] = np.linspace(250, 130, 273)[None, :, None].astype(np.uint8)
                f[y - 7:y + 7, 82:96] = (120, 60, 160)
                write(f, row, 104, y, 19, dark=mine)
                if self.kind is None:
                    write(f, ">", 316, y, 17, dark=mine)
        else:
            f[round(0.1 * H):round(0.575 * H), 13:62] = (32, 26, 24)
        for j in range(9):
            y = round((mapindex.GROUP_Y + j * mapindex.GROUP_STEP) * H)
            if j == self.group and self.spoil != "no group":
                f[y - 16:y + 16, 21:53] = 120
            cv2.circle(f, (37, y), 7, (240, 240, 240), -1)
        for j, label in enumerate(("RECENTER", "2D VIEW", "ADD MARKER", cross, "CLOSE MENU" if self.open else "EXIT")):
            y = round((mapindex.LABEL_Y + j * mapindex.LABEL_STEP) * H)
            f[y - 13:y + 13, 1050:1262] = (110, 90, 40)
            write(f, label, 1228, y, 13, right=True, bold=1)
            cv2.circle(f, (1244, y), 9, (245, 245, 245), 1)
        if chosen:
            sign(f, chosen[1] if isinstance(chosen[1], str) else f"{chosen[1]:.2f} mi")
        return f


def play(game, find, names=(), seconds=200, dt=0.05, each=lambda t: None):
    """The Finder with this map, at 20 pictures a second. The map answers a press 0.15 s later."""
    s, t, later, key, shown = Finder(find, 0.0, names=names), 0.0, [], None, None
    while not s.done and t < seconds:
        each(t)
        while later and later[0][0] <= t:
            game.tap(later.pop(0)[1])
        now = (game.map, game.open, game.group, game.kind, game.i, game.focus, game.destination, game.spoil)
        fresh = now != key
        if fresh:
            key, shown = now, resize_max_width(game.picture())  # as Leonida gets it
        p = s.update(shown, t, fresh)
        assert p.lx == p.ly == p.lt == p.rt == 0 and p.keep == ""
        if p.press:
            later.append((t + 0.15, p.press))
        t += dt
    assert s.done, "it never ends"
    assert not game.wrong and "X" not in game.pressed and "START" not in game.pressed
    s.t = t
    return s


# ------------------------------------------------------------------ reading
def test_the_drawn_map_is_read():
    g = Map()
    assert look(g.picture()) is None
    g.map = True
    s = look(g.picture())
    assert (s.open, s.group, s.cross) == (False, 1, "set")
    g.group, g.open, g.kind, g.i = 3, True, "Gyms", 1
    for size in ((1024, 576), (1280, 720), (1920, 1080), (2560, 1440)):
        f = resize_max_width(g.picture()) if size[0] < W else cv2.resize(g.picture(), size, interpolation=cv2.INTER_CUBIC)
        s = look(f)
        assert (s.open, s.group, s.cross) == (True, 3, "set"), size
        assert menutext.fits(s.row, "Muscle Sands") > 0.8 and menutext.fits(s.title, "ACTIVITIES") > 0.8
        assert mapindex.how_far(f) == pytest.approx((2.57 * 1609, 2.57 * 1609)), size


@pytest.mark.parametrize("text, metres", (("0.85 mi", 1368), ("0.11 mi", 177), ("2.57 mi", 4135), ("55 ft", 16.8), ("940 ft", 287),
                                          ("12.34 mi", 19855), ("1.62 km", 1620), ("0.35 mi", 563)))
def test_distances(text, metres):
    rng, right = np.random.default_rng(1), 0
    for _ in range(10):
        f = cv2.resize(rng.integers(90, 235, (6, 10, 3), np.uint8), (W, H))
        sign(f, text)
        read = mapindex.how_far(resize_max_width(np.clip(f + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)))
        assert read is None or read[0] * 0.99 <= metres <= read[1] * 1.01
        right += read is not None and read[0] == read[1]
    assert right >= 8 or "6" in text  # a 6 looks much like an 8


def test_a_faint_reading_only_rules_a_place_out(monkeypatch):
    f = np.zeros((H, W, 3), np.uint8)
    for scores, far in (({"0.85 mi": 0.8, "0.35 mi": 0.7}, (0.85, 0.85)), ({"0.85 mi": 0.8, "0.86 mi": 0.795}, (0.85, 0.86)),
                        ({"0.85 mi": 0.65, "0.35 mi": 0.64}, (0.35, float("inf"))), ({"0.85 mi": 0.55}, None),
                        ({"9 mi": 0.8, "3.9 mi": 0.75}, (3.9, 9))):
        monkeypatch.setattr(menutext, "_readings", lambda *_a, s=scores: list(s.items()))
        read = mapindex.how_far(f)
        assert read is None if far is None else read == pytest.approx([v * 1609 for v in far]), scores


def test_no_distance_on_an_empty_map():
    rng = np.random.default_rng(2)
    assert not any(mapindex.how_far(cv2.resize(rng.integers(0, 255, (9 * k, 16 * k, 3), np.uint8), (W, H)))
                   for k in (1, 2, 4, 8, 20) for _ in range(6))


# ------------------------------------------------------------------ the whole way
@pytest.mark.parametrize("rail", ("closed", "open"))
@pytest.mark.parametrize("wrap", (False, True))
@pytest.mark.parametrize("kind, place", (("gym", "Zenith"), ("gas", "Arrow Gas - Hamlet"), ("food", "Hot Dogs")))
def test_the_nearest(rail, wrap, kind, place):
    g = Map(rail=rail, wrap=wrap)
    s = play(g, Find(kind))
    assert s.ok and g.destination == place and not g.map, (s.why, s.log, g.pressed)
    assert g.pressed.count("A") == 1 and s.t < 100


@pytest.mark.parametrize("name", ("Muscle Sands", "Ajax Gym"))
def test_a_place_by_its_name(name):
    g = Map()
    s = play(g, Find("gym", name), names=tuple(n for n, _ in GYMS))
    assert s.ok and g.destination == name and not g.map, s.why


def test_a_place_that_is_not_there_or_not_clear():
    g = Map()
    s = play(g, Find("gym", "Venus Fitness"), names=("Venus Fitness", "Dynamix Fitness"))
    assert not s.ok and "not be discovered" in s.why and g.destination is None and not g.map and "A" not in g.pressed
    s = Finder(Find("gas", "Arrow Gas"), 0.0, names=("Arrow Gas", "Arrow Cas"))
    assert s._is_it("ARR0W GAS") and not s._is_it("Arrow Oas") and not s._is_it("Arrow Cas") and not s._is_it("Alpha Gas")


def test_it_is_the_destination_already():
    g = Map()
    g.destination = "Zenith"
    s = play(g, Find("gym"))
    assert s.ok and g.destination == "Zenith" and "A" not in g.pressed  # Cross would remove it


def test_a_long_list():
    many = [(f"Station {chr(65 + i)}{chr(75 + i % 9)}{chr(80 - i % 7)}", 1 + i / 50) for i in range(20)]
    many[17] = ("Far Down", 0.42)
    g = Map(index={5: {"Gas Stations": many}})
    s = play(g, Find("gas"))
    assert s.ok and g.destination == "Far Down", (s.why, s.log)


@pytest.mark.parametrize("spoil, why", (("no map", "not recognised"), ("no groups", "from one group"), ("no group", "not recognised"),
                                        ("wrong title", "instead of"), ("no cross", "SET DESTINATION"), ("not taken", "did not take")))
def test_every_way_of_failing_closes_the_map(spoil, why):
    g = Map(spoil=spoil)
    s = play(g, Find("gym"))
    assert not s.ok and why in s.why and not g.map and g.destination is None, (s.why, g.pressed)
    assert g.pressed.count("A") <= (spoil == "not taken")


def test_nothing_discovered_and_a_map_that_stays_open():
    s = play(g := Map(index={3: {"Raceways": [("Gellhorn", 1.0)]}}), Find("gym"))
    assert not s.ok and "does not list" in s.why and not g.map
    s = play(g := Map(spoil="stays"), Find("gym"))
    assert not s.ok and g.pressed.count("B") <= 4 and "did not close" in s.why


def test_distances_that_cannot_be_read():
    few = [("One", "?"), ("Two", 0.5), *((n, 0.7 + i / 10) for i, n in enumerate(("Drei", "Vier", "Acht", "Neun", "Elf", "Hut", "Rot", "Blau")))]
    s = play(g := Map(index={3: {"Gyms": few}}), Find("gym"))
    assert s.ok and g.destination == "Two" and "1 could not be read" in s.log[-1]
    s = play(g := Map(index={3: {"Gyms": [("One", "?"), ("Two", 0.5)]}}), Find("gym"))
    assert not s.ok and "nearest is not known" in s.why and g.destination is None and not g.map


def test_the_map_goes_away_in_the_middle():
    for moment in np.arange(0.5, 12, 0.9):
        g = Map()

        def each(t, g=g, moment=moment):
            if t > moment and g.spoil != "no map":
                g.map, g.spoil = False, "no map"
            if t < moment + 0.25:
                g.wrong.clear()  # this one was on its way already
        s = play(g, Find("gym"), each=each)
        assert s.ok == (g.destination is not None)  # ``play`` has checked that nothing was pressed in the world
