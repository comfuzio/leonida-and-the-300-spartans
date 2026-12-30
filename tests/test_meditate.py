"""A pretended meditation: rings that fill while the triggers are pulled, and dots that drift and are pushed back. All
pictures are drawn; nobody has compared them with the game yet."""

import math

import cv2
import numpy as np
import pytest

import meditate
import signs
from meditate import HOME, RADIUS, Hold, Meditate, dot, ring, shrink
from test_signs import paste, scenery

GROUND = cv2.resize(scenery(light=0.35), (1024, 576), interpolation=cv2.INTER_AREA)
SIGNS = {}


def put(f, name, x, y, k=1.0):
    """A button sign, in a picture 1024 wide."""
    if name not in SIGNS:
        big = np.full((90, 90, 3), 22, np.uint8)
        paste(big, name, 24, 24)
        SIGNS[name] = cv2.resize(big, (48, 48), interpolation=cv2.INTER_AREA)
    w, h = (10, 8) if name in ("LT", "RT") else (9, 9)
    f[y - h:y + h, x - w:x + w] = SIGNS[name][24 - h:24 + h, 24 - w:24 + w]


def words(f, text, x, y, size=17):
    cv2.putText(f, text, (x, y), (245, 245, 245), cv2.FontFace("sans"), size, 600)


def draw_ring(f, at, share, pink):
    cv2.circle(f, at, RADIUS, (70, 70, 70), 3, cv2.LINE_AA)
    if share > 0.01:
        cv2.ellipse(f, at, (RADIUS, RADIUS), -90, 0, 360 * share, (95, 35, 185) if pink else (235, 235, 235), 3, cv2.LINE_AA)


def draw_dot(f, at, letter=""):
    p = (round(at[0] * 16), round(at[1] * 16))
    cv2.circle(f, p, 9 * 16, (240, 240, 240), -1, cv2.LINE_AA, 4)
    if letter:
        cv2.putText(f, letter, (round(at[0]) - 3, round(at[1]) + 4), (40, 40, 40), cv2.FontFace("sans"), 10, 600)


class Mat:
    """What the game does. ``late``: seconds from the pad to the picture; ``push``: pixels per second at full stick."""

    def __init__(self, seed=1, late=0.12, drift=28.0, push=130.0, ignores=0, length=205.0, noise=5, ends=True, letter="", ground=None):
        self.rng = np.random.default_rng(seed)
        self.late, self.drift, self.push, self.ignores, self.length, self.noise = late, drift, push, ignores, length, noise
        self.ends, self.letter, self.ground = ends, letter, GROUND if ground is None else ground
        self.t, self.began, self.gone = 0.0, None, None
        self.held, self.triangle, self.lie = 0.0, [], []
        self.wishes = []  # what the pad did, with the time at which it arrives
        self.pads = signs.Pads()
        self.phase, self.phase_t = "in", 0.0
        self.fill, self.breaths, self.wrong = 0.0, 0, []
        self.dots = np.array(HOME, float)
        self.wind = np.zeros((2, 2))
        self.away = []
        self.presses = []

    @property
    def sits(self):
        return self.began is not None and self.t - self.began > 4.0

    @property
    def over(self):
        return self.sits and self.ends and self.t - self.began - 4.0 > self.length

    @property
    def shows(self):
        """Three breaths, then twelve seconds of dots."""
        return "nothing" if not self.sits or self.over else self.scene

    dirt, n = None, 0
    scene = "breath"
    scene_t = 0.0

    def send(self, p):
        self.wishes.append((self.t + self.late, p))
        if p.press:
            self.presses.append((p.press, p.hold))
            if p.press == "Y" and self.began is None and p.hold >= 0.3:
                if len(self.presses) > self.ignores:
                    self.began = self.t + p.hold

    def go(self, dt):
        self.t += dt
        while self.wishes and self.wishes[0][0] <= self.t:
            self.pads = self.wishes.pop(0)[1]
        p = self.pads
        if not self.sits or self.over:
            self.scene_t = self.t
            return
        if self.scene == "breath":
            pull = min(p.lt, p.rt)
            if self.phase == "in":
                self.fill = min(1.0, self.fill + pull * dt / 2.6)
                if self.fill >= 1.0 and pull < 0.1:
                    self.phase, self.phase_t = "pink", self.t
                    if self.t - self.full_t > 1.5:
                        self.wrong.append(("held on", self.t))
                elif self.fill < 1.0:
                    self.full_t = self.t
            elif self.phase == "pink":
                if self.t - self.phase_t > 0.6:
                    self.phase = "out"
            else:
                self.fill = max(0.0, self.fill - pull * dt / 2.6)
                if self.fill <= 0.0 and pull < 0.1:
                    self.phase, self.breaths = "in", self.breaths + 1
                    if self.breaths % 3 == 0:
                        self.scene, self.scene_t = "dots", self.t
                        self.dots = np.array(HOME, float)
                        self.wind = self.rng.normal(0, 1, (2, 2))
                        self.wind *= self.drift / np.linalg.norm(self.wind, axis=1)[:, None]
        else:
            stick = np.array([(p.lx, -p.ly), (p.rx, -p.ry)])
            self.wind += self.rng.normal(0, 0.25 * self.drift, (2, 2)) * math.sqrt(dt)
            self.wind *= np.minimum(1.0, 1.4 * self.drift / np.linalg.norm(self.wind, axis=1))[:, None]
            self.dots += (self.wind + self.push * stick) * dt
            off = np.linalg.norm(self.dots - HOME, axis=1)
            if self.t - self.scene_t > 3:
                self.away.append(off.max())
            if off.max() > 95:
                self.wrong.append(("dot lost", round(self.t, 1)))
                self.dots = np.array(HOME, float)
            if self.t - self.scene_t > 12:
                self.scene, self.phase, self.fill = "breath", "in", 0.0

    def picture(self):
        f = self.ground.copy()
        if self.began is None:
            put(f, "Y", 470, 500)
            words(f, "MEDITATE", 486, 506)
        elif self.shows == "breath":
            for at, name in zip(HOME, ("LT", "RT")):
                draw_ring(f, at, self.fill, self.phase != "in" and self.phase != "pink")
                put(f, name, *at)
        elif self.shows == "dots":
            for at, letter in zip(self.dots, "LR"):
                draw_dot(f, at, letter if self.letter else "")
        if self.noise:  # some fields of noise that take turns: new ones for every picture would take most of the time
            y, x = (slice(400, 576), slice(400, 760)) if self.began is None else (slice(170, 410), slice(270, 760))  # what is looked at
            if self.dirt is None:
                self.dirt = [np.repeat(self.rng.normal(0, self.noise, (240, 490, 1)), 3, 2).astype(np.int16) for _ in range(7)]
            self.n += 1
            part = f[y, x].astype(np.int16)
            part = np.clip(part + self.dirt[self.n % 7][:part.shape[0], :part.shape[1]], 0, 255).astype(np.uint8)
            f[y, x] = cv2.imdecode(cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)
        return f


def play(g, rate=30.0, seconds=300.0, spoil=None):
    m = Meditate(g.t)
    while not m.done and g.t < seconds:
        f = g.picture()
        p = m.update(f if spoil is None else spoil(f, g.t), g.t)
        g.send(p)
        assert not (p.press and p.press != "Y")
        g.go(1 / rate)
    assert m.done, "it never ends"
    p = m.update(g.picture(), g.t)
    assert p == signs.Pads()
    return m


# ------------------------------------------------------------------ the picture
@pytest.mark.parametrize("noise", (0, 8))
def test_how_full_a_ring_is(noise):
    for pink in (False, True):
        for share in (0.0, 0.3, 0.6, 1.0):
            f = GROUND.copy()
            draw_ring(f, HOME[0], share, pink)
            put(f, "LT", *HOME[0])
            f = np.clip(f + np.random.default_rng(1).normal(0, noise, f.shape), 0, 255).astype(np.uint8)
            light, dark_pink = ring(f, HOME[0])
            assert (dark_pink if pink else light) == pytest.approx(share, abs=0.06)
            assert (light if pink else dark_pink) < 0.05


def test_only_its_own_prompt_counts():
    def shown(button, text):
        f = GROUND.copy()
        put(f, button, 470, 500)
        words(f, text, 486, 506)
        return meditate.prompt(signs.fit(f))
    assert shown("Y", "MEDITATE")
    assert not any(shown(b, t) for b, t in (("Y", "MEDICATE NOW"), ("Y", "MEET UP"), ("Y", "ENTER"), ("X", "MEDITATE"), ("A", "MEDITATE"), ("Y", "")))


@pytest.mark.parametrize("letter", ("", "L"))
def test_where_a_dot_is(letter):
    for at in ((389, 290), (420.5, 260.0), (330, 340)):
        f = GROUND.copy()
        draw_dot(f, at, letter)
        got = dot(f, 0, (at[0] + 8, at[1] - 8))
        assert math.dist(got, at) < 1.5
        assert dot(f, 1, None) is None  # it belongs to the other stick
    assert dot(GROUND, 0, None) is None


@pytest.mark.parametrize("push", (60, 130, 280))
@pytest.mark.parametrize("rate", (24, 60))
def test_a_dot_is_held_against_the_drift(push, rate):
    h, at, wind, late, off = Hold(0), np.array(HOME[0], float), np.array((25.0, -18.0)), [(0.0, 0.0)] * round(0.15 * rate), []
    for i in range(20 * rate):
        late.append(h.update(tuple(at), i / rate))
        x, y = late.pop(0)
        at += (wind + push * np.array((x, -y))) / rate
        off.append(math.dist(at, HOME[0]))
    assert max(off) < 60 and max(off[10 * rate:]) < 4


# ------------------------------------------------------------------ from the prompt to the end
@pytest.mark.parametrize("rate, g", ((24, Mat(1)), (30, Mat(2, letter="LR", ignores=1, length=66.0)), (60, Mat(3, push=250, late=0.18, length=66.0)),
                                     (30, Mat(4, push=75, drift=22, noise=9, length=66.0))),
                         ids=("24, all 3.5 minutes", "30, first press ignored", "60, quick sticks", "30, slow sticks, more noise"))
def test_a_whole_meditation(rate, g):
    m = play(g, rate)
    assert m.ok, m.why
    assert not g.wrong and g.breaths >= (5 if g.length < 100 else 12) and m.breaths == g.breaths
    assert {p[0] for p in g.presses} == {"Y"} and len(g.presses) == 1 + g.ignores
    assert np.mean(g.away) < 14


def test_without_the_prompt_nothing_is_pressed():
    m, g = Meditate(0.0), GROUND
    for i in range(200):
        assert m.update(g, i / 30) == signs.Pads()
    assert m.done and not m.ok and "nothing was pressed" in m.why


def test_when_it_does_not_begin():
    m = play(g := Mat(ignores=99))
    assert not m.ok and "still there" in m.why and len(g.presses) == meditate.PRESSES


def test_one_that_is_broken_off_is_no_success():
    m = play(Mat(length=20.0))
    assert not m.ok and "too short" in m.why


def test_one_that_never_ends_is_ended(monkeypatch):
    monkeypatch.setattr(meditate, "MAX_S", 20.0)
    m = play(Mat(ends=False), rate=12)
    assert not m.ok and "not over after" in m.why


def test_it_lets_go_when_the_picture_stands_still():
    g = Mat()
    m = Meditate(0.0)
    while not (m._pull is not None and m._out.lt == 1.0):
        g.send(m.update(g.picture(), g.t))
        g.go(1 / 30)
    still = g.picture()
    assert m.update(still, g.t + 0.1, fresh=False).lt == 1.0
    assert m.update(still, g.t + 0.6, fresh=False) == signs.Pads()


def test_it_goes_on_after_a_gap_while_breathing_out():
    g = Mat()
    m = Meditate(0.0)
    while not (m._phase == "out" and m._out.lt == 1.0):
        g.send(m.update(g.picture(), g.t))
        g.go(1 / 30)
    still = g.picture()
    assert m.update(still, g.t + 0.6, fresh=False) == signs.Pads()
    assert 0.0 < m.update(still, g.t + 0.7).lt < 1.0  # from the start again, not all at once


def test_bad_pictures_in_between_do_no_harm():
    g, dark = Mat(5, length=66.0), np.zeros((576, 1024, 3), np.uint8)
    m = play(g, spoil=lambda f, t: dark if t % 1.7 < 0.1 and t > 12 else f)
    assert m.ok and not g.wrong, (m.why, g.wrong)


def test_bright_scenery_is_neither_rings_nor_dots():
    bright = cv2.resize(scenery(seed=4, light=1.0), (1024, 576), interpolation=cv2.INTER_AREA)
    assert max(max(ring(bright, at)) for at in HOME) < 0.9
    m = Meditate(0.0)
    m._start(0.0)
    assert all(m.update(bright, i / 10) == signs.Pads() for i in range(60))
