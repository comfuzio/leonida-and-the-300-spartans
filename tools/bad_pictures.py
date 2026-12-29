"""Where the screen readers break: drawn pictures with a known answer, spoiled the way real ones are.

    python tools/bad_pictures.py                 # all tables, one to two minutes in two processes
    python tools/bad_pictures.py --quick         # 720p and 1080p only
    python tools/bad_pictures.py --only Compass  # one reader, with every wrong answer

Every picture is drawn at the size of the game, spoiled there and then made at most 1024 wide, as the app does it.
Cells: right / "I don't know" / wrong, in percent. "I don't know" is what a reader says when it sees nothing;
WRONG is an answer that is not true, or something seen that is not there. The black bars are the exception: the
agent brakes when it is told that they are gone, so for them a "no" is an answer too.

21:9 only exists on a PC. Nobody has seen GTA VI's HUD there. As in other games, everything is assumed to keep its
size compared with the height; half of the pictures have the minimap and the prompts in the corners of the wide
picture, the other half where they would be in a 16:9 picture in its middle. The compass is in the middle in both.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import autodrive  # noqa: E402
import scan  # noqa: E402
from capture import detect_video_rect, resize_max_width  # noqa: E402
from defence import PROMPT, _icon, police_bar, struggle_prompt  # noqa: E402
from foot import TargetTracker  # noqa: E402
from looming import Looming  # noqa: E402
from profiles import GAME_PROFILES  # noqa: E402
from vision_gps import (_DROP, CompassTracker, GpsTracker, MapSpeed, StuckDetector, destination_close,  # noqa: E402
                        destination_on_minimap)
from wheelie import WheelHeight, race_marker  # noqa: E402

GAME = GAME_PROFILES["gta_vi"]
LAYOUTS = ((GAME.minimap_roi, GAME.minimap_center), GAME.minimap_alternatives[0])
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4K": (3840, 2160),
         "720p 21:9": (1720, 720), "1080p 21:9": (2560, 1080), "1440p 21:9": (3440, 1440), "4K 21:9": (5120, 2160)}
CONDITIONS = ("clean", "washed-out", "dark", "night", "rain", "compressed")
TEAL, WHITE, BLACK, PINK, BLUE = (215, 235, 45), (250, 250, 250), (15, 15, 15), (230, 160, 230), (225, 190, 90)
FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "gta_vi_destination.png"
RIGHT, UNKNOWN, WRONG = 0, 1, 2


# ---------------------------------------------------------------- what spoils a picture
def in_the_scene(img: np.ndarray, how: str, rng: np.random.Generator) -> np.ndarray:
    """Night and rain are in the game's world: the HUD is drawn over them."""
    h, w = img.shape[:2]
    if how == "night":
        img = cv2.convertScaleAbs(img, alpha=0.14)
        for x, y in zip(rng.integers(0, w, 14), rng.integers(h // 5, 3 * h // 4, 14)):  # lamps and windows
            cv2.circle(img, (int(x), int(y)), h // 120, (150, 215, 245), -1)
    elif how == "rain":
        small = np.zeros((h // 2, w // 2), np.uint8)
        for x, y, n in zip(rng.integers(0, w // 2, 500), rng.integers(0, h // 2, 500), rng.integers(h // 80, h // 25, 500)):
            cv2.line(small, (int(x), int(y)), (int(x - n // 5), int(y + n)), int(rng.integers(40, 110)), max(1, h // 1000))
        streaks = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        img = cv2.add(cv2.convertScaleAbs(img, alpha=0.75, beta=18), cv2.merge([streaks] * 3))
    return img


def whole(img: np.ndarray, how: str) -> np.ndarray:
    """What happens to the finished picture on its way: HUD and all."""
    if how == "washed-out":  # HDR shown as if it were not: black is grey, white is grey, pale colours
        grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(img, 0.62 * 0.6, grey, 0.62 * 0.4, 45)
    if how == "dark":  # the opposite: crushed shadows, dim whites
        return cv2.LUT(img, np.uint8(np.clip(200 * (np.arange(256) / 255.0) ** 1.4, 0, 255)))
    if how == "rain":  # a stream has no bits left for the rest when everything moves
        img = cv2.GaussianBlur(img, (0, 0), 0.7 * img.shape[0] / 720)
        return jpeg(img, 40)
    return jpeg(img, 18) if how == "compressed" else img


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- drawing
@lru_cache(maxsize=1)
def _ground(w: int, h: int) -> np.ndarray:
    """A pale sky and trees, below them sunlit dry grass with plenty of specks as yellow as a route."""
    rng = np.random.default_rng(5)
    rows = np.linspace(0, 1, 27)[:, None, None]
    colour = np.float32([150, 130, 110]) * (1 - rows) + np.float32([45, 85, 95]) * rows
    light = rng.uniform(0.5, 1.4, (27, 27 * w // h, 1)) + rng.uniform(-0.08, 0.08, (27, 27 * w // h, 3))
    img = cv2.resize(np.uint8(np.clip(colour * light, 0, 215)), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.resize(rng.integers(0, 60, (270, 270 * w // h), np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    img = cv2.add(img, cv2.merge([fine] * 3))
    for x, y in zip(rng.integers(0, w, 700), rng.integers(h // 3, h, 700)):
        cv2.circle(img, (int(x), int(y)), h // 190, (30, 190, 220), -1)
    return img


class Canvas:
    """Draws in units of a picture 1024x576; in 21:9 the HUD keeps its size."""

    def __init__(self, size: tuple[int, int], how: str, seed: int, ground: np.ndarray | None = None) -> None:
        self.how = how
        w, h = size
        self.img = in_the_scene(_ground(w, h).copy() if ground is None else ground, how, np.random.default_rng(seed))
        self.k = h / 576
        wide = w / self.k - 1024
        self.mid = wide / 2
        corners = seed % 2 == 0
        self.first = seed == 0
        self.left, self.right = (0.0, wide) if corners else (self.mid, self.mid)
        self.wide = 1024 + wide

    def p(self, x: float, y: float) -> tuple[int, int]:
        return round(x * self.k * 16), round(y * self.k * 16)

    def shape(self, points, colour) -> None:
        cv2.fillPoly(self.img, [np.int32([self.p(*q) for q in points])], colour, cv2.LINE_AA, 4)

    def box(self, x0, y0, x1, y1, colour) -> None:
        a, b, c, d = (round(v * self.k) for v in (x0, y0, x1, y1))
        self.img[b:max(d, b + 1), a:max(c, a + 1)] = colour

    def disc(self, x, y, r, colour, line: float = 0) -> None:
        cv2.circle(self.img, self.p(x, y), round(r * self.k * 16), colour, max(1, round(line * self.k)) if line else -1,
                   cv2.LINE_AA, 4)

    def line(self, points, colour, width: float) -> None:
        cv2.polylines(self.img, [np.int32([self.p(*q) for q in points])], False, colour, max(1, round(width * self.k)),
                      cv2.LINE_AA, 4)

    def paste(self, pic: np.ndarray, x: float, y: float, w: float, h: float, mask: np.ndarray | None = None,
              how: int = cv2.INTER_CUBIC) -> None:
        a, b, n, m = (round(v * self.k) for v in (x, y, w, h))
        pic = cv2.resize(pic, (n, m), interpolation=how)
        part = self.img[b:b + m, a:a + n]
        if mask is None:
            part[:] = pic
        else:
            part[cv2.resize(mask.astype(np.uint8), (n, m), interpolation=cv2.INTER_AREA) > 0] = pic[0, 0]

    def drop(self, x: float, y: float) -> None:
        """The destination's mark."""
        self.paste(np.full((2, 2, 3), TEAL, np.uint8), x - 4.75, y - 5.2, 9.5, 10.4, _DROP)

    def text(self, x: float, y: float, words: str, size: float = 9, colour=WHITE) -> None:
        cv2.putText(self.img, words, (round(x * self.k), round(y * self.k)), cv2.FONT_HERSHEY_SIMPLEX,
                    size * self.k / 22, colour, max(1, round(1.4 * self.k)), cv2.LINE_AA)

    def arrow(self, x: float, y: float, deg: float, size: float = 1.0) -> None:
        self.disc(x, y, 5.6 * size, BLACK)
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        self.shape([(x + size * (a * c - b * s), y + size * (a * s + b * c))
                    for a, b in ((0, -3.4), (2.9, 3.1), (0, 1.6), (-2.9, 3.1))], WHITE)

    def done(self) -> np.ndarray:
        return resize_max_width(whole(self.img, self.how))


@lru_cache(maxsize=1)
def _town() -> np.ndarray:
    """What the minimap shows: streets paler than the blocks between them."""
    rng = np.random.default_rng(7)
    town = np.full((1200, 1200, 3), (112, 126, 116), np.uint8)
    for at in range(20, 1200, 70):
        cv2.line(town, (at, 0), (at + 90, 1200), (165, 172, 168), 9)
        cv2.line(town, (0, at), (1200, at - 60), (165, 172, 168), 9)
    for x, y in rng.integers(0, 1180, (900, 2)):
        shade = int(rng.integers(85, 150))
        cv2.rectangle(town, (int(x), int(y)), (int(x) + 14, int(y) + 9), (shade, shade + 8, shade), -1)
    return town


def minimap(c: Canvas, layout: int, map_deg: float = 0.0, way: float = 0.0, route: float | None = None,
            arrow: float = 0.0) -> tuple[float, float]:
    """The panel with the map turned by ``map_deg`` and driven over by ``way``, a ``route`` that leaves in that
    direction (degrees, 0 = up) and the arrow. Returns where the arrow is."""
    (x0, y0, x1, y1), (ax, ay) = LAYOUTS[layout]
    x0, x1, y0, y1 = c.left + x0 * 1024, c.left + x1 * 1024, y0 * 576, y1 * 576
    px, py = x0 + ax * (x1 - x0), y0 + ay * (y1 - y0)
    m = cv2.getRotationMatrix2D((600, 600 - way), map_deg, 0.9 * c.k)
    m[:, 2] += (px - x0) * c.k - 600, (py - y0) * c.k - 600 + way
    a, b, n, e = (round(v * c.k) for v in (x0, y0, x1 - x0, y1 - y0))
    c.img[b:b + e, a:a + n] = cv2.warpAffine(_town(), m, (n, e), flags=cv2.INTER_LINEAR)
    if route is not None:
        s, u = math.sin(math.radians(route)), -math.cos(math.radians(route))
        far = min([90.0] + [(lim - at) / d for at, d, lim in
                            ((px, s, x0 + 3), (px, s, x1 - 3), (py, u, y0 + 3), (py, u, y1 - 3)) if d * (lim - at) > 1e-6])
        c.line([(px + 8 * s, py + 8 * u), (px + far * s, py + far * u)], TEAL, 4.5)
    c.arrow(px, py, arrow, (1.0, 0.86)[layout])
    return px, py


def compass(c: Canvas, pin: float | None = None, bar: int | None = None) -> None:
    """The bar at the top: drawn, with the destination at ``pin`` (-1..1), or one of the ``bar``s recorded."""
    x = c.mid + 512
    if bar is not None:
        c.paste(cv2.imread(str(FIXTURE))[bar * 44:bar * 44 + 44], x - 172, 8, 344, 44)
        return
    c.box(x - 152, 18.7, x + 152, 19.7, (150, 150, 150))
    c.arrow(x, 19.6, 0)
    if pin is not None:
        c.drop(x + pin * 153.6, 33)


# ---------------------------------------------------------------- the readers
def _none() -> list[int]:
    return [0, 0, 0]


class Score:
    def __init__(self, say: str = "") -> None:
        self.cells: dict[tuple[str, str, str], list[int]] = defaultdict(_none)  # right, unknown, wrong
        self.say, self.size, self.how = say, "", ""

    def add(self, name: str, result: int, note: str = "") -> None:
        self.cells[name, self.how, self.size][result] += 1
        if self.say and self.say.lower() in name.lower() and result == WRONG:
            print(f"  wrong: {name}, {self.size}, {self.how}: {note}")

    def seen(self, name: str, got: bool, truth: bool, note: str = "") -> None:
        """A reader that only says that it sees something."""
        self.add(name, RIGHT if bool(got) == truth else WRONG if got else UNKNOWN, note or f"says {got}")

    def near(self, name: str, got: float | None, truth: float | None, room: float) -> None:
        """A reader that gives a value; None = does not know, or (``truth``) that there is nothing."""
        if got is None or truth is None:
            self.add(name, RIGHT if got is truth else UNKNOWN if got is None else WRONG, f"{got} instead of {truth}")
        else:
            self.add(name, RIGHT if abs(got - truth) <= room else WRONG, f"{got:.2f} instead of {truth:.2f}")


def _no_scene(s: Score, img: np.ndarray, but: str) -> None:
    """The readers of things that are not in this picture."""
    if but != "fight":
        s.seen("Struggle prompt", struggle_prompt(img) > PROMPT, False)
        s.seen("Police bar", police_bar(img), False)
    if but not in ("scan", "bars"):  # the prompt in the black bar is as white as the scan camera's
        f = scan.fit(img)
        s.seen("Scan: camera open", scan.camera_open(f), False)
        s.seen("Scan: BACK", scan.back_shown(f), False)
        s.seen("Scan: name", scan.name_shown(f), False)
        s.seen("Scan: marker", scan.find_ring(f) is not None, False)
    if but != "bars":
        s.seen("Black bars", autodrive.cinematic(img), False)


def driving(s: Score, size, how: str) -> None:
    def check(c: Canvas, layout: int, kind: str, off: float | None, heading: float, pin: float | None, at=None) -> None:
        img = c.done()
        gps = GpsTracker(GAME.vision()[0])
        r = gps.analyze(img, 100.0)
        s.near(f"Route, map {kind}", r.for_vehicle().error if r.found else None, off, 0.2)
        s.add("Minimap size", (RIGHT if gps.layout % len(LAYOUTS) == layout else WRONG) if gps.shown else UNKNOWN)
        if r.found:
            turn = None if r.heading is None else math.remainder(math.degrees(r.heading) - heading, 360)
            s.near(f"Arrow, map {kind}", turn, 0.0, 20)
        if at is not None:  # the agent only asks along a route
            for name, got, truth in (("Destination on minimap", destination_on_minimap(img, r), at != "edge"),
                                     ("Destination close", destination_close(img, r), at == "close")):
                s.seen(name, got and r.found, truth)
        q = CompassTracker(GAME.vision()[1]).analyze(img, 100.0)
        s.near("Compass", q.error if q.found else None, pin, 0.08)
        if c.first:
            _no_scene(s, img, "drive")

    # The map turns with the camera: the arrow points up, or nearly.
    for i, (way, arrow, pin) in enumerate(((-75, 0, -0.7), (-20, 12, 0.05), (30, -14, 0.45), (60, 8, 0.9))):
        c = Canvas(size, how, i)
        px, py = minimap(c, i // 2 % 2, 17 * i, route=way, arrow=arrow)
        compass(c, pin)
        at = ("edge", "close", "far", "edge")[i]
        x0, y0, x1, y1 = LAYOUTS[i // 2 % 2][0]
        c.drop(*{"edge": (c.left + x0 * 1024 + 6, y0 * 576 + 40), "close": (px + 22, py - 6),
                 "far": (px - 40, py - 48)}[at])
        check(c, i // 2 % 2, "turns", (way - arrow) / 90, arrow, pin, at)
    # The map stays north up: the arrow points anywhere.
    for i, (arrow, off) in enumerate(((-130, 30), (-60, -45), (85, 0), (155, -25))):
        c = Canvas(size, how, i)
        minimap(c, i // 2 % 2, route=arrow + off, arrow=arrow)
        compass(c, bar=0 if i % 2 else 2)  # the own home; the destination, recorded
        check(c, i // 2 % 2, "fixed", off / 90, arrow, None if i % 2 else -0.96)
    # No route: a house, a piece of the destination's ring. The destination stands in the picture itself.
    for i in range(2):
        c = Canvas(size, how, i)
        px, py = minimap(c, i, 40)
        c.box(px + 45, py - 8, px + 57, py + 4, TEAL)
        compass(c, bar=1)
        x = c.wide * (0.3 + 0.4 * i)
        if i:
            c.drop(x, 220)
            c.text(x - 11, 220 + 21, "58 m", 7)
        f = 0.584 * 1024  # degrees by height, so that it holds in 21:9 too
        check(c, i, "turns", None, 0, math.degrees(math.atan((x - c.wide / 2) / f)) / 83 if i else None)
    # The minimap goes away.
    gps, c = GpsTracker(GAME.vision()[0]), Canvas(size, how, 0)
    minimap(c, 0, route=0)
    gps.analyze(c.done(), 100.0)
    away = Canvas(size, how, 3).done()
    for t in (100.4, 100.5, 100.6):
        r = gps.analyze(away, t)
    s.seen("Minimap size", gps.shown, False)
    s.seen("Route, map turns", r.found, False)


def fighting(s: Score, size, how: str) -> None:
    icon = cv2.cvtColor(_icon().astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i, (bar, at) in enumerate((((68, 58, 215), (0.3, 0.35)), ((225, 96, 38), None), ((120, 120, 120), (0.6, 0.6)))):
        c = Canvas(size, how, i)
        c.box(c.mid + 360, 16.4, c.mid + 662, 21.6, bar)
        if at:
            c.paste(icon, c.wide * at[0], 576 * at[1], *icon.shape[:2])
        img = c.done()
        s.seen("Struggle prompt", struggle_prompt(img) > PROMPT, at is not None, f"{struggle_prompt(img):.2f}")
        s.seen("Police bar", police_bar(img), i < 2)
        if not i:
            _no_scene(s, img, "fight")


def scanning(s: Score, size, how: str) -> None:
    def star(c: Canvas, x: float, y: float) -> None:
        c.disc(x, y, 2.4, (2, 2, 2))
        for n in range(6):
            a = n * math.pi / 3
            c.line([(x + r * math.sin(a), y + r * math.cos(a)) for r in (2.4, 4.4)], (205, 205, 205), 1.3)

    for i, kind in enumerate(("grey", "white", "back", "name", "chosen", "other", "marker far")):
        c = Canvas(size, how, i)
        r, ring = c.right, None
        if kind in ("chosen", "other"):  # the phone
            c.box(r + 560, 300, r + 720, 576, (180, 175, 120))
            c.disc(r + 640, 385, 14, BLUE)
            a = [math.radians(d) for d in range(-45, 91, 15)]
            c.shape([(r + 640, 385)] + [(r + 640 + 14 * math.cos(v), 385 + 14 * math.sin(v)) for v in a], PINK)
            if kind == "chosen":
                c.disc(r + 640, 385, 17, WHITE, 2)
        else:
            for x in range(953, 992, 6):
                c.box(r + x, 547, r + x + 2.4, 559, (225,) * 3)
        if kind in ("grey", "white", "marker far"):
            c.box(r + 913, 518, r + 921, 532, BLUE)
            c.box(r + 921, 518, r + 930, 532, PINK)
            shade = (225,) * 3 if kind == "white" else (100,) * 3
            c.disc(r + 992, 525.5, 10, BLACK)
            c.box(r + 986, 519, r + 999, 532, shade)
            for x in range(936, 978, 6):
                c.box(r + x, 519, r + x + 2.4, 531, shade)
        if kind == "name":
            c.box(r + 782, 491, r + 1003, 529, (105,) * 3)
            for x in range(792, 900, 7):
                c.box(r + x, 504, r + x + 2.6, 516, (245,) * 3)
        if kind in ("grey", "marker far"):
            ring = (c.mid + 300, 220) if kind == "grey" else (c.mid + 760, 350)
            star(c, *ring)
        if kind == "back":  # the destination's green mark is no marker
            c.drop(c.mid + 400, 200)
        img = c.done()
        f = scan.fit(img)
        s.seen("Scan: camera open", scan.camera_open(f), kind in ("grey", "white", "marker far"))
        s.seen("Scan: ready", scan.ready(f), kind == "white")
        s.seen("Scan: BACK", scan.back_shown(f), kind not in ("chosen", "other"))
        s.seen("Scan: name", scan.name_shown(f), kind == "name")
        got = scan.find_ring(f) if ring or kind in ("back", "white") else None
        if not ring and kind not in ("back", "white"):
            pass  # not looked for on the phone and after a scan, and it is the slowest of all
        elif got is None or ring is None:
            s.seen("Scan: marker", got is not None, ring is not None, str(got))
        else:
            # In 21:9 the reader may look at the middle of the picture or squeeze all of it together.
            off = min(abs(got[0] - ring[0] + c.mid), abs(got[0] - ring[0] / c.wide * 1024))
            s.add("Scan: marker", RIGHT if math.hypot(off, got[1] - ring[1]) < 4 else WRONG, f"{got} instead of {ring}")
        chosen = scan.app_chosen(f)
        want = {"chosen": True, "other": False}.get(kind)
        s.add("Scan: app chosen", RIGHT if chosen is want else UNKNOWN if chosen is None else WRONG,
              f"{chosen} instead of {want}")
        if not i:
            _no_scene(s, img, "scan")


def cinema(s: Score, size, how: str) -> None:
    for i in range(3):
        c = Canvas(size, how, i)
        c.box(0, 0, c.wide, 32, 0)
        c.box(0, 544, c.wide, 576, 0)
        if i:
            minimap(c, 0, route=0)
        if i == 2:
            for x in range(882, 1005, 5):
                c.box(c.right + x, 549, c.right + x + 2, 560, WHITE)
        img = c.done()
        s.add("Black bars", RIGHT if autodrive.cinematic(img) else WRONG, "not seen")
        s.seen("Auto Drive prompt", autodrive.prompt_shown(img), i == 2)
        if not i:
            _no_scene(s, img, "bars")


def riding(s: Score, size, how: str) -> None:
    for i, plate in enumerate((None, 80, 104, 132)):
        c = Canvas(size, how, i, np.full((size[1], size[0], 3), 135, np.uint8))
        x, y = c.wide / 2 + 3, 340 + (plate or 0)
        if plate:
            c.box(x - 30, y - 80, x + 30, y - 30, (90, 90, 90))
            c.box(x - 13, y - 30, x + 13, y - 5, (30,) * 3)
            c.box(x - 9, y + 6, x + 9, y + 60, (25,) * 3)
            c.box(x - 13, y - 5, x + 13, y + 6, (215,) * 3)
        off = (None, -0.06, 0.0, 0.08)[i]
        if off is not None:
            m = c.wide / 2 + off * 1147
            c.box(m - 8, 80, m + 8, 96, (150, 60, 225))
        img = scan.fit(c.done())  # what Wheelie.update does
        wheel = WheelHeight()
        got = wheel(img[:, :], 5.0)[1]
        s.near("Wheelie: plate", float(wheel.y) if got else None, plate, 5)
        s.near("Wheelie: marker", race_marker(img), off, 0.02)


def walking(s: Score, size, how: str) -> None:
    def view(at: tuple[float, float] | None, seed: int) -> np.ndarray:
        c = Canvas(size, how, seed)
        if at:
            x, y = c.mid + at[0], at[1]
            c.disc(x, y, 20, (40, 200, 240))
            c.disc(x, y, 20, WHITE, 3)
            for d in (-6, 6):
                c.line([(x - 12, y + d), (x + 12, y + d)], (20, 20, 20), 3)
        c.wide_x = c.mid + (at[0] if at else 0)
        return c.done(), c.wide_x / c.wide

    first, x = view((480, 240), 0)
    t = TargetTracker(first, x, 240 / 576)
    for seed, at in enumerate(((500, 250), (530, 262)), 1):
        img, x = view(at, seed)
        r = t.update(img, seed / 24)
        s.add("Target on foot", UNKNOWN if not r.found else RIGHT if math.hypot((r.x - x) * 1024, r.y * 576 - at[1]) < 8
              else WRONG, f"{r.x:.3f} {r.y:.3f} score {r.score:.2f}")
    r = t.update(view(None, 3)[0], 3 / 24)
    s.seen("Target on foot", r.found, False, f"score {r.score:.2f}")


def windowed(s: Score, size, how: str) -> None:
    """The game inside the window of a capture program; only consoles need it, and they are 16:9."""
    if size[0] * 9 != size[1] * 16:
        return
    for i in range(2):
        c = Canvas(size, how, i)
        minimap(c, 0, route=0)
        window = np.full((1000, 1600, 3), 31, np.uint8)
        window[80:755, 200:1400] = cv2.resize(c.done(), (1200, 675), interpolation=cv2.INTER_AREA)
        cv2.putText(window, "Viewer", (60, 950), 0, 1, (230, 230, 230), 2)
        got = detect_video_rect(window)
        want = (0.125, 0.08, 0.875, 0.755)
        s.add("Picture in a window", UNKNOWN if got is None else
              RIGHT if max(abs(a - b) for a, b in zip(got, want)) < 0.012 else WRONG, str(got))


def moving(s: Score, size, how: str) -> None:
    """Needs many pictures in a row, so it is only drawn at the size the app uses anyway."""
    if size != SIZES["720p"]:
        return
    for turns in (True, False):
        kind = "turns" if turns else "fixed"
        for speed in (0.0, 12.0, 30.0):  # pixels a second at the size MapSpeed works in
            eye = MapSpeed()
            for i in range(2):
                c = Canvas(size, how, 1)
                ax, ay = minimap(c, 0, 5 * i * turns, 0.31 * i * speed, 0, 0 if turns else 70)
                x0, y0, x1, y1 = (round(v) for v in np.multiply(LAYOUTS[0][0], (1024, 576, 1024, 576)))
                got = eye.update(0.31 * i, c.done(), (x0, y0, x1, y1), (round(ax), round(ay)))
            s.near(f"Map speed, map {kind}", got, speed * 0.9, 2.0 + 0.2 * speed)
        real = time.monotonic
        for speed in (0.0, 10.0):
            stuck, says, now = StuckDetector(), False, [0.0]
            time.monotonic = lambda: now[0]
            try:
                for i in range(34):
                    now[0] = 0.12 * i
                    c = Canvas(size, how, i, np.roll(_ground(*size), 9 * i, 1))
                    ax, ay = minimap(c, 0, 4 * math.sin(3 * now[0]) * turns, speed * now[0], 0, 0 if turns else 70)
                    says = stuck.update(c.done(), True, (x0, y0, x1, y1), (round(ax), round(ay))) or says
            finally:
                time.monotonic = real
            s.seen(f"Stuck, map {kind}", says, speed == 0.0)
    texture = cv2.resize(np.random.default_rng(3).integers(40, 215, (25, 25, 3), np.uint8), (300, 300),
                         interpolation=cv2.INTER_CUBIC)
    for closing in (True, False):
        eye, rate = Looming(), 0.0
        for i in range(7):
            c = Canvas(size, how, i)
            z = 24.0 - 1.5 * i * closing  # metres
            half, high = 1.3 * 1054 / z, 3.2 * 1054 / z
            low = 0.43 * 576 + 1.45 * 1054 / z
            c.paste(texture, 512 - half, max(40, low - high), 2 * half, min(high, low - 40))
            rate = eye.see(c.done(), 0.5, 0.53, 0.125 * i)
        s.add("Something comes closer", (RIGHT if 0.4 < rate < 1.4 else UNKNOWN if rate < 0.4 else WRONG) if closing
              else RIGHT if rate < 0.4 else WRONG, f"{rate:.2f}")


TESTS = (driving, fighting, scanning, cinema, riding, walking, windowed, moving)


def run(sizes=tuple(SIZES), conditions=CONDITIONS, tests=TESTS, say: str = "") -> Score:
    s = Score(say)
    for s.size in sizes:
        for s.how in conditions:
            for test in tests:
                test(s, SIZES[s.size], s.how)
    return s


def _part(job: tuple[str, str]) -> dict:
    return dict(run((job[0],), (job[1],)).cells)


def run_all(sizes) -> Score:
    """The same as ``run`` in two processes."""
    s = Score()
    with ProcessPoolExecutor(2) as pool:
        for cells in pool.map(_part, [(size, how) for size in sizes for how in CONDITIONS]):
            for key, n in cells.items():
                s.cells[key] = [a + b for a, b in zip(s.cells[key], n)]
    return s


def markdown(s: Score, columns, column_of, only=lambda size: True) -> str:
    names = list(dict.fromkeys(name for name, *_ in s.cells))
    lines = ["| Reader | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name in names:
        row = []
        for col in columns:
            n = np.sum([v for (a, how, size), v in s.cells.items()
                        if a == name and only(size) and col == column_of(how, size)] or [[0, 0, 0]], axis=0)
            pc = [round(100 * int(v) / max(1, int(n.sum()))) for v in n]
            row.append("-" if not n.sum() else "ok" if not n[1:].any() else f"{pc[0]} / {pc[1]} / {pc[2]}"
                       if not n[2] else f"{pc[0]} / {pc[1]} / **{pc[2]}**")
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def worst(s: Score, only=lambda size: True) -> list[tuple[int, str]]:
    """Points lost by each reader: 1 for not knowing, 5 for a wrong answer, per 100 pictures."""
    total: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3, int))
    for (name, _, size), v in s.cells.items():
        if only(size):
            total[name] += v
    return sorted(((round(100 * int(v[1] + 5 * v[2]) / int(v.sum())), n) for n, v in total.items()), reverse=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="720p and 1080p only")
    ap.add_argument("--only", default="", help="say every wrong answer of the readers with this in their name")
    a = ap.parse_args()
    start = time.perf_counter()
    sizes = [n for n in SIZES if not a.quick or n.startswith(("720", "1080"))]
    s = run(sizes, say=a.only) if a.only else run_all(sizes)
    for title, only in (("16:9", lambda size: "21:9" not in size), ("21:9", lambda size: "21:9" in size)):
        print(f"\n{title}, all sizes together: right / don't know / wrong in %\n")
        print(markdown(s, CONDITIONS, lambda how, _: how, only))
        print("\nPoints lost per 100 answers (don't know 1, wrong 5):",
              ", ".join(f"{n} {p}" for p, n in worst(s, only) if p))
    print("\nBy size, all conditions together\n")
    print(markdown(s, [n for n in SIZES if any(n == size for *_, size in s.cells)], lambda _, size: size))
    print(f"\n{sum(map(sum, s.cells.values()))} answers in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
