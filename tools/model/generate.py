"""Draws pictures with HUD elements like GTA VI's, and knows where they are. Nothing is taken from the game.

    python tools/model/generate.py <new folder> --count 40        # pictures to look at, with their labels

The same number (seed) always gives the same picture. Training does not need files: train.py draws as it goes.

Measured on the real game (see defence.py and scan.py): size and look of the round buttons and of the R1 plate.
GUESSED: the shapes and places of the phone, hearts, padlocks, stars and the health bar. They only have to be
varied enough for a start; real pictures have to do the rest.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hud import KINDS, LABEL_FILE, Box, frame_path, save_labels  # noqa: E402

W, H = 1024, 576  # the size of the app's pictures (capture.MAX_WIDTH)
S = 4  # everything is drawn this much larger and then shrunk, for smooth edges
CHECK_SEED = 1_000_000_000  # training stays below this number, check.py starts here: pictures never seen before

WHITE, DARK = (245, 245, 245), (18, 18, 18)
PLAYSTATION = {"LB": "L1", "RB": "R1", "LT": "L2", "RT": "R2"}
WORDS = ("Sit", "Open", "Talk", "Enter", "Take", "Hold", "Buy", "Eat", "Rest", "Use", "Back", "Leave", "Pick up",
         "Call", "Drive", "Order", "Finish", "Start", "Look", "Search", "Scan", "Pay", "Next", "Skip")


class Ink:
    """A small see-through picture: what is drawn covers the background, the rest does not."""

    def __init__(self, w: float, h: float) -> None:
        self.w, self.h = math.ceil(w), math.ceil(h)
        self.colour = np.zeros((self.h * S, self.w * S, 3), np.uint8)
        self.cover = np.zeros((self.h * S, self.w * S), np.uint8)

    def _both(self, draw, colour, cover: float = 1.0) -> None:
        draw(self.colour, colour)
        draw(self.cover, int(255 * cover))

    def disc(self, x, y, r, colour, cover=1.0, line=0.0) -> None:
        """``line``: width of a ring; 0 fills it."""
        thick = max(1, round(line * S)) if line else -1
        self._both(lambda m, c: cv2.circle(m, (round(x * S), round(y * S)), round(r * S), c, thick), colour, cover)

    def shape(self, points, colour, cover=1.0, line=0.0) -> None:
        p = np.round(np.asarray(points, float) * S).astype(np.int32)
        if line:
            self._both(lambda m, c: cv2.polylines(m, [p], True, c, max(1, round(line * S))), colour, cover)
        else:
            self._both(lambda m, c: cv2.fillPoly(m, [p], c), colour, cover)

    def box(self, x0, y0, x1, y1, colour, cover=1.0, r=0.0, line=0.0) -> None:
        r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
        turn = np.linspace(0, math.pi / 2, 6)
        corners = [(x1 - r, y1 - r, 0), (x0 + r, y1 - r, 1), (x0 + r, y0 + r, 2), (x1 - r, y0 + r, 3)]
        self.shape([(cx + r * math.cos(a + q * math.pi / 2), cy + r * math.sin(a + q * math.pi / 2))
                    for cx, cy, q in corners for a in turn], colour, cover, line)

    def text(self, words: str, x, y, height, colour, bold=True) -> float:
        """Written around the middle height ``y``. -> width"""
        font, thick = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX, max(1, round(height * S / 9))
        scale = height * S / 22
        (w, h), _ = cv2.getTextSize(words, font, scale, thick)
        at = round(x * S), round(y * S + h / 2)
        self._both(lambda m, c: cv2.putText(m, words, at, font, scale, c, thick, cv2.LINE_AA), colour)
        return w / S

    def onto(self, frame: np.ndarray, x: int, y: int, strength: float = 1.0) -> tuple[int, int, int, int] | None:
        """Lay it over ``frame``. -> the pixels it really covers (x0, y0, x1, y1), None if there are none"""
        cover = cv2.resize(self.cover, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        # Colours are weighted by how much they cover, or the edges would turn black.
        full = self.colour.astype(np.float32) * (self.cover[..., None] / 255.0)
        ink = cv2.resize(full.astype(np.float32), (self.w, self.h), interpolation=cv2.INTER_AREA)
        fh, fw = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + self.w), min(fh, y + self.h)
        if x0 >= x1 or y0 >= y1:
            return None
        part = slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)
        a = cover[part][..., None] * strength
        frame[y0:y1, x0:x1] = np.clip(frame[y0:y1, x0:x1] * (1 - a) + ink[part] * strength, 0, 255).astype(np.uint8)
        ys, xs = np.nonzero(cover[part] > 0.25)
        if not len(ys):
            return None
        return x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1


# ----------------------------------------------------------------- elements
def _button(ink: Ink, kind: str, x, y, r, xbox: bool, rng) -> tuple[float, float, float, float]:
    """Draw the button around (x, y). -> its box inside ``ink``"""
    inverted = rng.random() < 0.3  # dark button with a light symbol
    plate, sign = (DARK, WHITE) if inverted else (WHITE, DARK)
    line = max(1.2, r * 0.22)
    if kind in PLAYSTATION:
        words = kind if xbox else PLAYSTATION[kind]
        w = r * 1.25
        ink.box(x - w, y - r * 0.85, x + w, y + r * 0.85, plate, r=r * 0.35)
        size = r * 0.95
        (tw, _), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_DUPLEX, size * S / 22, max(1, round(size * S / 9)))
        ink.text(words, x - tw / S / 2, y, size, sign)
        return x - w, y - r * 0.85, x + w, y + r * 0.85
    if kind == "DPAD":
        t = r * 0.36
        ink.shape([(x - t, y - r), (x + t, y - r), (x + t, y - t), (x + r, y - t), (x + r, y + t), (x + t, y + t),
                   (x + t, y + r), (x - t, y + r), (x - t, y + t), (x - r, y + t), (x - r, y - t), (x - t, y - t)], plate)
        way = rng.integers(0, 5)
        if way < 4:  # one direction is marked
            dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[way]
            ink.disc(x + dx * r * 0.65, y + dy * r * 0.65, r * 0.22, (60, 60, 230) if rng.random() < 0.3 else sign)
        return x - r, y - r, x + r, y + r
    if xbox:
        colour = {"A": (70, 190, 90), "B": (60, 60, 220), "X": (220, 130, 40), "Y": (40, 190, 235)}[kind]
        if rng.random() < 0.6:
            plate, sign = (colour, WHITE) if rng.random() < 0.5 else (DARK, colour)
        ink.disc(x, y, r, plate)
        size = r * 1.15
        (tw, _), _ = cv2.getTextSize(kind, cv2.FONT_HERSHEY_DUPLEX, size * S / 22, max(1, round(size * S / 9)))
        ink.text(kind, x - tw / S / 2, y, size, sign)
        return x - r, y - r, x + r, y + r
    ink.disc(x, y, r, plate)
    if inverted and rng.random() < 0.4:  # the pad's own colours
        sign = {"A": (225, 170, 120), "B": (90, 90, 235), "X": (200, 130, 225), "Y": (150, 200, 70)}[kind]
    q = r * 0.5
    if kind == "A":
        for d in (1, -1):
            a, b = np.array((x - q, y - q * d)), np.array((x + q, y + q * d))
            side = np.array((-(b - a)[1], (b - a)[0])) / np.linalg.norm(b - a) * line / 2
            ink.shape([a - side, a + side, b + side, b - side], sign)
    elif kind == "B":
        ink.disc(x, y, q, sign, line=line)
    elif kind == "X":
        ink.box(x - q, y - q, x + q, y + q, sign, line=line)
    else:
        ink.shape([(x, y - q * 1.15), (x + q * 1.1, y + q * 0.75), (x - q * 1.1, y + q * 0.75)], sign, line=line)
    return x - r, y - r, x + r, y + r


BUTTONS = ("A", "B", "X", "Y", "LB", "RB", "LT", "RT", "DPAD")
HALO = 2  # free pixels round a button for the ring or the soft edge


def button(rng, kind: str, xbox: bool, r: float):
    m = r * 1.7 + HALO
    ink = Ink(2 * m, 2 * m)
    ringed = rng.random() < 0.3 and kind in "ABXY"  # "press quickly" has a grey ring round it
    if ringed:
        ink.disc(m, m, r * 1.45, (180, 180, 180), line=r * 0.25)
    b = _button(ink, kind, m, m, r, xbox, rng)
    if ringed:
        b = (m - r * 1.57, m - r * 1.57, m + r * 1.57, m + r * 1.57)
    return ink, [(kind, b)]


def prompt(rng, kind: str, xbox: bool, r: float):
    """A button and words beside it, sometimes on a dark plate."""
    words = " ".join(rng.choice(WORDS, rng.integers(1, 4)))
    if rng.random() < 0.3:
        words = words.upper()
    size, bold, gap = r * rng.uniform(0.8, 1.25), rng.random() < 0.6, r * rng.uniform(0.4, 0.9)
    font = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
    tw = cv2.getTextSize(words, font, size * S / 22, max(1, round(size * S / 9)))[0][0] / S
    pad = r * 0.6
    w, h = tw + gap + 2.5 * r + 2 * pad, 2 * r + 2 * pad
    ink = Ink(w + 2, h + 2)
    on_plate = rng.random() < 0.5
    if on_plate:
        ink.box(0, 0, w, h, DARK if rng.random() < 0.8 else (90, 80, 70), rng.uniform(0.4, 0.9), r=rng.uniform(0, r))
    left = rng.random() < 0.6  # the button comes first, or last
    bx = pad + 1.25 * r if left else w - pad - 1.25 * r
    b = _button(ink, kind, bx, h / 2, r, xbox, rng)
    tx = pad + 2.5 * r + gap if left else pad
    ink.text(words, tx, h / 2, size, WHITE, bold)
    tight = (0, 0, w, h) if on_plate else (min(tx, b[0]), b[1], max(tx + tw, b[2]), b[3])
    return ink, [("prompt", tight), (kind, b)]


def heart(rng, r: float):
    t = np.linspace(0, 2 * math.pi, 40)
    px, py = 16 * np.sin(t) ** 3, -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    points = np.stack([px, py], 1) / 16 * r + r + 1
    ink = Ink(2 * r + 2, 2 * r + 2)
    colour = (WHITE, (70, 60, 230), (120, 90, 240), (90, 200, 90))[rng.integers(0, 4)]
    line = max(1.0, r * 0.2) if rng.random() < 0.25 else 0.0
    ink.shape(points, colour, line=line)
    return ink, [("heart", (*points.min(0), *points.max(0)))]


def padlock(rng, r: float):
    ink = Ink(2 * r + 2, 2 * r + 2)
    colour, m = (WHITE, (200, 200, 200), (60, 60, 220), (60, 200, 240))[rng.integers(0, 4)], r + 1
    w, top = r * rng.uniform(0.62, 0.8), m - r * rng.uniform(0.0, 0.15)
    q, line = w * 0.62, r * 0.24
    arch = [(m + q * math.cos(a), top - r * 0.35 + q * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 14)]
    inner = [(m + (q - line) * math.cos(a), top - r * 0.35 + (q - line) * math.sin(a))
             for a in np.linspace(2 * math.pi, math.pi, 14)]
    ink.shape([(m - q, top + 1), *arch, (m + q, top + 1), (m + q - line, top + 1), *inner, (m - q + line, top + 1)], colour)
    ink.box(m - w, top, m + w, m + r * 0.9, colour, r=r * 0.15)
    if rng.random() < 0.7:
        ink.disc(m, (top + m + r * 0.9) / 2, r * 0.17, DARK)
    return ink, [("padlock", (m - w, top - r * 0.35 - q, m + w, m + r * 0.9))]


def _star(x, y, r):
    return [(x + (r if i % 2 == 0 else r * 0.42) * math.sin(i * math.pi / 5),
             y - (r if i % 2 == 0 else r * 0.42) * math.cos(i * math.pi / 5)) for i in range(10)]


def stars(rng, r: float):
    """A row of wanted stars. Only the lit ones are labelled."""
    n, step = int(rng.integers(3, 7)), r * rng.uniform(2.05, 2.7)
    lit, from_right = int(rng.integers(0, n + 1)), rng.random() < 0.5
    ink = Ink(step * (n - 1) + 2 * r + 4, 2 * r + 4)
    colour = (WHITE, (90, 220, 250), (60, 60, 235), (240, 140, 60))[rng.integers(0, 4)]
    empty_ring, labels = rng.random() < 0.5, []
    for i in range(n):
        x, y = r + 2 + i * step, r + 2
        if (n - 1 - i if from_right else i) < lit:
            ink.shape(_star(x, y, r), colour)
            labels.append(("star", (x - 0.951 * r, y - r, x + 0.951 * r, y + 0.81 * r)))
        elif empty_ring:
            ink.shape(_star(x, y, r * 0.9), (170, 170, 170), 0.8, line=1.0)
        else:
            ink.shape(_star(x, y, r), (45, 45, 45), 0.6)
    return ink, labels


def health(rng, r: float):
    w, h = r * rng.uniform(8, 22), max(3.0, r * rng.uniform(0.4, 1.1))
    ink = Ink(w + 2, h + 2)
    colour = ((90, 200, 90), WHITE, (70, 70, 230), (120, 220, 120))[rng.integers(0, 4)]
    corner = rng.uniform(0, h / 2)
    ink.box(0, 0, w, h, (40, 40, 40) if rng.random() < 0.7 else tuple(c // 3 for c in colour), rng.uniform(0.6, 0.9), corner)
    full = rng.uniform(0.05, 1.0) if rng.random() < 0.7 else 1.0
    ink.box(0, 0, max(1.5, w * full), h, colour, r=corner)
    return ink, [("health", (0, 0, w, h))]


def phone(rng, r: float):
    h = r * rng.uniform(16, 32)
    w = h * rng.uniform(0.46, 0.56)
    if rng.random() < 0.15:
        w, h = h, w  # held sideways, for photos
    ink, edge, corner = Ink(w + 2, h + 2), max(2.0, min(w, h) * 0.035), min(w, h) * 0.12
    ink.box(0, 0, w, h, (25, 25, 28) if rng.random() < 0.8 else (190, 190, 195), r=corner)
    screen = tuple(int(v) for v in rng.integers(20, 235, 3))
    ink.box(edge, edge, w - edge, h - edge, screen, r=corner * 0.8)
    cols = 4 if w < h else 7
    cell = (w - 2 * edge) / (cols + 0.5)
    top = edge + cell * rng.uniform(0.6, 1.6)
    for row in range(int((h - top - edge) / (cell * 1.25))):
        if rng.random() < 0.2:
            continue
        for col in range(cols):
            x, y = edge + cell * (col + 0.45), top + row * cell * 1.25
            ink.box(x, y, x + cell * 0.7, y + cell * 0.7, tuple(int(v) for v in rng.integers(0, 256, 3)), r=cell * 0.16)
    return ink, [("phone", (0, 0, w, h))]


# --------------------------------------------------------------- background
def background(rng) -> np.ndarray:
    """Blurred patches, fields of colour and lines: nothing recognisable, but busy."""
    img = np.empty((H, W, 3), np.float32)
    img[:] = rng.uniform(10, 200) + rng.uniform(-25, 25, 3)
    for cells, strength in ((3, 70), (9, 45), (40, rng.uniform(0, 45)), (200, rng.uniform(0, 30))):
        shape = max(2, cells * H // W), cells
        small = rng.normal(0, strength, (*shape, 1)) + rng.normal(0, strength * 0.3, (*shape, 3))  # mostly light and dark
        small = small.astype(np.float32)
        img += cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    img = cv2.convertScaleAbs(np.maximum(img, 0, out=img))
    for _ in range(rng.integers(0, 14)):  # houses, roads, signs
        x, y = rng.integers(-100, W), rng.integers(-100, H)
        size = rng.uniform(10, 260)
        points = np.array([(x, y)]) + rng.uniform(-size, size, (rng.integers(3, 6), 2))
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        if rng.random() < 0.7:
            cv2.fillConvexPoly(img, cv2.convexHull(points.astype(np.int32)), colour, cv2.LINE_AA)
        else:
            cv2.polylines(img, [points.astype(np.int32)], False, colour, int(rng.integers(1, 7)), cv2.LINE_AA)
    return img


def _shade(rng, frame, x: int, y: int, w: int, h: int, always: bool) -> None:
    """Darken a bright spot, as games do to keep their symbols readable. White on white teaches nothing."""
    m = 8
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    part = frame[y0:y1, x0:x1]
    if not part.size or not always and part.mean() < 130:
        return
    dark = np.zeros((y1 - y0 + 2 * m, x1 - x0 + 2 * m), np.float32)
    dark[2 * m:-2 * m, 2 * m:-2 * m] = rng.uniform(0.5, 0.75)
    dark = cv2.GaussianBlur(dark, (0, 0), 3)[m:-m, m:-m]
    frame[y0:y1, x0:x1] = (part * (1 - dark[..., None])).astype(np.uint8)


def _lookalikes(rng, frame) -> None:
    """Things that must not be reported: words without a button, lamps, windows, plates, the minimap."""
    for _ in range(rng.integers(0, 7)):
        x, y, r = int(rng.integers(0, W - 30)), int(rng.integers(0, H - 30)), rng.uniform(4, 16)
        colour = WHITE if rng.random() < 0.4 else tuple(int(v) for v in rng.integers(0, 256, 3))
        what = rng.integers(0, 6)
        if what == 0:
            ink = Ink(r * 22, r * 2)
            ink.text(" ".join(rng.choice(WORDS, rng.integers(1, 5))), 1, r, r * 0.9, colour)
        elif what == 1:
            ink = Ink(2 * r + 2, 2 * r + 2)
            ink.disc(r + 1, r + 1, r, colour, line=0 if rng.random() < 0.6 else r * 0.25)
        elif what == 2:
            ink = Ink(3 * r, 2 * r)
            ink.box(0, 0, 3 * r, 2 * r, colour, r=rng.uniform(0, r))
        elif what == 3:  # lit windows
            ink = Ink(r * 9, r * 9)
            for i in range(4):
                for j in range(4):
                    if rng.random() < 0.7:
                        ink.box(i * r * 2.2, j * r * 2.2, i * r * 2.2 + r, j * r * 2.2 + r * 1.4, colour)
        elif what == 4:  # a map icon: a disc with something on it
            ink = Ink(2 * r + 2, 2 * r + 2)
            ink.disc(r + 1, r + 1, r, colour)
            ink.shape(np.array((r + 1, r + 1)) + rng.uniform(-r * 0.6, r * 0.6, (4, 2)), DARK)
        else:
            ink = Ink(2 * r + 2, 2 * r + 2)
            ink.shape(np.array((r + 1, r + 1)) + rng.uniform(-r, r, (int(rng.integers(3, 8)), 2)), colour)
        if rng.random() < 0.4:  # so that a dark spot alone says nothing
            _shade(rng, frame, x, y, ink.w, ink.h, True)
        ink.onto(frame, x, y, rng.uniform(0.6, 1))
    if rng.random() < 0.6:  # the minimap: bottom left, streets and an arrow
        x0, y0 = int(0.017 * W), int(0.76 * H)
        x1, y1 = int(0.234 * W), int(0.97 * H)
        panel = np.full((y1 - y0, x1 - x0, 3), tuple(int(v) for v in rng.integers(40, 130, 3)), np.uint8)
        for _ in range(9):
            p = rng.integers(0, 230, 4)
            cv2.line(panel, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (150, 150, 150), int(rng.integers(2, 7)))
        cv2.circle(panel, (panel.shape[1] // 2, panel.shape[0] * 3 // 4), 6, DARK, -1)
        cv2.circle(panel, (panel.shape[1] // 2, panel.shape[0] * 3 // 4), 2, WHITE, -1)
        frame[y0:y1, x0:x1] = panel


def wear(rng, frame: np.ndarray) -> np.ndarray:
    """What happens on the way to the app: other brightness, less detail, blur, noise and compression.
    Also used on real pictures while training, so nothing in here moves or mirrors anything."""
    curve = np.linspace(0, 1, 256) ** rng.uniform(0.75, 1.35) * 255 * rng.uniform(0.6, 1.2) + rng.uniform(-10, 18)
    tinted = curve[:, None] * rng.uniform(0.92, 1.08, 3)
    img = cv2.LUT(frame, np.clip(tinted, 0, 255).astype(np.uint8)[None])
    h, w = img.shape[:2]
    if rng.random() < 0.4:  # a weak stream
        f = rng.uniform(0.62, 1)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h),
                         interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.4:
        noise = rng.standard_normal((h, w), np.float32) * rng.uniform(1, 7)
        img = cv2.add(img, cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


# ----------------------------------------------------------- whole pictures
def element(rng, what: str, xbox: bool, r: float):
    """-> (Ink, labels inside it). ``what`` is one of KINDS."""
    if what in BUTTONS:
        return button(rng, what, xbox, r)
    if what == "prompt":
        return prompt(rng, str(rng.choice(BUTTONS)), xbox, r)
    return {"heart": heart, "padlock": padlock, "star": stars, "health": health, "phone": phone}[what](rng, r)


def picture(seed: int, worn: bool = True) -> tuple[np.ndarray, list[Box]]:
    """-> (BGR picture, its labels). ``worn=False``: without blur, noise and compression."""
    rng = np.random.default_rng(seed)
    frame = background(rng)
    _lookalikes(rng, frame)
    labels: list[Box] = []
    taken: list[tuple[float, float, float, float]] = []
    xbox = rng.random() < 0.3
    chances = np.array([5 if k == "prompt" else 2 if k in ("phone", "health", "star") else 2.5 if k in ("heart", "padlock")
                        else 1 for k in KINDS], float)
    count = 0 if rng.random() < 0.08 else int(rng.integers(1, 8))  # some pictures show nothing
    for _ in range(count):
        what = KINDS[rng.choice(len(KINDS), p=chances / chances.sum())]
        ink, inside = element(rng, what, xbox, rng.uniform(7.5, 15))
        if ink.w >= W or ink.h >= H:
            continue
        for _ in range(12):  # find a free place
            x, y = int(rng.integers(0, W - ink.w)), int(rng.integers(0, H - ink.h))
            area = (x - 3, y - 3, x + ink.w + 3, y + ink.h + 3)
            if all(area[2] <= t[0] or area[0] >= t[2] or area[3] <= t[1] or area[1] >= t[3] for t in taken):
                break
        else:
            continue
        taken.append(area)
        _shade(rng, frame, x, y, ink.w, ink.h, rng.random() < 0.2)
        ink.onto(frame, x, y, rng.uniform(0.8, 1))
        for kind, (x0, y0, x1, y1) in inside:
            labels.append(Box(kind, 1.0, max(0.0, (x + x0) / W), max(0.0, (y + y0) / H),
                              min(1.0, (x + x1) / W), min(1.0, (y + y1) / H)))
    return (wear(rng, frame) if worn else frame), labels


def write(folder: Path, count: int, first: int = 0) -> None:
    """A folder like a recording's: frames/ and hud.json."""
    folder = Path(folder)
    if any((folder / name).exists() for name in (LABEL_FILE, "meta.json", "samples.jsonl")):
        raise SystemExit(f"{folder} already holds a recording or labels: choose a new folder")
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    labels = {}
    for i in range(count):
        frame, labels[i + 1] = picture(first + i)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        frame_path(folder, i + 1).write_bytes(jpeg.tobytes())
    save_labels(folder, labels)
    (folder / "meta.json").write_text(json.dumps({"created": "drawn by tools/model/generate.py", "first": first}),
                                      encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw practice pictures with labels")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--first", type=int, default=0, help="number (seed) of the first picture")
    a = ap.parse_args(argv)
    write(a.folder, a.count, a.first)
    print(f"{a.count} pictures in {a.folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
