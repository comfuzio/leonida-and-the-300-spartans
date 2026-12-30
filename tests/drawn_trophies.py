"""Draws a trophy list as the PS5 shows it (places measured on real pictures, all names and art invented), and compares
what trophy_list reads with what was drawn. ``python tests/drawn_trophies.py`` measures many random lists."""

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trophy_list import read  # noqa: E402

NAMES = ("Early Bird", "Seven Bridges", "Night Shift", "Low Tide", "Old Friends", "Paper Boat", "Open Road",
         "Good Neighbour", "First Light", "Lost and Found", "Three Wishes", "Salt and Sand", "Long Way Home",
         "Double Trouble", "Quiet Waters", "Tall Tales", "Market Day", "Round Trip", "Warm Welcome", "Final Whistle")
HIDDEN = "Hidden trophy"


@dataclass
class Drawn:
    name: str
    earned: bool = False
    percent: int | None = None
    hidden: bool = False


@dataclass
class Page:
    rows: tuple[Drawn, ...]
    size: tuple[int, int] = (1280, 720)
    top: float = 223  # of the first name, in a picture 1024 wide
    weight: int = 650
    font: str = "opencv"
    selected: int = 2
    rarity: str = "0.1%"
    quality: int = 90  # JPEG
    soft: float = 0.0
    seed: int = 0
    dates: tuple[int, ...] = field(default=())  # rows whose date is wrong: there without a picture, or missing


def picture(p: Page) -> np.ndarray:
    """Drawn twice as large, then made smaller: soft edges like in a real picture."""
    w, h = p.size
    k = 2 * w / 1024
    im = np.zeros((h * 2, w * 2, 3), np.uint8)
    im[:] = (32, 22, 22)
    rng = np.random.default_rng(p.seed)

    def box(x0, y0, x1, y1, colour, thick=-1):
        cv2.rectangle(im, (round(x0 * k), round(y0 * k)), (round(x1 * k), round(y1 * k)), colour, thick, cv2.LINE_AA)

    def text(x, top, words, cap, grey, weight, right=False):
        """``top`` and ``cap``: of a capital letter."""
        size = max(6, round(cap * k / 0.72))
        if p.font == "pillow":
            page = Image.fromarray(im)
            d = ImageDraw.Draw(page)
            f = ImageFont.load_default(size)
            x = x - d.textlength(words, font=f) / k if right else x
            a, b = d.textbbox((0, 0), "H", font=f)[1::2]
            thick, x = round(size / 60) if weight > 500 else 0, x * k
            for c in words:  # bold is the same letter with a rim: it needs that much more room
                d.text((x, top * k - a), c, fill=(grey,) * 3, font=f, stroke_width=thick)
                x += d.textlength(c, font=f) + 2 * thick
            assert b > a
            im[:] = np.array(page)
            return
        face = cv2.FontFace("sans")
        if right:
            x -= cv2.getTextSize((0, 0), words, (0, 0), face, size, weight)[2] / k
        cv2.putText(im, words, (round(x * k), round((top + cap) * k)), (grey,) * 3, face, size, weight)

    def cup(x, y, s):
        pts = [(0, 0), (1, 0), (.8, .5), (.58, .62), (.62, .95), (.38, .95), (.42, .62), (.2, .5)]
        cv2.fillPoly(im, [np.int32([((x + a * s) * k, (y + b * s) * k) for a, b in pts])], (250,) * 3, cv2.LINE_AA)
        box(x + .72 * s, y + .75 * s, x + 1.15 * s, y + 1.15 * s, (250,) * 3)

    for i, r in enumerate(p.rows):
        y = p.top + i * 101.6
        box(95, y - 18, 929, y + 70, (38, 34, 30) if i != p.selected else (64, 56, 44))
        if i == p.selected:
            box(93, y - 20, 931, y + 72, (140, 130, 120), max(1, round(k)))
        if r.earned:
            box(112, y - 4, 174, y + 58, tuple(int(c) for c in rng.integers(40, 160, 3)))
            for _ in range(45):
                x0, y0 = rng.integers(113, 160), y + rng.integers(-3, 45)
                box(x0, y0, x0 + rng.integers(3, 13), y0 + rng.integers(3, 13), tuple(int(c) for c in rng.integers(0, 255, 3)))
        else:
            box(112, y - 4, 174, y + 58, (66, 55, 51))
            if r.percent is None or r.hidden:
                cup(127, y + 12, 27)
            else:
                cup(115, y + 17, 16)
                text(171.5, y + 21, f"{r.percent}%", 10 if p.font == "opencv" else 11.5, 250, 550, right=True)
        text(191, y, r.name, 11.5, 250, p.weight)
        if not r.hidden:
            text(211, y + 23, "Bronze", 9.5, 165, 400)
        text(207, y + 44, "Rare", 9.5, 190, 400)
        box(264, y + 43, 264.4, y + 55, (165,) * 3)
        text(270, y + 44, f"{p.rarity} of players earned", 9.5, 190, 400)
        if r.earned != (i in p.dates):
            text(582, y + 1, "27/11/2026 20:33", 8.5, 160, 400, right=True)
        box(600, y - 4, 600.4, y + 58, (90,) * 3)
        if not r.hidden:
            text(618, y + 1, "Finish something somewhere.", 9, 160, 400)
    im[:round(125 * k)] = (34, 24, 26)
    text(95, 47, "An Invented Game", 17, 240, 350)
    text(95, 104, "All trophies: 20", 9, 200, 400)
    out = cv2.resize(im, p.size, interpolation=cv2.INTER_AREA)
    if p.soft:
        out = cv2.GaussianBlur(out, (0, 0), p.soft * w / 1024)
    out = np.clip(out + rng.normal(0, 1.5, out.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p.quality])[1], cv2.IMREAD_COLOR)


def any_page(seed: int, size: tuple[int, int]) -> Page:
    r = random.Random(seed)
    rows = []
    for name in r.sample(NAMES, 4):
        kind = r.random()
        if kind < 0.3:
            rows.append(Drawn(name, earned=True))
        elif kind < 0.85:
            rows.append(Drawn(name, percent=r.randrange(100)))
        elif kind < 0.92:
            rows.append(Drawn(name))
        else:
            rows.append(Drawn(HIDDEN, hidden=True))
    return Page(tuple(rows), size, top=r.uniform(150, 235), weight=r.choice((550, 650, 750)), font=r.choice(("opencv", "pillow")),
                selected=r.randrange(4), rarity=f"{r.uniform(0, 60):.1f}%", quality=r.choice((60, 80, 95)),
                soft=r.choice((0, 0, 0.4, 0.6)), seed=seed)


def judge(p: Page, counts: dict[str, int]) -> list[str]:
    """What was read wrongly. Unknown is not wrong, only counted."""
    wrong = []
    found = read(picture(p), NAMES)
    for i, r in enumerate(p.rows):
        y = (p.top + i * 101.6) * p.size[0] / 1024
        t = next((t for t in found if abs(t.y - y) < 0.02 * p.size[0]), None)
        counts["rows"] = counts.get("rows", 0) + 1
        if t is None:
            counts["not seen"] = counts.get("not seen", 0) + 1
            continue
        if t.hidden != r.hidden:
            wrong.append(f"{r}: hidden {t.hidden}")
        if t.hidden:
            if t.name is not None:
                wrong.append(f"{r}: a hidden name")
            continue
        for what, got, right in (("earned", t.earned, r.earned), ("percent", t.percent, r.percent), ("name", t.name if t.sure else None, r.name)):
            if got is None and right is not None:
                counts[what + " unknown"] = counts.get(what + " unknown", 0) + 1
            elif got != right:
                wrong.append(f"{r}: {what} {got}")
    if len(found) > len(p.rows):
        wrong.append(f"{len(found)} rows instead of {len(p.rows)}")
    return wrong


if __name__ == "__main__":
    for size in ((1024, 576), (1280, 720), (1920, 1080)):
        counts: dict[str, int] = {}
        bad = [b for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 100) for b in judge(any_page(seed, size), counts)]
        print(size, counts, "wrong:", len(bad), bad[:6])
