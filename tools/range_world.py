"""The pretended shooting range as a picture: python tools/range_world.py [--rounds 16] [--kind zombies] [--mixed] [--show out.jpg]

tools/range_hard.py tells the aiming loop where everybody stands. Here a camera takes pictures of a drawn range, and the loop knows only
what range_look.Look reads in them: figures, how far the view turned, and the points on the display. A shot counts where the drawn
figure really is. The camera, the smear while turning and the picture's compression are imitated; how strong they are is a guess.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import range_drawings as drawn  # noqa: E402
import range_hard as hard  # noqa: E402
import range_targets  # noqa: E402
from range_aim import Sharpshooter  # noqa: E402
from range_look import AIM_FOCAL, BODY, Look  # noqa: E402
from range_sim import Person, course  # noqa: E402
from range_targets import H, W  # noqa: E402

DRAW = {"aliens": drawn.alien, "zombies": drawn.zombie, "robbers": partial(drawn.robber, hands=True), "robots": drawn.robot}
HEADS = {"aliens": 20.0, "zombies": 10.0, "robbers": 8.0, "robots": 5.0}  # half a head's width in points; real medians: 20, 9, 6, 4
F = AIM_FOCAL * W
PER_DEG = 24  # points of the painted surroundings
WIDE, HIGH = 80, 24  # degrees to each side that are painted
SHUTTER = 1 / 120  # s: so long everything smears
QUALITY = 70  # of the compressed picture


@lru_cache(maxsize=64)
def stamp(kind: str, foe: bool, size: float) -> tuple[np.ndarray, np.ndarray]:
    """-> the figure on black, and how much it covers."""
    draw = DRAW[kind] if foe else drawn.police
    a = int(9 * size) + 2
    black, white = (draw(np.full((2 * a, 2 * a, 3), v, np.uint8), a, a, size).astype(np.float32) for v in (0, 255))
    return black, 1 - (white - black).mean(2) / 255


def surroundings(seed: int) -> np.ndarray:
    """Sky, a wall of boards, bales, barrels and posts."""
    r = np.random.default_rng(seed)
    h, w = 2 * HIGH * PER_DEG, 2 * WIDE * PER_DEG
    f = np.full((h, w, 3), (95, 112, 125), np.float32)
    f += cv2.resize(r.normal(0, 16, (h // 40, w // 40)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    horizon = h // 2
    for _ in range(170):  # bales, crates and barrels; none of them in a target's colours
        x, y, a, b = int(r.integers(0, w)), int(r.integers(horizon - 100, h)), int(r.integers(20, 110)), int(r.integers(15, 70))
        v = np.array([(60, 95, 120), (85, 100, 110), (110, 90, 70), (50, 60, 70)][r.integers(4)], np.float32) * r.uniform(0.7, 1.3)
        cv2.rectangle(f, (x, y), (x + a, y + b), v.tolist(), -1)
        for k in range(0, b, 9):
            cv2.line(f, (x, y + k), (x + a, y + k), (0.8 * v).tolist(), 1)
    top = horizon - 6 * PER_DEG
    f[:top] = (235, 225, 215)
    for x in range(0, w, 170):  # posts against the sky
        cv2.rectangle(f, (x + int(r.integers(0, 90)), top - int(r.integers(10, 60))), (x + 100, top), (70, 80, 90), -1)
    return np.clip(f + r.normal(0, 4, (h, w, 1)), 0, 255).astype(np.uint8)


class World:
    def __init__(self, kind: str, seed: int) -> None:
        self.kind, self.all, self.look = kind, surroundings(seed), Look(kind)
        self.grain = np.random.default_rng(seed).normal(0, 2, (H, W)).astype(np.int16)
        self.grain = cv2.merge([self.grain] * 3)
        self.took: list[float] = []  # s for reading a picture
        self.wrong: Counter = Counter()

    def _head(self, size: float) -> float:
        """Points; ``size``: half the body in degrees, as in range_hard.py."""
        return round(2 * size / BODY[self.kind][1] / math.degrees(1 / F)) / 2

    def on(self, p: Person, dx: float, dy: float) -> str | None:
        """What a shot hits that goes ``dx``, ``dy`` degrees beside the middle of the body."""
        s = self._head(p.size)
        x, y = dx * F * math.radians(1), BODY[self.kind][0] * s - dy * F * math.radians(1)  # from the head, down
        if math.hypot(x, y) < s:
            return "head"
        cover = stamp(self.kind, p.foe, s)[1]
        a = cover.shape[0] // 2
        col, row = round(a + x), round(a + y)
        return "body" if 0 <= row < 2 * a and 0 <= col < 2 * a and cover[row, col] > 0.5 else None

    def picture(self, yaw: float, pitch: float, there: list[tuple[Person, float, float]], score, left: float,
                fast: tuple[float, float] = (0.0, 0.0), bullets: int = 33) -> np.ndarray:
        u, v = np.meshgrid((np.arange(0, W + 16, 16) - W / 2) / F, (H / 2 - np.arange(0, H + 16, 16)) / F)
        c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        y, z = v * c + s, c - v * s
        mx = (np.degrees(np.arctan2(u, z)) + yaw + WIDE) * PER_DEG
        my = (HIGH - np.degrees(np.arctan2(y, np.hypot(u, z)))) * PER_DEG
        at = np.float32([[1 / 16, 0, 0], [0, 1 / 16, 0]])
        mx, my = (cv2.warpAffine(m.astype(np.float32), at, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for m in (mx, my))
        f = cv2.remap(self.all, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for p, x, y in sorted(there, key=lambda o: o[0].foe):  # friends stand behind
            az, el = math.radians(x - yaw), math.radians(y)
            d = math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)
            y1, z1 = d[1] * c - d[2] * s, d[2] * c + d[1] * s
            if z1 < 0.5:
                continue
            size = self._head(p.size)
            px, py = W / 2 + F * d[0] / z1, H / 2 - F * y1 / z1 - BODY[self.kind][0] * size
            self._lay(f, stamp(self.kind, p.foe, size), px, py)
        for length, axis in ((abs(fast[0]), 0), (abs(fast[1]), 1)):
            n = round(length * SHUTTER * F * math.radians(1))
            if n > 1:
                f = cv2.blur(f, (n, 1) if axis == 0 else (1, n))
        g = cv2.add(f, self.grain, dtype=cv2.CV_8U)
        cv2.circle(g, (W // 2, H // 2), 2, (235, 235, 235), -1)
        self._display(g, score, left)
        drawn.blocks(g, bullets, 983, 17)
        return cv2.imdecode(cv2.imencode(".jpg", g, (cv2.IMWRITE_JPEG_QUALITY, QUALITY))[1], cv2.IMREAD_COLOR)

    @staticmethod
    def _lay(f: np.ndarray, what: tuple[np.ndarray, np.ndarray], x: float, y: float) -> None:
        a = what[1].shape[0] // 2
        x0, y0 = math.floor(x) - a, math.floor(y) - a
        l, t, r, b = max(0, x0), max(0, y0), min(W, x0 + 2 * a), min(H, y0 + 2 * a)
        if l >= r or t >= b:
            return
        m = np.float32([[1, 0, x - math.floor(x)], [0, 1, y - math.floor(y)]])
        colour, cover = (cv2.warpAffine(i, m, (2 * a, 2 * a))[t - y0:b - y0, l - x0:r - x0] for i in what)
        f[t:b, l:r] = np.clip(f[t:b, l:r] * (1 - cover[..., None]) + colour, 0, 255)

    @staticmethod
    def _display(g: np.ndarray, score, left: float) -> None:
        cv2.rectangle(g, (880, 405), (W, 540), (40, 40, 40), -1)
        drawn.write(g, str(score.points), 1000, 480, 21)
        drawn.write(g, f"{int(left // 60):02}:{left % 60:06.3f}", 1000, 513, 14)
        drawn.write(g, str(score.factor), 1002, 446, 12)
        g[464:468, 893:893 + 22 * (score.row % 5 if score.factor < 5 else 5)] = (170, 90, 240)

    def glance(self, now: float, yaw: float, pitch: float, there: list[tuple[Person, float, float]], score, left: float, fast, bullets: int = 33):
        frame = self.picture(yaw, pitch, there, score, left, fast, bullets)
        t = time.perf_counter()
        got = self.look.look(frame, now)
        self.took.append(time.perf_counter() - t)
        for s in got.seen:  # is there somebody? the reader does not learn the answer
            near = min(there, key=lambda o: math.hypot(o[1] - yaw - s.x, o[2] - pitch - s.y), default=None)
            hit = near is not None and math.hypot(near[1] - yaw - s.x, near[2] - pitch - s.y) < 1.5 * near[0].size
            if s.foe:
                self.wrong["right" if hit and near[0].foe else "friend as target" if hit else "nobody there"] += 1
        self.wrong["could be seen"] += sum(p.foe and abs(x - yaw) < 18 and abs(y - pitch) < 8 for p, x, y in there)
        return got


def ranges(kind: str, number: int, mixed: bool) -> list[list[Person]]:
    """The groups, with figures as large as they are in this range."""
    size = HEADS[kind] * math.degrees(1 / F) * BODY[kind][1]
    return [[replace(p, size=size) for p in g] for g in (course(number) if mixed else hard.alien())]


def alone() -> None:
    """For a process that plays beside others: no threads of its own."""
    range_targets.WORKERS = 1
    cv2.setNumThreads(1)


def one(job: tuple) -> tuple:
    kind, seed, mixed, eyes, clock, *more = job  # more: how many bullets fit in the weapon
    groups = ranges(kind, seed, mixed)
    if kind != "robbers":  # the friends of the other ranges are not known
        groups = [g for g in ([p for p in g if p.foe] for g in groups) if g]
    d, world = hard.day(seed), World(kind, seed) if eyes else None
    r = random.Random(seed + 7)
    s = Sharpshooter(hard.known(groups, seed), stands=(d.turned + r.gauss(0, 0.2), r.gauss(0, 0.2)))
    p = hard.play(s, groups, d, seed, mixed=mixed and kind == "robbers", world=world, clock=clock, magazine=more[0] if more else 33)
    return p, world and (world.took, world.wrong), s.delay - d.delay


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--kind", choices=list(DRAW), action="append")
    ap.add_argument("--mixed", action="store_true", help="invented ranges with targets that walk and, for the robbers, officers")
    ap.add_argument("--first", type=int, default=500, help="the number of the first round")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--show", help="save one picture of each range here")
    a = ap.parse_args()
    kinds = a.kind or list(DRAW)
    if a.show:
        rows = []
        for k in kinds:
            g = ranges(k, 1, False)[1]
            rows.append(World(k, 1).picture(-6, 0, [(p, p.x, p.y) for p in g] + [(replace(g[0], foe=False), g[0].x - 5, 0)] * (k == "robbers"),
                                            hard.Score(), 55.5))
        cv2.imwrite(a.show, np.vstack(rows))
        return 0
    print(f"{'':22}{'median':>7}{'worst':>7}{'best':>7}{'gold':>6}{'misses':>8}{'friends hit':>12}   {'targets read':>12}{'wrong':>6}{'ms (median, slowest tenth)':>28}")
    with ProcessPoolExecutor(a.jobs, initializer=alone) as pool:
        for k in kinds:
            for eyes in (False, True):
                got = list(pool.map(one, [(k, a.first + i, a.mixed, eyes, hard.CLOCK) for i in range(a.rounds)]))
                v = [p.score.points for p, *_ in got]
                line = (f"{k + (', pictures' if eyes else ', told'):22}{statistics.median(v):7.0f}{min(v):7}{max(v):7}{sum(x >= hard.GOLD for x in v) / len(v):6.0%}"
                        f"{statistics.mean(p.score.misses for p, *_ in got):8.1f}{sum(p.friends_hit for p, *_ in got):12}")
                if eyes:
                    n = sum((w[1] for _, w, _ in got), Counter())
                    ms = sorted(1000 * t for _, w, _ in got for t in w[0])
                    line += f"   {n['right'] / max(1, n['could be seen']):12.0%}{n['nobody there'] + n['friend as target']:6}{ms[len(ms) // 2]:16.0f}{ms[int(0.9 * len(ms))]:12.0f}"
                print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
