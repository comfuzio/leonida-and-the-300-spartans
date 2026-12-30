"""How well are drawn targets found from noon to night? python tools/range_light.py [--pictures 60]

Compares ``range_eyes.find`` with a reader that uses fixed colour limits, chosen at noon. The pictures are drawn: figures as
range_eyes.py describes them, people in clothes, signs, a ground with patterns; then the light, the tint, noise and the
compression of the stream. So the numbers compare two readers and do not say how the game's targets are read.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from range_eyes import HEAD_R, HEAD_UP, W, Found, figure, find  # noqa: E402

H = 576
# name -> brightness, tint (blue, green, red), haze
LIGHT = {"noon": (1.0, (1.0, 1.0, 1.0), 0), "afternoon": (0.85, (0.92, 0.98, 1.05), 5), "evening": (0.6, (0.55, 0.8, 1.15), 8),
         "dusk": (0.35, (0.95, 0.75, 0.9), 6), "night": (0.17, (1.25, 0.95, 0.75), 5), "slow motion": (0.75, (1.15, 1.0, 0.7), 25)}
BOARD, RING = (45, 60, 190), (235, 238, 240)  # at noon


def scene(rng: np.random.Generator, targets: int = 3, people: int = 2) -> tuple[np.ndarray, list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """-> the picture at noon, the targets and the people (x, y, half the width)."""
    f = cv2.resize(rng.integers(70, 170, (9, 16, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    f = np.clip(f + cv2.resize(rng.normal(0, 14, (H // 6, W // 6, 3)), (W, H)), 0, 255).astype(np.uint8)
    for _ in range(14):  # crates, posts, signs
        x, y, w, h = rng.integers(0, W), rng.integers(80, H), rng.integers(8, 90), rng.integers(10, 110)
        cv2.rectangle(f, (int(x), int(y)), (int(x + w), int(y + h)), rng.integers(20, 235, 3).tolist(), -1)
    for _ in range(5):  # round signs
        c = (int(rng.integers(0, W)), int(rng.integers(60, H)))
        cv2.circle(f, c, int(rng.integers(8, 24)), rng.integers(20, 235, 3).tolist(), -1)
        cv2.circle(f, c, int(rng.integers(4, 8)), (235, 235, 235), 2)
    there: list[tuple[float, float, float]] = []

    def free(size):
        for _ in range(200):
            x, y = rng.uniform(60, W - 60), rng.uniform(110, H - 90)
            if all(math.hypot(x - a, y - b) > 2.6 * (size + s) for a, b, s in there):
                there.append((x, y, size))
                return x, y
        return None
    boards, humans = [], []
    for _ in range(targets):
        size = float(rng.uniform(14, 34))
        if (at := free(size)) is None:
            continue
        grey, mask, (cx, cy) = figure(size)
        lean = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-5, 5), 1.0)  # not exactly as range_eyes.py expects it
        lean[0] *= (narrow := rng.uniform(0.82, 1.0))  # seen a little from the side
        lean[0, 2] += (1 - narrow) * cx
        grey, mask = (cv2.warpAffine(v, lean, v.shape[::-1], borderValue=b) for v, b in ((grey, 60), (mask, 0)))
        light = np.clip((grey.astype(float) - 60) / 170, 0, 1)[..., None]
        colour = np.clip(np.array(BOARD) * rng.uniform(0.75, 1.15) + rng.normal(0, 12, 3), 0, 255)
        paint = colour * (1 - light) + np.array(RING) * light * rng.uniform(0.85, 1.0)
        dirt = cv2.resize(rng.normal(0, 7, (6, 4)), mask.shape[::-1], interpolation=cv2.INTER_CUBIC)[..., None]
        paint = np.clip(paint + dirt, 0, 255)
        a = (mask / 255.0)[..., None]
        x0, y0 = round(at[0]) - cx, round(at[1]) - cy
        part = f[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
        part[:] = np.rint(part * (1 - a) + paint * a)
        boards.append((x0 + cx, y0 + cy, size))
    for _ in range(people):
        size = float(rng.uniform(13, 30))
        if (at := free(size)) is None:
            continue
        x, y = map(round, at)
        s = size
        shirt = BOARD if rng.random() < 0.3 else rng.integers(20, 235, 3).tolist()  # some wear the targets' colour
        skin = [(90, 120, 170), (140, 175, 225), (50, 70, 105)][rng.integers(3)]
        cv2.rectangle(f, (int(x - 0.75 * s), int(y - 0.9 * s)), (int(x + 0.75 * s), int(y + 0.9 * s)), shirt, -1)
        cv2.rectangle(f, (int(x - 0.6 * s), int(y + 0.9 * s)), (int(x + 0.6 * s), int(y + 1.6 * s)), rng.integers(20, 150, 3).tolist(), -1)
        cv2.circle(f, (x, int(y - HEAD_UP * s)), max(3, int(HEAD_R * s)), skin, -1)
        cv2.ellipse(f, (x, int(y - (HEAD_UP + 0.15) * s)), (max(3, int(HEAD_R * s)), max(2, int(0.3 * s))), 0, 180, 360, (25, 30, 40), -1)
        if rng.random() < 0.5:  # a print on the shirt
            cv2.circle(f, (x, y), max(3, int(0.35 * s)), rng.integers(150, 250, 3).tolist(), -1)
        humans.append((x, y, size))
    return f, boards, humans


def lit(f: np.ndarray, light: str, rng: np.random.Generator) -> np.ndarray:
    """The same scene at another time of day, and then through the stream."""
    k, tint, haze = LIGHT[light]
    f = f.astype(np.float32) * k * np.array(tint, np.float32) + haze
    f = cv2.GaussianBlur(f, (3, 3), 0.6) + rng.normal(0, 4, f.shape)
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)


def by_colour(frame: np.ndarray) -> list[Found]:
    """The simple way: the board's colour at noon, with some room."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 130, 120), (8, 255, 255)) | cv2.inRange(hsv, (174, 130, 120), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if 20 <= w <= 84 and 1.2 < h / w < 2.6 and area > 0.5 * w * h:
            out.append(Found(x + w / 2, y + h * 0.55, w / 2, 1.0, True))
    return out


def score(reader, light: str, pictures: int, first: int = 0) -> dict:
    """-> how many targets were found, and what else was taken for one."""
    n = hits = other = person = 0
    for i in range(first, first + pictures):
        rng = np.random.default_rng(i)
        f, boards, humans = scene(rng)
        seen = [s for s in reader(lit(f, light, rng)) if s.sure]
        n += len(boards)
        for s in seen:
            if any(math.hypot(s.x - x, s.y - y) < 0.35 * size for x, y, size in boards):
                hits += 1
            elif any(math.hypot(s.x - x, s.y - y) < 1.5 * size for x, y, size in humans):
                person += 1
            else:
                other += 1
    return {"targets": n, "found": hits, "people": person, "other": other}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pictures", type=int, default=60)
    o = p.parse_args()
    jobs = [(reader, light, o.pictures) for light in LIGHT for reader in (by_colour, find)]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        got = list(pool.map(score, *zip(*jobs)))
    print(f"{'':14}{'fixed colours':>34}{'the pattern':>34}")
    print(f"{'':14}" + f"{'found':>12}{'people':>9}{'other':>13}" * 2)
    for light in LIGHT:
        line = f"{light:14}"
        for reader in (by_colour, find):
            r = got[jobs.index((reader, light, o.pictures))]
            line += f"{r['found']:>8}/{r['targets']:<3}{r['people']:>9}{r['other']:>13}"
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
