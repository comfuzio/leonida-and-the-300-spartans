"""What the own car's camera shows: GTA VI's minimap and compass bar as pixels, other cars as boxes."""

from __future__ import annotations

import math

import cv2
import numpy as np

from profiles import GAME_PROFILES
from traffic import FOCAL, METRES, OWN_FRONT_M, OWN_M, Box
from vision_gps import _DROP
from world import LENGTH, OwnCar, Route

GAME = GAME_PROFILES["gta_vi"]
W, H = 1024, 576
TEAL = (215, 235, 45)
OWN = Box("car", 0.9, 0.36, 0.55, 0.64, 0.88)  # the own car, as recorded
_TILE = 512  # metres until the ground on the minimap repeats itself


class Picture:
    def __init__(self, rng: np.random.Generator, dark: bool = False) -> None:
        self.frame = np.full((H, W, 3), 25 if dark else 70, np.uint8)
        x0, y0, x1, y1 = GAME.minimap_roi
        self.box = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
        self.arrow = (GAME.minimap_center[0] * (self.box[2] - self.box[0]), GAME.minimap_center[1] * (self.box[3] - self.box[1]))
        blocks = cv2.resize(rng.integers(60, 130, (_TILE // 8, _TILE // 8), np.uint8), (_TILE, _TILE),
                            interpolation=cv2.INTER_NEAREST)
        self.ground = cv2.cvtColor(blocks, cv2.COLOR_GRAY2BGR)
        k = round(0.018 * H)
        self.drop = cv2.resize(_DROP.astype(np.uint8), (round(0.0165 * H), k), interpolation=cv2.INTER_AREA) > 0

    def draw(self, car: OwnCar, route: Route, near: int) -> np.ndarray:
        """The picture for this moment. The same array every time: whoever keeps it must copy it."""
        (x0, y0, x1, y1), (cx, cy) = self.box, self.arrow
        c, s = math.cos(car.way), math.sin(car.way)
        # From metres to the tilted minimap: 2.2 pixels per metre at the arrow, fewer further ahead.
        see = np.array([[2.2, cx * 0.012, cx], [0.0, -2.2 * 0.65 + cy * 0.012, cy], [0.0, 0.012, 1.0]])
        turn = np.array([[c, -s, -c * car.x + s * car.y], [s, c, -s * car.x - c * car.y], [0.0, 0.0, 1.0]])
        shift = np.array([[1.0, 0.0, car.x - car.x % _TILE], [0.0, 1.0, car.y - car.y % _TILE], [0.0, 0.0, 1.0]])
        size = (x1 - x0, y1 - y0)
        panel = cv2.warpPerspective(self.ground, see @ turn @ shift, size, flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_WRAP)
        d = route.points[near + 4:near + 110] - (car.x, car.y)  # the line starts a little ahead
        side, ahead = d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c
        far = ahead > -25
        k = 2.2 / (1 + np.clip(ahead, -25, None) * 0.012)
        line = np.stack([cx + side * k, cy - ahead * k * 0.65], 1)[far]
        if len(line) > 1:
            cv2.polylines(panel, [np.int32(np.rint(line * 8))], False, TEAL, 9, cv2.LINE_AA, 3)
        middle = round(cx), round(cy)
        cv2.circle(panel, middle, 6, (15, 15, 15), -1)
        cv2.fillPoly(panel, [np.int32([(middle[0], middle[1] - 4), (middle[0] + 3, middle[1] + 3),
                                       (middle[0] - 3, middle[1] + 3)])], (255, 255, 255))
        self.frame[y0:y1, x0:x1] = panel
        self._compass(car, route)
        return self.frame

    def _compass(self, car: OwnCar, route: Route) -> None:
        self.frame[8:52, 330:694] = self.frame[300, 512]
        mid = W // 2, round(0.034 * H)
        cv2.circle(self.frame, mid, 6, (15, 15, 15), -1)
        cv2.circle(self.frame, mid, 2, (255, 255, 255), -1)
        gx, gy = route.points[route.goal]
        angle = math.degrees(math.remainder(math.atan2(gx - car.x, gy - car.y) - car.way, math.tau))
        x = round(W * (0.5 + 0.15 * max(-1.0, min(1.0, angle / 83)))) - self.drop.shape[1] // 2
        y = round(0.057 * H) - self.drop.shape[0] // 2
        self.frame[y:y + self.drop.shape[0], x:x + self.drop.shape[1]][self.drop] = (215, 190, 10)


def missed(kind: str, far: float, dark: bool, rain: bool) -> float:
    """How often the car recognition does not see something ``far`` metres from the camera. Guessed, not measured: by day it
    misses one in ten, in the dark above all what is far away and people, in rain a little of everything."""
    p = 0.1
    if dark:
        p += 0.1 + 0.4 * min(1.0, far / 60) + 0.1 * (kind == "person")
    if rain:
        p += 0.15
    return min(0.85, p)


def boxes(car: OwnCar, others: list, route: Route, rng: np.random.Generator, dark: bool = False, rain: bool = False) -> list[Box]:
    """What the car recognition would answer: right on the whole, with the mistakes it makes."""
    out = [OWN]
    c, s = math.cos(car.way), math.sin(car.way)
    for o in others:
        x, y, way = o.where(route)
        side, ahead = (x - car.x) * c - (y - car.y) * s, (x - car.x) * s + (y - car.y) * c
        turned = abs(math.sin(way - car.way))
        long = 0.0 if o.kind == "person" else LENGTH / 2 * (1 - turned) + 0.95 * turned
        far = ahead + OWN_M - long  # from the camera, 7 m behind the middle of the own car
        if not 4.0 < far < 80 or rng.random() < missed(o.kind, far, dark, rain):  # missed now and then
            continue
        wide, high = METRES[o.kind]
        wide = wide if o.kind == "person" else wide * (1 - turned) + LENGTH * turned
        size = 1 + rng.normal(0, 0.03 + 0.02 * dark + 0.02 * rain)
        w, h = wide * FOCAL / far * size, high * FOCAL / far * W / H * size
        mid, low = 0.5 + side * FOCAL / far, 0.43 + 1.75 * FOCAL / far * W / H
        if mid + w / 2 > 0.02 and mid - w / 2 < 0.98:
            out.append(Box(o.kind, 0.8, max(0.0, mid - w / 2), low - h, min(1.0, mid + w / 2), min(1.0, low)))
    if rng.random() < 0.004 * (1 + 2 * dark + 2 * rain):  # something that is not there
        far = rng.uniform(5, 25) + OWN_FRONT_M
        out.append(Box("car", 0.4, 0.5 - 0.95 * FOCAL / far, 0.45, 0.5 + 0.95 * FOCAL / far, 0.43 + 1.75 * FOCAL / far * W / H))
    return out
