"""The simulated road: a route of curves, junctions and roundabouts, other cars and people on it, and the own car."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LANE = 3.5  # metres
WIDTH, LENGTH = 1.9, 4.5  # of a car
SIZE = {"car": (WIDTH, LENGTH), "person": (0.5, 0.5)}


def bend(parts: list[tuple[float, float]]) -> np.ndarray:
    """A point per metre from (metres, degrees turned to the right over them) pieces; starts going north."""
    x = y = way = 0.0
    out = [(x, y)]
    for length, turn in parts:
        n = max(1, round(length))
        for _ in range(n):
            way += math.radians(turn) / n
            x, y = x + math.sin(way), y + math.cos(way)
            out.append((x, y))
    return np.array(out)


def road(rng: np.random.Generator, length: float) -> tuple[np.ndarray, list[str]]:
    """A route of about this many metres, and what it consists of."""
    parts, names, total = [(40.0, 0.0)], [], 40.0
    while total < length:
        side = float(rng.choice((-1, 1)))
        name = str(rng.choice(("curve", "curve", "junction", "roundabout", "straight")))
        if name == "curve":
            new = [(rng.uniform(40, 80), side * rng.uniform(25, 70))]
        elif name == "junction":  # a radius of 8 to 11 m
            new = [(rng.uniform(13, 17), side * 90)]
        elif name == "roundabout":  # in to the right, round it to the left, out to the right
            round_ = float(rng.choice((100, 190, 280)))
            new = [(9, 50), (math.radians(round_) * 15, -round_), (9, 50)]
        else:
            new = [(60, 0)]
        new.append((rng.uniform(35, 70), 0))
        parts += new
        names.append(name)
        total += sum(n for n, _ in new)
    return bend([*parts, (130, 0)]), names  # the line goes on after the goal


class Route:
    def __init__(self, points: np.ndarray) -> None:
        self.points, self.goal = points, len(points) - 130
        step = np.diff(points, axis=0)
        self.way = np.unwrap(np.arctan2(step[:, 0], step[:, 1]))
        turn = np.abs(np.convolve(np.diff(self.way, append=self.way[-1]), np.ones(5) / 5, "same"))
        self.fast = np.minimum(20.0, np.sqrt(5.0 / np.maximum(turn, 1e-3)))  # how fast others take it
        for i in range(len(self.fast) - 2, -1, -1):  # they brake in time
            self.fast[i] = min(self.fast[i], math.sqrt(self.fast[i + 1] ** 2 + 2 * 3.0))

    def at(self, s: float, beside: float) -> tuple[float, float, float]:
        """x, y and direction, ``s`` metres along the route and ``beside`` metres to the right of it."""
        s = min(max(s, 0.0), len(self.way) - 1.001)
        i, part = int(s), s % 1
        x, y = self.points[i] * (1 - part) + self.points[i + 1] * part
        w = float(self.way[i])
        return x + beside * math.cos(w), y - beside * math.sin(w), w


@dataclass
class Other:
    """A car or a person near the route. ``plan`` says what it is going to do."""

    plan: str
    s: float
    beside: float
    speed: float
    rng: np.random.Generator
    kind: str = "car"
    age: float = 0.0
    gone: bool = False

    def __post_init__(self) -> None:
        self.cruise, self.brakes_at = self.speed, self.rng.uniform(3, 7)
        self.stands, self.leaves_at = self.rng.uniform(2, 5), self.rng.uniform(14, 20)

    def move(self, dt: float, route: Route) -> None:
        self.age += dt
        wish = min(self.cruise, float(route.fast[min(len(route.fast) - 1, max(0, int(self.s)))]))
        if self.plan == "person":
            self.beside -= 1.4 * dt
            self.gone = self.beside < -9
            return
        if self.plan in ("parked", "waits"):
            return
        if self.plan == "pavement":
            self.s += 1.4 * dt
            return
        if self.plan == "oncoming":
            self.s -= wish * dt
            self.gone = self.s < 1
            return
        hard = 3.0
        if self.plan == "brakes" and self.brakes_at < self.age < self.brakes_at + 2 + self.stands:
            wish, hard = 0.0, 7.0
        if self.plan == "cuts in" and 0.6 < self.age < self.leaves_at:
            self.beside = min(0.0, self.beside + LANE / 1.3 * dt)
        if self.age > self.leaves_at:  # it turns off to the right
            wish = min(wish, 5.0)
            if self.speed < 6.0:
                self.beside += 2.5 * dt
            self.gone = self.beside > 9
        self.speed += max(-hard * dt, min(2.5 * dt, wish - self.speed))
        self.s += self.speed * dt
        self.gone = self.gone or self.s > len(route.way) - 5

    def where(self, route: Route) -> tuple[float, float, float]:
        x, y, w = route.at(self.s, self.beside)
        return x, y, w + (math.pi if self.plan == "oncoming" else 0.0)


def others(rng: np.random.Generator, goal: float) -> list[tuple[float, str]]:
    """(metre at which it begins, plan), about every 90 m."""
    out, s = [], rng.uniform(10, 40)
    while s < goal - 40:
        out.append((s, str(rng.choice(("brakes", "turns off", "cuts in", "oncoming", "person", "parked")))))
        s += rng.uniform(60, 120)
    return out


def appear(plan: str, s: float, speed: float, rng: np.random.Generator) -> Other:
    if plan == "person":  # steps off the kerb while the car is this far away
        return Other(plan, s + rng.uniform(24, 45), 5.0, 1.4, rng, "person")
    if plan in ("waits", "pavement"):  # stands at the kerb, or walks along the road: nothing to brake for
        return Other(plan, s + rng.uniform(40, 60), rng.uniform(2.6, 4.5) * rng.choice((-1, 1)), 1.4, rng, "person")
    if plan == "parked":
        return Other(plan, s + 60, rng.uniform(3.0, 3.6), 0.0, rng)
    if plan == "oncoming":
        return Other(plan, s + 90, -LANE, rng.uniform(9, 14), rng)
    if plan == "cuts in":  # it overtakes and moves over right in front
        return Other(plan, s + rng.uniform(9, 14), -LANE, max(6.0, speed - rng.uniform(0, 3)), rng)
    return Other(plan, s + 50, 0.0, rng.uniform(9, 14), rng)


class OwnCar:
    """Speed, steering and grip of a simple car. Not GTA VI's: see drive.py."""

    BRAKE, GAS, GRIP = 9.0, 5.0, 7.0  # m/s2: braking, speeding up, to the side
    FULL = 22.0  # m/s with full gas

    def __init__(self, x: float, y: float, way: float, wet: bool = False) -> None:
        if wet:
            self.BRAKE, self.GRIP = 0.7 * self.BRAKE, 0.75 * self.GRIP
        self.x, self.y, self.way, self.speed, self.wheel = x, y, way, 8.0, 0.0

    def move(self, dt: float, steer: float, gas: float, brake: float, dead: float) -> None:
        soft = 1 - 0.7 ** (dt / 0.05)  # the wheels turn a little later than the stick
        self.wheel += soft * (math.copysign(max(0.0, abs(steer) - dead) / (1 - dead), steer) - self.wheel)
        wish = self.FULL * gas if gas >= 0.25 else 0.0
        if brake > 0.05:
            low = -4.0 if self.speed <= 0.3 else 0.0  # a brake that is held turns into reverse gear
            self.speed = max(low, self.speed - self.BRAKE * brake * dt)
        else:
            self.speed += max(-2.0 * dt, min(self.GAS * dt, wish - self.speed))
        fast = max(1.0, abs(self.speed))
        turn = max(-self.GRIP / fast, min(self.GRIP / fast, self.speed / 6.5 * self.wheel))
        self.way += turn * dt
        self.x += self.speed * math.sin(self.way) * dt
        self.y += self.speed * math.cos(self.way) * dt


def room(own: OwnCar, x: float, y: float, way: float, kind: str) -> float:
    """Metres between the own car and something else (below 0: they touch); both are rows of circles."""
    def row(cx, cy, w, wide, long):
        n = max(1, round(long / wide))
        at = (np.arange(n) - (n - 1) / 2) * (long - wide) / max(1, n - 1)
        return np.stack([cx + at * math.sin(w), cy + at * math.cos(w)], 1)

    wide, long = SIZE[kind]
    apart = math.hypot(own.x - x, own.y - y)
    if apart > 10:  # far away: no need to be exact
        return apart - LENGTH
    a, b = row(own.x, own.y, own.way, WIDTH, LENGTH), row(x, y, way, wide, long)
    return float(np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min()) - (WIDTH + wide) / 2
