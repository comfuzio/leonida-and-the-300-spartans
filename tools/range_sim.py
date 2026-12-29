"""Plays rounds at a pretended shooting range and prints a table: python tools/range_sim.py [--rounds 50]

No game, no controller, no pictures. It differs from the game: people are discs, the recogniser is pretended (it
misses some and sometimes cannot tell friend from foe), the stick has no dead zone, and nobody shoots back.
So the numbers compare versions of ``shooting_range.Shooter``; they do not foretell medals.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shooting_range import Score, Seen, Shooter  # noqa: E402

VIEW = (30.0, 17.0)  # half the picture, in degrees
STEP = 1 / 30


@dataclass
class Person:
    x: float
    y: float
    size: float
    foe: bool
    speed: float
    begin: float
    end: float
    down: bool = False

    def at(self, t: float) -> tuple[float, float]:
        return self.x + self.speed * (t - self.begin), self.y


@dataclass
class Result:
    score: Score
    friends_hit: int
    shots: int
    foes: int
    gain: float  # learnt, as a part of the true one
    delay: float  # learnt, in seconds more than the true one


def people(rng: random.Random, seconds: float) -> list[Person]:
    out, t = [], 0.5
    while t < seconds - 1.5:
        for _ in range(rng.choice((1, 1, 2, 3))):
            begin = t + rng.uniform(0, 0.8)
            walks = rng.random() < 0.35
            out.append(Person(rng.uniform(-40, 40), rng.uniform(-3, 3), rng.uniform(0.9, 1.8), rng.random() < 0.78,
                              rng.choice((-1, 1)) * rng.uniform(2, 8) if walks else 0.0, begin,
                              begin + rng.uniform(2.0, 4.5)))
            if rng.random() < 0.25:  # somebody close by, who must not be hit
                p = out[-1]
                out.append(Person(p.x + rng.choice((-1, 1)) * rng.uniform(1.5, 4), p.y, p.size, not p.foe,
                                  0.0, begin, p.end))
        t += rng.uniform(1.5, 3.0)
    return out


def play(seed: int, seconds: float = 60.0, learn: bool = True, factor: float | None = None, unsure: float = 0.03,
         delay: float | None = None) -> Result:
    """One round. ``factor``: how far the view really turns, compared with what the shooter expects."""
    rng = random.Random(seed)
    shooter = Shooter(learn=learn)
    gain = shooter.gain * (factor if factor is not None else rng.uniform(0.55, 1.4))
    button = 0.05  # s until a command arrives
    picture = (delay if delay is not None else rng.uniform(0.12, 0.18)) - button  # s until a picture is there
    crowd, score = people(rng, seconds), Score()
    yaw = pitch = 0.0
    commands: deque = deque()
    pictures: deque = deque()
    friends = shots = 0
    can_shoot = 0.0
    shooter.start()
    turn = tilt = 0.0
    for i in range(int(seconds / STEP)):
        t = i * STEP
        yaw += turn * gain * STEP
        pitch += tilt * gain * STEP
        while commands and commands[0][0] <= t + 1e-9:
            c = commands.popleft()[1]
            turn, tilt = c.turn, c.tilt
            if c.reload:
                can_shoot = t + 1.7
            if c.fire and t >= can_shoot:
                shots += 1
                there = [(math.hypot(p.at(t)[0] - yaw, p.at(t)[1] - pitch) / p.size, p) for p in crowd
                         if p.begin <= t < p.end and not p.down]
                off, who = min(there, key=lambda o: o[0], default=(9.0, None))
                if who is None or off > 1.0:
                    score.miss()
                elif who.foe:
                    score.hit(off < 0.35)
                    who.down = True
                else:
                    friends += 1
                    score.miss()
        seen = []
        for p in crowd:
            x, y = p.at(t)
            if p.begin <= t < p.end and not p.down and abs(x - yaw) < VIEW[0] and abs(y - pitch) < VIEW[1]:
                if rng.random() > 0.04:  # a recogniser misses some
                    seen.append(Seen(x - yaw + rng.gauss(0, 0.05), y - pitch + rng.gauss(0, 0.05), p.size,
                                     None if rng.random() < unsure else p.foe))
        pictures.append((t + picture, seen))
        newest = None
        while pictures and pictures[0][0] <= t + 1e-9:
            newest = pictures.popleft()[1]
        commands.append((t + button, shooter.update(t, newest or [])))
    return Result(score, friends, shots, sum(p.foe for p in crowd), shooter.gain / gain,
                  shooter.delay - button - picture)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--no-learning", action="store_true", help="trust the first guess of the turning speed")
    a = ap.parse_args()
    rs = [play(s, learn=not a.no_learning) for s in range(a.rounds)]
    print("round  score  hits/targets  bullseyes  misses  friends hit  turning speed learnt")
    for i, r in enumerate(rs):
        s = r.score
        print(f"{i:5}  {s.points:5}  {s.hits:4}/{r.foes:<7}  {s.bullseyes:9}  {s.misses:6}  {r.friends_hit:11}  {r.gain:8.0%}")
    n = len(rs)
    print(f"\nmean score {sum(r.score.points for r in rs) / n:.0f}, targets hit "
          f"{sum(r.score.hits for r in rs) / sum(r.foes for r in rs):.0%}, misses {sum(r.score.misses for r in rs) / n:.1f} a round, "
          f"friends hit {sum(r.friends_hit for r in rs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
