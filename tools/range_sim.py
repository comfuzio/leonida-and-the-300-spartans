"""Plays rounds at a pretended shooting range and prints a table: python tools/range_sim.py [--rounds 50]

    python tools/range_sim.py --groups       fixed groups, as in the game: today's shooter against one that knows them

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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from range_plan import HEAD_R, Book, Marksman  # noqa: E402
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


# ---------------------------------------------------------------- fixed groups, as in the game
HEAD_UP = 1.6  # the head is so much of half the width above the middle; guessed
BODY_KILL = 3  # so many hits on the body knock a target down, without a bullseye
PLAYERS = ("body", "head", "alone", "groups")


@dataclass
class Target(Person):
    duck: tuple[float, float] = (0.0, 0.0)
    hits: int = 0

    def there(self, t: float) -> bool:
        return self.begin <= t < self.end and not self.down and not self.duck[0] <= t < self.duck[1]


def course(number: int, seconds: float = 60.0) -> list[list[Person]]:
    """One range: the same groups every time."""
    rng, out, t = random.Random(1000 + number), [], 2.0
    while t < seconds - 3:
        group = []
        for _ in range(rng.choice((1, 2, 3, 3, 4))):
            begin, walks = t + rng.uniform(0, 0.5), rng.random() < 0.2
            group.append(Person(rng.uniform(-35, 35), rng.uniform(-3, 3), rng.uniform(0.9, 1.8), rng.random() < 0.85,
                                rng.choice((-1, 1)) * rng.uniform(1.5, 4) if walks else 0.0, begin, begin + rng.uniform(2.5, 4.5)))
        if rng.random() < 0.3:  # somebody close by, who must not be hit
            p = group[-1]
            group.append(Person(p.x + rng.choice((-1, 1)) * rng.uniform(2, 5), p.y, p.size, not p.foe, 0.0, p.begin, p.end))
        out.append(group)
        t = max(p.end for p in group) + rng.uniform(0.3, 2.5)
    return out


def as_today(groups: list[list[Person]], rng: random.Random) -> list[Target]:
    """The same groups in another round: some come late, and now and then somebody ducks for a moment."""
    out, late = [], 0.0
    for g in groups:
        if rng.random() < 0.2:
            late += rng.uniform(0.3, 1.5)
        for p in g:
            begin = p.begin + late + rng.uniform(-0.05, 0.05)
            down = begin + rng.uniform(0.5, 1.5) if rng.random() < 0.15 else 0.0
            out.append(Target(p.x, p.y, p.size, p.foe, p.speed, begin, p.end + late, duck=(down, down + rng.uniform(0.6, 1.2) * (down > 0))))
    return out


def group_round(groups: list[list[Person]], seed: int, who: str, book: Book | None = None, watch: bool = False,
                seconds: float = 75.0) -> Result:
    """One round. ``who``: "body" and "head" are today's shooter, aiming at one of them; "alone" is the new one without
    knowing the groups, "groups" with ``book``. Everybody gets the same targets, turning speed, late pictures and slow motion."""
    rng, noise = random.Random(seed), random.Random(seed + 1)
    factor, picture = rng.uniform(0.6, 1.1), rng.uniform(0.07, 0.13)
    slow_from = rng.uniform(15, 45)
    crowd, button = as_today(groups, rng), 0.05
    new = who in ("alone", "groups")
    shooter = Marksman(book, watch) if new else Shooter(magazine=33)
    gain, score = 90.0 * factor, Score()
    yaw = pitch = turn = tilt = can_shoot = 0.0
    commands: deque = deque()
    pictures: deque = deque()
    friends = shots = 0
    shooter.start()
    for i in range(int(seconds / STEP)):
        t = i * STEP
        slow = 0.5 if slow_from <= t < slow_from + 4 else 1.0
        yaw += turn * gain * slow * STEP
        pitch += tilt * gain * slow * STEP
        there = [p for p in crowd if p.there(t)]
        while commands and commands[0][0] <= t + 1e-9:
            c = commands.popleft()[1]
            turn, tilt = c.turn, c.tilt
            if c.reload:
                can_shoot = t + 1.7
            if c.fire and t >= can_shoot:
                shots += 1
                ax, ay = yaw + noise.gauss(0, 0.12), pitch + noise.gauss(0, 0.12)  # no shot goes exactly where one aims
                for p in there:
                    x, y = p.at(t)
                    if p.down:
                        continue
                    head = math.hypot(x - ax, y + HEAD_UP * p.size - ay) < HEAD_R * p.size
                    if head or math.hypot(x - ax, y - ay) < p.size:
                        if not p.foe:
                            friends += 1
                            score.miss()
                        else:
                            score.hit(head)
                            p.hits += 1
                            p.down = head or p.hits >= BODY_KILL
                        break
                else:
                    score.miss()
        seen = []
        for p in there:
            x, y = p.at(t)
            if not p.down and abs(x - yaw) < VIEW[0] and abs(y - pitch) < VIEW[1] and noise.random() > 0.04:
                up = HEAD_UP * p.size
                seen.append(Seen(x - yaw + noise.gauss(0, 0.05), y - pitch + noise.gauss(0, 0.05) + up * (who == "head"),
                                 p.size * (HEAD_R / 0.6 if who == "head" else 1.0), None if noise.random() < 0.03 else p.foe, up * new))
        pictures.append((t + picture, seen))
        newest = None
        while pictures and pictures[0][0] <= t + 1e-9:
            newest = pictures.popleft()[1]
        commands.append((t + button, shooter.update(t, newest or [], **({"slow": slow} if new else {}))))
    shooter.stop()
    return Result(score, friends, shots, sum(p.foe for p in crowd), shooter.gain / gain, shooter.delay - button - picture)


def compare(courses: range, rounds: int, players=PLAYERS) -> dict[str, list[Result]]:
    out: dict[str, list[Result]] = {w: [] for w in players}
    for n in courses:
        groups, book = course(n), Book()
        group_round(groups, 5000 + n, "groups", book, watch=True)  # watched once
        for r in range(rounds):
            for w in players:
                out[w].append(group_round(groups, 100 * n + r, w, Book.read(book.text()) if w == "groups" else None))
    return out


def table(got: dict[str, list[Result]]) -> str:
    lines = [f"{'':34}{'score':>8}{'hits':>7}{'bullseyes':>11}{'misses':>8}{'friends hit':>13}{'targets':>9}"]
    names = {"body": "today's, aiming at the body", "head": "today's, aiming at the head",
             "alone": "new, without knowing the groups", "groups": "new, groups watched once"}
    for w, rs in got.items():
        def mean(f):
            return sum(map(f, rs)) / len(rs)
        lines.append(f"{names[w]:34}{mean(lambda r: r.score.points):8.0f}{mean(lambda r: r.score.hits):7.1f}{mean(lambda r: r.score.bullseyes):11.1f}"
                     f"{mean(lambda r: r.score.misses):8.1f}{sum(r.friends_hit for r in rs):13}{mean(lambda r: r.foes):9.1f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--no-learning", action="store_true", help="trust the first guess of the turning speed")
    ap.add_argument("--groups", action="store_true", help="fixed groups, today's shooter against the one that knows them")
    a = ap.parse_args()
    if a.groups:
        with ProcessPoolExecutor() as pool:
            parts = list(pool.map(compare, [range(n, n + 1) for n in range(10)], [max(1, a.rounds // 10)] * 10))
        print(table({w: [r for p in parts for r in p[w]] for w in PLAYERS}))
        return 0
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
