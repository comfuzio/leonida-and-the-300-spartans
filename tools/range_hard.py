"""A pretended shooting range that is as nasty as the game: python tools/range_hard.py [--rounds 200] [--mixed] [--slow-picture] [--losses]

Two ranges: "Alien Beginner" with the places and the order of the real one (18 targets in 12 groups), and ``--mixed``, invented ones
with targets that walk and duck and friends in between. Measured in real rounds and used here: the delay of the picture (0.22 s, in
another setup 0.5 s), the stick (0.6 of the way gives 11 % of the speed, 0.8 gives 40 %, all of it about 30 degrees a second while aiming),
the aim assist that halves the speed on a target, the counting, the 70 s, the magazine, and that a group comes when the one before
is cleared. Guessed: how much all that changes from round to round, how exactly a shot goes, how often the reader fails.

``script`` imitates the way the real rounds were played: turn for a calculated time, wait, look, correct, shoot, believe it was
a hit. If its points look like the real ones (41 rounds), the pretended range is about as hard as the real one.
"""

from __future__ import annotations

import argparse
import inspect
import math
import random
import statistics
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from range_aim import Sharpshooter  # noqa: E402
from range_losses import REASONS, Round, Shot, Target as Stood, losses, table as loss_table  # noqa: E402
from range_plan import HEAD_R, Book, Marksman, Place  # noqa: E402
from range_sim import BODY_KILL, HEAD_UP, Person, course  # noqa: E402
from shooting_range import Command, Score, Seen, Shooter  # noqa: E402

LOOK, FINE = 1 / 15, 8  # s from look to look (the reader needs most of that); steps in between
BUTTON = 0.05
FAR_M = 12.0  # to the targets
CLOCK = 70.0
VIEW = (22.0, 12.5)  # half the picture in degrees, while aiming
GOLD = 8000
DEG = 0.045  # degrees for one point of a picture 1024 wide, while aiming
# "Alien Beginner": points to the right of the first target and above it, and the order
SPOTS = {"home": (0, 0), "hay": (-245, -4), "tractor": (-105, -6), "cow": (-415, -4), "caped": (-700, -4), "ufo": (-895, -8), "left": (-1120, -10),
         "dark": (181, 55), "barrels": (417, 12), "rcow": (647, 20), "barn": (873, 0), "tall": (1037, 45)}
ORDER = ("home", "hay tractor", "cow", "caped", "ufo", "left", "ufo caped", "cow", "hay", "tractor home dark", "barrels rcow", "barn tall")


def alien() -> list[list[Person]]:
    return [[Person(SPOTS[n][0] * DEG, SPOTS[n][1] * DEG, 1.05, True, 0.0, 6.5 * i, 6.5 * i + 6.0) for n in g.split()] for i, g in enumerate(ORDER)]


def known(groups: list[list[Person]], seed: int) -> Book:
    """What a watched round tells: every place about right."""
    r = random.Random(seed)
    return Book([Place(p.x + r.gauss(0, 0.5), p.y + r.gauss(0, 0.3), p.foe, p.begin, p.end, p.speed) for g in groups for p in g])


@dataclass
class Day:
    """What is different in this round."""

    gain: float = 30.0
    up: float = 0.8
    dead: float = 0.1
    curve: float = 3.8
    slow_start: float = 0.05  # s until the view turns as fast as the stick says
    sticky: float = 0.5  # how fast the view still turns on a target
    delay: float = 0.22
    late: float = 0.0  # s until the first group comes, more than usual
    forward: float = 0.0  # m closer than when the groups were learnt
    turned: float = 0.0  # degrees
    misses: float = 0.06  # how often the reader does not see a target
    beside: tuple[float, float] = (0.0, 0.0)  # where a shot goes, compared with the crosshair


def day(seed: int, forward: float = 0.0) -> Day:
    r = random.Random(seed)
    return Day(30 * r.uniform(0.94, 1.06), r.uniform(0.78, 0.88), r.uniform(0.09, 0.11), r.uniform(3.6, 4.0), r.uniform(0.03, 0.08), r.uniform(0.45, 0.6),
               r.uniform(0.20, 0.26), r.uniform(0, 3) if r.random() < 0.5 else 0.0, forward,
               r.uniform(-0.6, 0.6), 0.25 if r.random() < 0.25 else 0.06, (r.gauss(0, 0.06), r.gauss(0, 0.06)))


@dataclass
class Figure(Person):
    group: int = 0
    duck: tuple[float, float] = (0.0, 0.0)  # s after it came
    hits: int = 0
    came: float | None = None
    went: float | None = None

    def there(self, t: float) -> bool:
        return self.came is not None and self.came <= t and (self.went is None or t < self.went) and not self.duck[0] <= t - self.came < self.duck[1]

    def at(self, t: float) -> tuple[float, float]:
        return self.x + self.speed * (t - (self.came or t)), self.y


def figures(groups: list[list[Person]], d: Day, rng: random.Random, mixed: bool) -> tuple[list[Figure], list[float]]:
    out, off, near = [], [], FAR_M / (FAR_M - d.forward)
    for i, g in enumerate(groups):
        if mixed and rng.random() < 0.3:  # a friend comes up between them
            p = rng.choice(g)
            g = [*g, Person(p.x + rng.choice((-1, 1)) * rng.uniform(2.5, 6), p.y, p.size, False, 0.0, p.begin, p.end)]
        for p in g:
            speed = p.speed or (rng.choice((-1, 1)) * rng.uniform(1.5, 4) if mixed and rng.random() < 0.1 else 0.0)
            down = rng.uniform(0.5, 2.0) if rng.random() < (0.2 if mixed else 0.08) else 0.0
            x, y = p.x * near - d.turned, p.y * near
            out.append(Figure(x, y, p.size * near, p.foe, speed * near, rng.uniform(0, 0.35), rng.uniform(5.3, 6.3), group=i,
                              duck=(down, down + rng.uniform(0.5, 1.2) * (down > 0))))
            off.append(math.hypot(x - p.x, y - p.y))
    return out, off


@dataclass
class Played:
    score: Score
    friends_hit: int
    diary: Round
    noticed: list[float] = field(default_factory=list)  # s from each miss until it was noticed


@dataclass
class _View:
    """The real camera behind the stick."""

    d: Day
    yaw: float = 0.0
    pitch: float = 0.0
    fast: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def move(self, dt: float, turn: float, tilt: float, on_target: bool) -> None:
        d = self.d
        for i, (push, gain) in enumerate(((turn, d.gain), (tilt, d.gain * d.up))):
            p = max(0.0, (abs(push) - d.dead) / (1 - d.dead)) ** d.curve
            want = math.copysign(p, push) * gain * (d.sticky if on_target else 1.0)
            self.fast[i] += (want - self.fast[i]) * min(1.0, dt / d.slow_start)
        self.yaw += self.fast[0] * dt
        self.pitch += self.fast[1] * dt


class Script:
    """The way the real rounds were played (see above). It knows the places, the order, and the average stick."""

    magazine = 33

    def __init__(self, book: Book, miss_check: bool = False) -> None:
        self.groups = [[p for p in g if p.foe] for g in book.groups()]
        self.i, self.left, self.shots = 0, list(self.groups[0]), 33
        self.here = [0.0, 0.0]
        self.queue: deque = deque()  # (until when, command)
        self.free = 0.9
        self.body = 0
        self.busy: Place | None = None
        self.since = 0.9
        self.came = False
        self.tries = 0

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def _move(self, now: float, x: float, y: float) -> None:
        """Hold the stick for the time that is right on an average day."""
        t = now
        for a, v in ((0, x), (1, y)):
            far = abs(v)
            if far < 0.1:
                continue
            push = 0.65 if far < 1.3 else 1.0
            speed = (30.0 if a == 0 else 25.0) * ((push - 0.1) / 0.9) ** 3.8
            t += far / speed + 0.05
            c = Command(turn=math.copysign(push, v)) if a == 0 else Command(tilt=math.copysign(push, v))
            self.queue.append((t, c))
        self.here[0] += x
        self.here[1] += y
        self.free = t + 0.29

    def update(self, now: float, seen: list[Seen], on_range: bool = True) -> Command:
        if self.queue:
            until, c = self.queue[0]
            if now < until:
                return c
            self.queue.popleft()
            return self.queue[0][1] if self.queue else Command()
        if now < self.free or not seen and now - self.since < 0.2:
            return Command()
        if self.i >= len(self.groups):
            return Command()
        if not self.left:  # a group of friends only
            return self._next(now)
        want = [p for p in self.left]
        if self.busy is None:
            if self.i and not seen:
                p = min(want, key=lambda p: abs(p.x - self.here[0]))
                if math.hypot(p.x - self.here[0], p.y - self.here[1]) > 0.8:
                    self._move(now, p.x - self.here[0], p.y - self.here[1])
                    return self.queue[0][1]
            if now - self.since > (6.5 if self.came else 8.5):
                return self._next(now)
        foes = [s for s in seen if s.foe]
        if not foes:
            if self.busy is not None and self.tries > 3:
                return self._done(now)
            self.tries += 1
            self.free = now + 0.1
            return Command()
        self.came, self.tries = True, 0
        s = min(foes, key=lambda s: math.hypot(s.x, s.y))
        self.busy = self.busy or min(want, key=lambda p: math.hypot(p.x - self.here[0] - s.x, p.y - self.here[1] - s.y))
        bodies = 2 if len(self.groups[self.i]) == 1 else 1
        head = self.body >= bodies
        x, y = s.x, s.y + (s.head if head else 0.0)
        if math.hypot(x, y) > (0.35 if head else 0.6):
            self._move(now, x, y)
            return self.queue[0][1] if self.queue else Command()
        self.shots -= 1
        self.free = now + (0.35 if head else 0.29)
        if head:
            self._done(now)
        else:
            self.body += 1
        return Command(fire=True)

    def _done(self, now: float) -> Command:
        self.left = [p for p in self.left if p is not self.busy]
        self.busy, self.body, self.tries, self.since = None, 0, 0, now
        return Command() if self.left else self._next(now)

    def _next(self, now: float) -> Command:
        self.i += 1
        self.busy, self.body, self.came, self.since = None, 0, False, now
        if self.i < len(self.groups):
            self.left = list(self.groups[self.i])
        if self.i == 8:
            self.shots, self.free = 33, now + 1.4
            return Command(reload=True)
        return Command()


def play(shooter, groups: list[list[Person]], d: Day, seed: int, name: str = "", placed: bool = False, mixed: bool = False, world=None,
         clock: float = CLOCK, magazine: int = 33) -> Played:
    """One round. The same ``d`` and ``seed`` are the same round for everybody. ``placed``: compares with the start picture meanwhile.
    ``world`` (tools/range_world.py): the shooter only knows what is read in drawn pictures, and a shot counts where the drawn figure is.
    ``magazine``: how many bullets fit in; the display tells what is left, and the new number after the reloading."""

    def touched(p: Figure, dx: float, dy: float) -> str | None:
        if world is not None:
            return world.on(p, dx, dy)
        return "head" if math.hypot(dx, dy - HEAD_UP * p.size) < HEAD_R * p.size else "body" if math.hypot(dx, dy) < p.size else None

    rng, noise = random.Random(seed), random.Random(seed + 1)
    people, off = figures(groups, d, rng, mixed)
    stood: dict[int, Stood] = {}
    diary = Round(name)
    takes = inspect.signature(shooter.update).parameters
    knows_heads = isinstance(shooter, (Marksman, Script))
    view, score = _View(d), Score()
    last_view, jam, wave = (0.0, 0.0), 0.0, noise.uniform(0, 6)
    commands: deque = deque()
    pictures: deque = deque()
    arrived = turn = tilt = can_shoot = 0.0
    friends, bullets, before = 0, magazine, magazine
    counted = random.Random(seed + 2)
    group, begins, bare = -1, 3.0 + d.late, 0.0
    shooter.start()
    for i in range(int((clock + 0.5) / LOOK)):
        for k in range(FINE):
            t = (i + k / FINE) * LOOK
            # the next group comes when nobody of this one stands any more
            standing = [p for p in people if p.group == group and p.foe and p.went is None]
            for p in people:
                if p.group == group and p.went is None and t >= p.came + p.end:
                    p.went = t
            if not standing and group < len(groups) and t >= begins:
                if bare == 0.0 and group >= 0:
                    begins, bare = t + noise.uniform(0.7, 1.3), 1.0
                else:
                    group, bare = group + 1, 0.0
                    for n, p in enumerate(people):
                        if p.group == group:
                            p.came = t + p.begin
                            if p.foe:
                                stood[n] = Stood(n, p.came, p.came + p.end, off=round(off[n], 2))
                        elif p.group < group and p.went is None:
                            p.went = t
            there = [(n, p) for n, p in enumerate(people) if p.there(t)]
            while commands and commands[0][0] <= t + 1e-9:
                c = commands.popleft()[1]
                turn, tilt = c.turn, c.tilt
                if c.reload:
                    can_shoot, bullets, before = t + 1.6, magazine, bullets
                    diary.reloads.append((round(t, 2), round(can_shoot, 2)))
                if not c.fire or t < can_shoot or bullets <= 0 or t > clock:
                    continue
                bullets -= 1
                ax, ay = (v + b + noise.gauss(0, 0.08) for v, b in zip((view.yaw, view.pitch), d.beside))
                near = min(there, key=lambda o: math.hypot(o[1].at(t)[0] - ax, o[1].at(t)[1] - ay), default=None)
                for n, p in sorted(there, key=lambda o: not o[1].foe) if world is not None else there:  # drawn friends stand behind
                    x, y = p.at(t)
                    where = touched(p, ax - x, ay - y)
                    if where is None:
                        continue
                    head = where == "head"
                    if p.foe:
                        diary.shots.append(Shot(round(t, 2), n, head, score.hit(head)))
                        p.hits += 1
                        if head or p.hits >= BODY_KILL:
                            p.went = stood[n].went = t
                    else:
                        friends += 1
                        score.miss()
                        diary.shots.append(Shot(round(t, 2), None, False, 0))
                    break
                else:
                    score.miss()
                    diary.shots.append(Shot(round(t, 2), near[0] if near and near[1].foe else None, False, 0))
            on = any(touched(p, view.yaw - p.at(t)[0], view.pitch - p.at(t)[1]) for _, p in there)
            view.move(LOOK / FINE, turn, tilt, on)
            for n, p in there:
                if p.foe and stood[n].aimed is None and math.hypot(p.at(t)[0] - view.yaw, p.at(t)[1] - view.pitch) < p.size:
                    stood[n].aimed = round(t, 2)
        t = i * LOOK
        if noise.random() < 0.02:
            jam = t + noise.uniform(0.1, 0.4)  # the stream hangs
        there = [(n, p) for n, p in enumerate(people) if p.there(t)]
        if t >= jam and noise.random() > 0.03:
            seen = []
            for n, p in there:
                x, y = p.at(t)
                if abs(x - view.yaw) < VIEW[0] and abs(y - view.pitch) < VIEW[1] and noise.random() > d.misses:
                    seen.append(Seen(x - view.yaw + noise.gauss(0, 0.06), y - view.pitch + noise.gauss(0, 0.06), p.size * noise.uniform(0.95, 1.05),
                                     None if noise.random() < 0.03 else p.foe, HEAD_UP * p.size * knows_heads))
                    if p.foe and stood[n].seen is None:
                        stood[n].seen = round(t, 2)
            way = view.yaw - last_view[0], view.pitch - last_view[1]  # how far the background moved
            last_view = view.yaw, view.pitch
            moved = tuple(v * (1 + noise.gauss(0, 0.01)) + noise.gauss(0, 0.01) for v in way) if abs(way[0]) < 15 and abs(way[1]) < 8 else None
            sight = None
            if placed and i % 4 == 0 and abs(view.yaw) < 25 and noise.random() < 0.8:
                sight = view.yaw + d.turned + noise.gauss(0, 0.2), view.pitch + noise.gauss(0, 0.2)
            late = d.delay - BUTTON + 0.02 * math.sin(wave + t) + abs(noise.gauss(0, 0.015))
            arrived = max(arrived, t + late)
            points = score.points if noise.random() < 0.94 else None  # so often it is read
            shown = bullets if t >= can_shoot else before
            left = shown if counted.random() < 0.94 else None
            if world is not None:
                got = world.glance(t, view.yaw, view.pitch, [(p, *p.at(t)) for _, p in there], score, max(0.0, clock - t), tuple(view.fast), shown)
                seen, moved, sight, points, left = got.seen, got.moved, None, got.points, got.bullets
            pictures.append((arrived, seen, moved, sight, points, left))
        newest, extra = None, {}
        way, lost = [0.0, 0.0], False
        while pictures and pictures[0][0] <= t + 1e-9:
            _, newest, moved, sight, points, left = pictures.popleft()
            lost |= moved is None
            way = [a + b for a, b in zip(way, moved or (0.0, 0.0))]
            extra = {"new": True, "moved": None if lost else tuple(way), "points": points, "view": sight, "bullets": left}
        extra = {k: v for k, v in extra.items() if k in takes}
        commands.append((t + BUTTON + noise.uniform(0, 0.01), shooter.update(t, newest or [], **extra)))
    shooter.stop()
    diary.targets, diary.score = list(stood.values()), score.points
    for n, g in enumerate(people):  # who never came, because the time was over
        if g.foe and n not in stood:
            diary.targets.append(Stood(n, clock, clock, 0.0))
    return Played(score, friends, diary, [b - a for a, b in getattr(shooter, "noticed", [])])


PLAYERS = {"script": "the way it was played", "groups": "app before (PR 123)", "loop": "new loop, place not held", "all": "new loop, place held"}
CREEP = 0.25  # m forward a round


def one_course(job: tuple[int, int, bool, bool]) -> dict[str, list[Played]]:
    number, rounds, mixed, slow = job
    groups = course(number) if mixed else alien()
    text = known(groups, number).text()
    out: dict[str, list[Played]] = {w: [] for w in PLAYERS}
    for r in range(rounds):
        seed = 1000 * number + r
        for w in PLAYERS:
            d = day(seed, CREEP * r)
            d.delay += 0.27 * slow
            book = Book.read(text)
            stands = (0.0, 0.0)
            if w == "all":
                left = random.Random(seed + 7)  # what range_place.Keeper leaves over
                d.forward, d.turned = left.gauss(0, 0.2), left.uniform(-1, 1)
                stands = d.turned + left.gauss(0, 0.2), left.gauss(0, 0.2)
            shooter = Script(book) if w == "script" else Marksman(book) if w == "groups" else Sharpshooter(book, stands=stands)
            out[w].append(play(shooter, groups, d, seed, f"{number}/{r} {w}", w == "all", mixed))
    return out


def summary(got: dict[str, list[Played]]) -> str:
    lines = [f"{'':28}{'median':>8}{'mean':>7}{'worst 10 %':>12}{'best':>7}{'gold':>6}{'misses':>8}{'friends hit':>13}"]
    for w, ps in got.items():
        s = sorted(p.score.points for p in ps)
        lines.append(f"{PLAYERS[w]:28}{statistics.median(s):8.0f}{statistics.mean(s):7.0f}{statistics.mean(s[:max(1, len(s) // 10)]):12.0f}{s[-1]:7}"
                     f"{sum(v >= GOLD for v in s) / len(s):6.0%}{statistics.mean(p.score.misses for p in ps):8.1f}{sum(p.friends_hit for p in ps):13}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--mixed", action="store_true", help="invented ranges with friends and with targets that walk and duck")
    ap.add_argument("--slow-picture", action="store_true", help="0.5 s instead of 0.23 s")
    ap.add_argument("--first", type=int, default=120, help="where the numbers of the rounds begin; those below 120 were used to choose the settings")
    ap.add_argument("--losses", action="store_true", help="also where the points went, round by round")
    a = ap.parse_args()
    each = 10
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(one_course, [(a.first + i, each, a.mixed, a.slow_picture) for i in range(max(1, a.rounds // each))]))
    got = {w: [p for part in parts for p in part[w]] for w in PLAYERS}
    print(summary(got))
    print("\nshare of the lost points    " + "".join(f"{k:>13}" for k in REASONS))
    for w, ps in got.items():
        lost = [losses(p.diary) for p in ps]
        everything = sum(sum(v.values()) for v in lost)
        print(f"{PLAYERS[w]:28}" + "".join(f"{sum(v[k] for v in lost) / everything:13.0%}" for k in REASONS))
    seen = sorted(n for p in got["all"] for n in p.noticed)
    if seen:
        print(f"\na miss was noticed after {seen[len(seen) // 2]:.2f} s (median), {seen[-1]:.2f} s at most, always before the next shot")
    if a.losses:
        print("\n" + loss_table([p.diary for p in got["all"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
