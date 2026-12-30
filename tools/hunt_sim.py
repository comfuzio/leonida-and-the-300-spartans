"""A pretended hunt through the scope: python tools/hunt_sim.py [--rounds 300]

Breathing, a walking animal that stops now and then, grass in front of it, a late picture, an unknown stick, a red spot that is
not always seen, and people, dogs and cars that pass. All its numbers are guesses, because nothing about the scope has been
measured in the game; only the delay and the shape of the stick are taken from the shooting ranges. ``simple`` fires as soon as the
spot is in the middle. A shot beside the spot counts as a destroyed animal.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hunt_shot import Act, OneShot, Spot, Thing  # noqa: E402

DT = 1 / 60


@dataclass
class Passer:
    x: float
    v: float
    wide: float
    high: float
    begin: float
    end: float


@dataclass(frozen=True)
class Shot:
    result: str  # "clean", "destroyed" or "let go"
    in_line: bool  # somebody was where the bullet went
    after: float
    why: str = ""


class Simple(OneShot):
    """Aims the same way, but fires as soon as the spot seems to be in the middle and looks for nobody."""

    def _not_yet(self, now, then, x, y, speed):
        return "" if self.stick.learnt and math.hypot(x, y) < 0.5 * self._z[-1][3] else "not there yet"


def hunt(seed: int, shooter: type[OneShot] = OneShot, passers: bool | None = None, far: bool = False) -> Shot:
    r = random.Random(seed)
    delay, dead, curve, gain = r.uniform(0.2, 0.32) if r.random() < 0.8 else r.uniform(0.45, 0.52), r.uniform(0.07, 0.13), r.uniform(3, 4), r.uniform(6, 14)
    sway = [(r.uniform(0.05, 0.22), r.uniform(2.5, 4.5), r.uniform(0, 6), r.uniform(0.03, 0.12), r.uniform(1.1, 2.2), r.uniform(0, 6)) for _ in range(2)]
    size = r.uniform(0.1, 0.25) if far else r.uniform(0.35, 1.0)
    ax, ay, walk, until = r.uniform(-3, 3), r.uniform(-1.5, 1.5), 0.0, 0.0
    grass = [(a, a + r.uniform(0.5, 2)) for a in (r.uniform(0, 20) for _ in range(3))]
    people = [] if passers is False or passers is None and r.random() < 0.5 else [
        Passer(r.uniform(-14, -6) * (s := r.choice((-1, 1))), s * r.uniform(0.6, 3.5), r.uniform(0.3, 2.5), r.uniform(0.6, 2.0), 0.0, 99.0) for _ in range(3)]
    s = shooter()
    s.start(0.0)
    yaw, pitch, fast = 0.0, 0.0, [0.0, 0.0]
    pictures, commands, act, last_view, arrived = deque(), deque(), Act(), None, 0.0
    for i in range(int(21 / DT)):
        t = i * DT
        if t > until:
            walk, until = (0.0 if r.random() < 0.55 else r.choice((-1, 1)) * r.uniform(0.2, 1.4)), t + r.uniform(1.0, 4.0)
        ax += walk * DT
        while commands and commands[0][0] <= t:
            act = commands.popleft()[1]
            if act.fire:
                sx, sy = (a * math.sin(6.283 * t / p + q) + b * math.sin(6.283 * t / u + w) for a, p, q, b, u, w in sway)
                cx, cy = yaw + sx, pitch + sy
                line = any(abs(o.x + o.v * t - cx) < o.wide and abs(cy) < o.high for o in people)
                return Shot("clean" if math.hypot(ax - cx, ay - cy) < size else "destroyed", line, t)
        for k, (push, g) in enumerate(((act.turn, gain), (act.tilt, 0.8 * gain))):
            want = math.copysign(max(0.0, (abs(push) - dead) / (1 - dead)) ** curve, push) * g
            fast[k] += (want - fast[k]) * min(1.0, DT / 0.05)
        yaw, pitch = yaw + fast[0] * DT, pitch + fast[1] * DT
        if i % 4 == 0:
            sx, sy = (a * math.sin(6.283 * t / p + q) + b * math.sin(6.283 * t / u + w) for a, p, q, b, u, w in sway)
            cx, cy = yaw + sx, pitch + sy
            hidden = any(a < t < b for a, b in grass)
            spots = [] if hidden or r.random() < 0.08 else [Spot(ax - cx + r.gauss(0, 0.02), ay - cy + r.gauss(0, 0.02), size * r.uniform(0.92, 1.05), r.random() > 0.05)]
            others = None if i % 16 else [Thing(o.x + o.v * t - cx, -cy, o.wide, o.high) for o in people
                                          if abs(o.x + o.v * t - cx) < 12 and r.random() > 0.1]
            moved = None if last_view is None else (cx - last_view[0] + r.gauss(0, 0.01), cy - last_view[1] + r.gauss(0, 0.01))
            last_view = cx, cy
            arrived = max(arrived, t + delay - 0.05 + abs(r.gauss(0, 0.015)))
            pictures.append((arrived, spots, others, moved))
            got = None
            while pictures and pictures[0][0] <= t:
                got = pictures.popleft()
            a = s.update(t, got[1] if got else [], got[2] if got else None, got is not None, got[3] if got else None)
            if a.state == "let go":
                return Shot("let go", False, t, a.why)
            commands.append((t + 0.05, a))
    return Shot("let go", False, 21.0, "time")


def _one(job):
    seed, who = job
    return hunt(seed, OneShot if who == "one shot" else Simple)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--first", type=int, default=10000, help="rounds below 10000 were used to choose the settings")
    a = ap.parse_args()
    with ProcessPoolExecutor() as pool:
        for who in ("simple", "one shot"):
            got = list(pool.map(_one, [(a.first + i, who) for i in range(a.rounds)], chunksize=10))
            n = Counter(g.result for g in got)
            fired = [g.after for g in got if g.result != "let go"]
            print(f"{who:10} clean {n['clean']:4}  destroyed {n['destroyed']:4}  let go {n['let go']:4}  somebody in the line {sum(g.in_line for g in got):3}"
                  f"  after {statistics.median(fired) if fired else 0:.1f} s")
            print("           let go because:", dict(Counter(g.why for g in got if g.result == "let go").most_common(4)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
