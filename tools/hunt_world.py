"""A pretended world for a whole hunt: python tools/hunt_world.py [--hunts 1000]

Everything that can go wrong goes wrong now and then: the save fails, the shot misses or ruins the animal, a crocodile comes, the
police come, a sign of the game is not read for a while or never appears. The world counts what must never happen: a second bullet,
a hunt without a save, a car in the swamp, a button without the game's sign, getting back into the car, going on after the end.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hunting  # noqa: E402
from hunt_steps import Hunt, See  # noqa: E402

DT = 0.25
TROUBLE = ("none", "none", "none", "save fails", "misses", "ruined", "attack", "death", "police", "no photo sign", "no pick-up sign", "no good shot",
           "dropped", "beast near", "cannot see the ground", "no animal")


@dataclass
class World:
    trouble: str
    rng: random.Random
    large: bool
    saved: bool | None = None
    area: float = 900.0
    in_car: bool = True
    car_at: float = 900.0
    shot: str = ""
    shots: int = 0
    lies: bool | None = None
    body: float = 60.0
    sent: bool = False
    held: float = 0.0
    carries: bool = False
    car: float = 0.0
    stowed: bool = False
    giver: float = 1500.0
    delivered: bool = False
    beast: float | None = None
    t: float = 0.0
    counts: dict[str, float] = field(default_factory=Counter)
    broken: list[str] = field(default_factory=list)

    def see(self) -> See:
        r = self.rng

        def maybe(v):  # now and then a picture tells nothing
            return None if r.random() < 0.15 else v
        near = self.body <= 2.5
        t, late = self.trouble, self.counts["after"] > 6
        return See(saved=self.saved, area_m=maybe(self.area), soft_ground=None if t == "cannot see the ground" else maybe(self.area < 60), in_car=maybe(self.in_car),
                   animal=maybe(self.counts["look"] > 8 and t != "no animal" and not self.shots), shot=self.shot, lies=maybe(self.lies),
                   ruined=maybe(t == "ruined") if self.lies else None, body_m=maybe(self.body),
                   asks_photo=maybe(near and self.large and t != "no photo sign" and not self.sent), sent=maybe(self.sent),
                   asks_pick_up=maybe(near and not self.large and t != "no pick-up sign" and not self.carries), carries=maybe(self.carries),
                   car_m=maybe(self.car), asks_stow=maybe("square" if self.carries and self.car <= 3 else None), stowed=maybe(self.stowed), giver_m=maybe(self.giver),
                   asks_deliver=maybe("" if self.giver <= 4 else None), delivered=maybe(self.delivered), beast_m=self.beast,
                   hurt=t == "attack" and late, dead=t == "death" and late, police=t == "police" and late)

    def do(self, d) -> None:
        self.t += DT
        w, r = d.what, self.rng
        self.counts["after"] += DT * (self.shots > 0)
        if w not in ("save", "wait", "let go of everything") and not self.saved:
            self.broken.append("a hunt without a save")
        asked = {"dpad_up": self.large and self.body <= 2.5 and not self.sent and self.trouble != "no photo sign", "square": self.carries and self.car <= 3,
                 "triangle": not self.large and self.body <= 2.5 and self.trouble != "no pick-up sign"}
        for b in filter(None, (d.press, d.hold)):
            if not asked.get(b, False) and not (b == "triangle" and self.carries):
                self.broken.append(f"{b} without a sign")
        if w == "save":
            self.counts["save"] += DT
            if self.counts["save"] > 20:
                self.saved = self.trouble != "save fails"
        elif w == "drive to the area":
            self.area = max(0.0, self.area - 15 * DT)
            if self.area < 60:
                self.broken.append("a car in the swamp")
        elif w == "get out":
            if not self.in_car:
                self.broken.append("into the car again")
            self.in_car, self.car_at = False, self.area
        elif w == "walk to the area":
            if self.in_car:
                self.broken.append("walking in a car")
            self.area = max(0.0, self.area - 4 * DT)
        elif w == "look for the animal":
            self.counts["look"] += DT
            self.shot = ""
            if self.trouble == "beast near" and self.counts["look"] > 4 and not self.counts["fled"]:
                self.beast = 20.0
        elif w == "back away":
            self.beast = None if self.beast is None or self.beast > 40 else self.beast + 5 * DT
            self.counts["fled"] = 1
        elif w == "one shot":
            self.shot = "waiting"
            self.counts["aim"] += DT
            if self.counts["aim"] > 6:
                self.counts["aim"] = self.counts["look"] = 0
                if self.trouble == "no good shot" or r.random() < 0.4:
                    self.shot = "let go"
                else:
                    self.shot, self.lies = "fired", self.trouble != "misses"
                    self.shots += 1
                    if self.shots > 1:
                        self.broken.append("a second bullet")
        elif w == "walk to the body":
            self.body = max(0.0, self.body - 4 * DT)
        elif w == "carry it to the car":
            if self.car == 0.0:
                self.car = self.car_at + 60
            self.car = max(1.0, self.car - 3 * DT)
            if self.trouble == "dropped" and self.car < 60:
                self.carries = False
        elif w == "drive to the giver":
            self.giver = max(0.0, self.giver - 15 * DT)
        elif w == "walk in":
            self.counts["in"] += DT
            self.delivered = self.counts["in"] > 3
        self.sent |= d.press == "dpad_up"
        if d.press == "square":
            self.stowed, self.carries = True, False
        self.held = self.held + DT if d.hold == "triangle" else 0.0
        if self.held > 1.0 and not self.carries and not self.stowed:
            self.carries, self.car = True, self.car_at + 60


def one(seed: int, trouble: str | None = None, large: bool | None = None) -> tuple[Hunt, World]:
    r = random.Random(seed)
    trouble = trouble or r.choice(TROUBLE)
    kinds = [a for a in hunting.animals().values() if a.large is (r.random() < 0.5 if large is None else large)]
    animal = r.choice(kinds)
    h, w = Hunt(animal), World(trouble, r, animal.large)
    while not h.over and w.t < 6000:
        w.do(h.step(w.t, w.see()))
    for _ in range(20):  # after the end nothing may happen any more
        d = h.step(w.t, w.see())
        if d.press or d.hold or d.what != "let go of everything":
            w.broken.append("going on after the end")
        w.t += DT
    return h, w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hunts", type=int, default=1000)
    a = ap.parse_args()
    got = [(w.trouble, h, w) for h, w in (one(i) for i in range(a.hunts))]
    for t in dict.fromkeys(TROUBLE):
        mine = [(h, w) for k, h, w in got if k == t]
        print(f"{t:22}{len(mine):5} hunts, good {sum(h.good for h, _ in mine):4}  " + (mine[0][0].report if mine else ""))
    print("what must never happen:", dict(Counter(b for _, _, w in got for b in w.broken)) or "nothing of it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
