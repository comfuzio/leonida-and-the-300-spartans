"""Leonida drives a simulated car: no game, no window, no controller, no AI.

    python tools/sim/drive.py                        50 drives, 30 pictures/s, 100 ms delay
    python tools/sim/drive.py --rate 60 --delay 50   and so on, see --help

Real: reading the minimap and the compass, steering, turning round, keeping distance and the prediction (the
agent's own code, ``Agent._apply``). Every drive follows from its number, so two versions can be compared.

Where it differs from the game:
- The car is a simple one: 80 km/h at full gas, one kind of grip, no drifting, no kerbs, no damage, no hills.
- The car recognition is replaced by boxes with noise (3 % size, 10 % missed, 0.4 % ghosts, 12 ms), and so is the turning of
  the camera, which Leonida reads from the background (``looming.Turning``). How well the
  real model sees GTA VI is not tested, and ``looming.py`` sees nothing.
- Darkness and rain (``--in dark``, ``rain``) are guesses: more is missed, above all people and what is far away, and a wet road
  brakes 30 % and holds 25 % worse. ``late``: the picture arrives up to 150 ms later than Leonida was told, changing all the
  time. ``drops``: every sixth picture is lost, and now and then all of them for 0.3 to 0.8 s. ``all``: everything together.
- Nobody drives behind or crosses the junctions, there are no traffic lights, walls or police.
- The minimap is drawn cleanly: no icons, no fading, no video compression.
- "Stuck" is never reported, and there is no AI that could choose something else than to follow the route.
So the numbers are good for comparing two versions, and say little about how often it crashes in the game.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time as real_time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import vision_gps  # noqa: E402
from agent import Agent, AgentConfig, Callbacks  # noqa: E402
from picture import GAME, Picture, boxes  # noqa: E402
from world import OwnCar, Route, appear, others, road, room  # noqa: E402

MODEL_S = 0.012  # the car recognition needs this long
TURN_ERROR = 0.002  # radians; how exactly looming.Turning measures a turn of the camera ...
TURN_MOST = 0.35  # ... and up to how many radians per second
NEAR_MISS = 0.6  # metres
CONDITIONS = ("clear", "dark", "rain", "late", "drops", "all")
LATE_S = 0.15  # so much later than Leonida was told, at most
PATIENCE = 60.0  # s; behind a parked car Leonida waits for 35 s, as it may be a red light, before it backs up


class PretendPad:
    """Keeps what the agent wants. Nothing is sent anywhere."""

    dry_run = False

    def __init__(self) -> None:
        self.state = NS(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)

    def set_axes(self, **axes) -> None:
        self.state.__dict__.update(axes)

    def release_all(self) -> None:
        self.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)

    def tick(self) -> None:
        pass

    def tap(self, *_args) -> None:
        pass


class Look:
    """The answer of the car recognition, a moment later."""

    def __init__(self, clock, ready: float, answer) -> None:
        self.clock, self.ready, self.answer = clock, ready, answer

    def done(self) -> bool:
        return self.clock.now >= self.ready

    def result(self):
        return self.answer

    def add_done_callback(self, _then) -> None:
        pass


def drive(seed: int, rate: float = 30.0, delay: float = 0.1, known: float | None = None, speed: float = 0.8,
          length: float = 280.0, traffic: bool = True, only: list[str] | None = None,
          condition: str = "clear") -> dict:
    """One drive. ``delay``: seconds from the picture to the car; ``known``: what Leonida is told about it.
    ``only``: these kinds of others, in turn, instead of any."""
    rng, bad = np.random.default_rng(seed), np.random.default_rng(seed + 10_000)  # the same road and the same others in every weather
    dark, rain, slow_net, drops = (condition in (c, "all") for c in ("dark", "rain", "late", "drops"))
    points, parts = road(rng, length)
    route, clock = Route(points), NS(now=1000.0)
    plans = others(rng, route.goal) if traffic else []
    if only:
        plans = [(s, only[i % len(only)]) for i, (s, _) in enumerate(plans)]
    car, pic = OwnCar(*route.at(1.0, rng.uniform(-1, 1)), wet=rain), Picture(rng, dark)
    fake = NS(monotonic=lambda: clock.now, time=lambda: clock.now)
    # the agent's methods are in several files: each of them gets the pretended clock
    clocks = {m: m.time for m in (vision_gps, *(sys.modules[c.__module__] for c in Agent.__mro__ if c is not object))}
    for m in clocks:
        m.time = fake
    try:
        minimap, compass_cfg = GAME.vision()
        a = Agent(AgentConfig(objective="drive", keep_distance=True, minimap=minimap, compass=compass_cfg,
                              stick_dead_zone=GAME.stick_dead_zone,
                              stream_delay_s=delay if known is None else known),
                  PretendPad(), NS(usage=NS(calls=0, cost_usd=0.0), model="none"), None, Callbacks())
        a._look_pool.shutdown()
        there: list = []
        before_way: deque = deque([(clock.now - 1, car.way)], maxlen=1)

        def look(what, *_):
            if what != a._look_ahead:
                return Look(clock, clock.now + MODEL_S, 0.0)
            me, them, at = shown
            slow = abs(me.way - before_way[-1][1]) < TURN_MOST * max(1e-6, at - before_way[-1][0])
            before_way.append((at, me.way))
            a._heading = me.way + rng.normal(0, TURN_ERROR * (1 + dark + rain)) if slow else None
            return Look(clock, clock.now + MODEL_S, boxes(me, them, route, rng, dark, rain))

        a._look_pool = NS(submit=look)
        a.action, a.decision = "follow_gps", NS(action="follow_gps", speed=speed, button="none")
        small = max(1, round(90 / rate))  # steps per picture
        dt, step, near = 1 / rate / small, 0, 1
        late: deque = deque([(clock.now, 0.0, 0.0, 0.0)])
        shown, coming, hole, sway = (car, there, clock.now), deque(), 0.0, bad.uniform(0, 6)  # what the newest picture shows; those on their way
        off, stick, close, crashes, misses, reading, compass = [], [], {}, [], 0, None, None
        braked = 0
        limit = clock.now + route.goal / 4 + PATIENCE  # on average 14 km/h, and one long wait; else it has given up
        while near < route.goal and clock.now < limit:
            if step % small == 0 or (a._looking is not None and a._looking.done()):
                if step % small == 0:
                    if drops and bad.random() < 1 / (12 * rate):
                        hole = clock.now + bad.uniform(0.3, 0.8)
                    if not drops or clock.now >= hole and bad.random() > 1 / 6 or reading is None:
                        wait = LATE_S * (0.5 + 0.5 * math.sin(sway + clock.now * 0.9)) + bad.uniform(-0.01, 0.01) if slow_net else 0.0
                        now = pic.draw(car, route, near)
                        coming.append((clock.now + max(0.0, wait), now.copy() if slow_net else now,
                                       (copy.copy(car), [copy.copy(o) for o in there], clock.now)))
                    if coming and (coming[0][0] <= clock.now or reading is None):
                        while len(coming) > 1 and coming[1][0] <= clock.now:
                            coming.popleft()  # only the newest one counts
                        _, frame, shown = coming.popleft()
                        a._frame_t = clock.now
                        reading = a.gps.analyze(frame, clock.now)
                        compass = (a.compass.analyze(frame, clock.now) if compass is None or a._needs_compass(reading)
                                   else a.compass.again(compass))
                a._apply(reading, compass, False, frame)
                s = a.pad.state
                late.append((clock.now + delay, s.lx, s.rt, s.lt))
            while len(late) > 1 and late[1][0] <= clock.now:
                late.popleft()
            _, steer, gas, brake = late[0]
            car.move(dt, steer, gas, brake, GAME.stick_dead_zone)
            braked += brake > 0.3
            step, clock.now = step + 1, clock.now + dt
            first = max(0, near - 3)
            near = first + int(np.argmin(np.hypot(*(points[first:near + 12] - (car.x, car.y)).T)))
            x, y, way = route.at(near, 0.0)
            off.append((car.x - x) * math.cos(way) - (car.y - y) * math.sin(way))
            stick.append(steer)
            while plans and near >= plans[0][0]:
                there.append(appear(plans.pop(0)[1], near, car.speed, rng))
            for o in there:
                o.move(dt, route)
                gap = room(car, *o.where(route), o.kind)
                if gap < 0:
                    crashes.append(o.plan)
                    o.gone, car.speed = True, 0.3 * car.speed
                    close.pop(id(o), None)
                elif gap < NEAR_MISS and car.speed > 3:
                    close[id(o)] = gap
            for o in there:
                if o.gone and close.pop(id(o), None) is not None:
                    misses += 1
            there[:] = [o for o in there if not o.gone and o.s > near - 40]
        misses += len(close)
        used = step * dt
        moved = np.abs(np.diff(stick)).sum() / used
        return {"seed": seed, "road": parts, "off": float(np.sqrt(np.mean(np.square(off)))),
                "most": float(np.abs(off).max()), "stick": float(moved), "crashes": crashes, "misses": misses, "braked": braked * dt,
                "time": used, "goal": near >= route.goal}
    finally:
        for m, before in clocks.items():
            m.time = before


def _job(args: tuple) -> dict:
    cv2.setNumThreads(1)  # one drive per processor
    seed, options = args
    return drive(seed, **options)


def drives(seeds, workers: int = 0, **options) -> list[dict]:
    workers = workers or max(1, min(len(seeds), (os.cpu_count() or 2) // 2))
    jobs = [(s, options) for s in seeds]
    if workers == 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_job, jobs))


HEAD = f"{'':>14}{'off route':>10}{'most':>7}{'stick/s':>9}{'crashes':>9}{'near miss':>11}{'time':>8}{'goal':>6}"


def summary(name: str, results: list[dict]) -> str:
    def mean(key):
        return float(np.mean([r[key] for r in results]))

    return (f"{name:>14}{mean('off'):>8.2f} m{max(r['most'] for r in results):>5.1f} m{mean('stick'):>9.2f}"
            f"{sum(len(r['crashes']) for r in results):>9}{sum(r['misses'] for r in results):>11}{mean('time'):>6.0f} s"
            f"{sum(r['goal'] for r in results):>6}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--first", type=int, default=1, help="number of the first drive")
    p.add_argument("--rate", type=float, default=30, help="pictures per second")
    p.add_argument("--delay", type=float, default=100, help="ms from the picture to the car, 0-200")
    p.add_argument("--known", type=float, help="ms that Leonida is told; the same if left out, 0 = no prediction")
    p.add_argument("--speed", type=float, default=0.8, help="0-1, as the AI would choose it")
    p.add_argument("--no-traffic", action="store_true")
    p.add_argument("--workers", type=int, default=0, help="processes; 0 = half of the processors")
    p.add_argument("--in", dest="condition", choices=CONDITIONS, default="clear", help="weather and picture")
    p.add_argument("--each", action="store_true", help="a line for every drive")
    o = p.parse_args()
    t = real_time.perf_counter()
    got = drives(range(o.first, o.first + o.runs), o.workers, rate=o.rate, delay=o.delay / 1000,
                 known=None if o.known is None else o.known / 1000, speed=o.speed, traffic=not o.no_traffic, condition=o.condition)
    print(HEAD)
    if o.each:
        for r in got:
            print(summary(f"drive {r['seed']}", [r]), " ", ", ".join(r["road"]))
    print(summary(f"{len(got)} drives", got))
    hits = Counter(plan for r in got for plan in r["crashes"])
    if hits:
        print("Crashes with:", ", ".join(f"{plan} {n}" for plan, n in hits.most_common()))
    print(f"{o.condition}, {o.rate:g} pictures/s, {o.delay:g} ms delay. Took {real_time.perf_counter() - t:.0f} s.")


if __name__ == "__main__":
    main()
