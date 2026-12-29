"""Eight hours without a break in about a minute: the agent's real loop on a clock that is moved by hand.

    python tools/long_run.py                    8 hours, seed 1
    python tools/long_run.py --hours 2 --seed 5

Real: agent.py with its loop and both worker threads, controller.py with its timers, learned.py, progress.py,
reports.py, footage.py and the session log, all in a temporary folder. Pretended: the camera (drawn pictures), the
driver library below controller.py, the AI (random but repeatable answers out of all actions, some failed calls) and
the car recognition. No game, no controller, no network.

Lost pictures, black and frozen ones, a driver that fails, police, somebody who grabs the character, pauses, the
emergency key, the player's own controller, a game in the background and an AI without network come at random.
The table shows what is in use after every hour: what grows from hour to hour is a leak.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import logging
import os
import sys
import tempfile
import threading
import time as real_time
import tracemalloc
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
from typing import get_args

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "sim"), str(HERE.parent)]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import controller as controller_mod  # noqa: E402
import foot  # noqa: E402
import reflex_timing  # noqa: E402
import vision_gps  # noqa: E402
from agent import Agent, AgentConfig, Callbacks  # noqa: E402
from claude_brain import Action, BrainResult, Button, Decision, Usage, clamp_decision  # noqa: E402
from controller import BUTTONS, Controller, PadState  # noqa: E402
from crashlog import SessionLog  # noqa: E402
from defence import WANTED_BAR, _icon  # noqa: E402
from footage import FootageRecorder  # noqa: E402
from learned import LearnedSteps  # noqa: E402
from missions import MissionQueue, Target  # noqa: E402
from picture import GAME, OWN, Picture  # noqa: E402
from progress import ProgressStore  # noqa: E402
from reports import SessionRecorder  # noqa: E402
from world import OwnCar, Route, bend  # noqa: E402

ACTIONS, PRESSES = get_args(Action), get_args(Button)
AXES = ("lx", "ly", "rx", "ry", "lt", "rt")


class Clock:
    """Stands where a module has its ``time``."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(real_time, name)


class Driver:
    """Stands where controller.py has the vgamepad library, and knows what the game would see."""

    XUSB_BUTTON = NS(**{attr: name for name, attr in BUTTONS.items()})

    def __init__(self, clock) -> None:
        self.clock, self.broken = clock, False
        self.axes, self.buttons = dict.fromkeys(AXES, 0.0), set()  # what the driver took last
        self.since: dict[str, float] = {}
        self.longest: dict[str, float] = {}  # button -> longest press in seconds
        self.after = lambda: None  # called after every update

    def VX360Gamepad(self):  # noqa: N802 - vgamepad's name
        return _Gamepad(self)

    def held(self) -> dict:
        return {**{k: v for k, v in self.axes.items() if v}, **{b: 1 for b in self.buttons}}

    def take(self, axes: dict, buttons: set) -> None:
        if self.broken:
            raise OSError("VIGEM_ERROR_BUS_NOT_FOUND")
        now = self.clock.monotonic()
        for b in buttons - self.buttons:
            self.since[b] = now
        for b in self.buttons - buttons:
            self.longest[b] = max(self.longest.get(b, 0.0), now - self.since[b])
        self.axes, self.buttons = dict(axes), set(buttons)
        self.after()


class _Gamepad:
    def __init__(self, driver: Driver) -> None:
        self.driver, self.axes, self.buttons = driver, dict.fromkeys(AXES, 0.0), set()

    def left_joystick_float(self, x_value_float, y_value_float):
        self.axes.update(lx=x_value_float, ly=y_value_float)

    def right_joystick_float(self, x_value_float, y_value_float):
        self.axes.update(rx=x_value_float, ry=y_value_float)

    def left_trigger_float(self, value_float):
        self.axes["lt"] = value_float

    def right_trigger_float(self, value_float):
        self.axes["rt"] = value_float

    def press_button(self, button):
        self.buttons.add(button)

    def release_button(self, button):
        self.buttons.discard(button)

    def reset(self):
        self.axes, self.buttons = dict.fromkeys(AXES, 0.0), set()

    def update(self):
        self.driver.take(self.axes, self.buttons)


class Later:
    """An answer that is there a while later on the pretended clock."""

    def __init__(self, clock, ready: float, future) -> None:
        self.clock, self.ready, self.future = clock, ready, future

    def done(self) -> bool:
        return self.clock.now >= self.ready

    def result(self):
        return self.future.result()

    def add_done_callback(self, _then) -> None:
        pass


class Pool:
    """The agent's own worker thread does the work; only the waiting time is pretended."""

    def __init__(self, clock, real, seconds) -> None:
        self.clock, self.real, self.seconds = clock, real, seconds

    def submit(self, fn, *args) -> Later:
        f = self.real.submit(fn, *args)
        f.exception()  # wait for it
        return Later(self.clock, self.clock.now + self.seconds(), f)

    def shutdown(self, **kw) -> None:
        self.real.shutdown(**kw)


class Stop:
    """The agent's stop event: waiting moves the clock."""

    def __init__(self, clock, pause) -> None:
        self.clock, self.pause, self.flag = clock, pause, False

    def set(self) -> None:
        self.flag = True

    def clear(self) -> None:
        self.flag = False

    def is_set(self) -> bool:
        return self.flag

    def wait(self, seconds: float) -> bool:
        if not self.flag:
            self.clock.now += self.pause(seconds)
        return self.flag


def decision(**kw) -> Decision:
    return Decision(**{**dict(
        observation="the road ahead is clear", reasoning="towards the goal", action="wait", button="none",
        hold_seconds=1, speed=0.8, stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5, progress_note="going on",
        target_status="working", pickups_seen=[], trophies_seen=[], needs_seen=[], hazards_seen=[]), **kw})


class Moving(vision_gps.StuckDetector):
    """With the gas on the car always gets somewhere: the few drawn pictures do not show how far."""

    moving = True


class Brain:
    """Answers at random, and counts like the real one. ``answer(self)`` -> Decision, None (failed) or an exception."""

    provider, model, currency, price = "claude", "pretended", "$", 0.004

    def __init__(self, answer, clock) -> None:
        self.usage, self.answer, self.clock, self.asked = Usage(), answer, clock, []

    def decide(self, _jpeg, _objective, _guide, telemetry, _history) -> BrainResult:
        self.asked.append(self.clock.now)
        d = self.answer(self)
        if isinstance(d, Exception):
            raise d
        if d is None:
            return BrainResult(None, 0.1, 0.0, 0, 0, "", "Connection error: pretended")
        self.usage.calls += 1
        self.usage.cost_usd += self.price
        self.usage.input_tokens += 3000
        self.usage.output_tokens += 200
        return BrainResult(clamp_decision(d), 2.0, self.price, 3000, 200, self.model)


@lru_cache(maxsize=1)
def pictures(seed: int) -> dict:
    """A drive on a straight road, and the same with what may happen on it."""
    rng = np.random.default_rng(seed)
    pic, route = Picture(rng), Route(bend([(200, 0), (130, 0)]))
    road = []
    for i in range(16):
        car = OwnCar(*route.at(1.0 + 3 * i, 0.0))
        f = pic.draw(car, route, 1 + 3 * i).copy()
        sky = f[:200]
        sky[(sky == 70).all(2)] = (190, 160, 140)  # else all is one grey, like washed-out black bars
        f[200:400, 100:900] = cv2.resize(rng.integers(40, 200, (10, 40, 3), np.uint8), (800, 200))
        road.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))
    h, w = road[0].shape[:2]
    x0, y0, x1, y1 = WANTED_BAR
    police, grabbed, bars = [], [], []
    icon = cv2.cvtColor(_icon().astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i, f in enumerate(road):
        p = f.copy()
        p[int(y0 * h):int(y1 * h) + 1, int(x0 * w):int(x1 * w)] = ((68, 58, 215), (225, 96, 38))[i % 2]
        police.append(p)
        g = cv2.resize(f, (1024, 576))  # as wide as defence.py looks at it, else the small icon is a blur
        h, w = g.shape[:2]
        g[int(0.45 * h):int(0.45 * h) + icon.shape[0], int(0.52 * w):int(0.52 * w) + icon.shape[1]] = icon
        grabbed.append(g)
        h, w = f.shape[:2]
        b = f.copy()
        b[:int(0.055 * h)] = b[int(0.945 * h):] = 0
        bars.append(b)
    return {"road": road, "police": police, "grabbed": grabbed, "bars": bars, "black": [np.zeros_like(road[0])]}


class Sim:
    """One run. ``answer``: see ``Brain``; ``each(sim)`` is called with every picture and may do anything."""

    source_name, backend, error, crop = "Pretended", "fake", None, (0.0, 0.0, 1.0, 1.0)

    def __init__(self, folder: Path, answer, each=lambda sim: None, seed: int = 1, coarse: bool = False,
                 footage: bool = False, targets=(), **cfg) -> None:
        self.rng = np.random.default_rng(seed)
        self.clock, self.each, self.coarse, self.folder = Clock(), each, coarse, folder
        self.shown, self.pictures, self.n = "road", pictures(seed), 0
        self.frame_t, self.in_front, self.bars_until, self.left_since = 0.0, True, 0.0, None
        self.logs: list[str] = []
        self.keep_logs = not coarse
        self.log = SessionLog(folder / "session.log")
        parts = [sys.modules[c.__module__] for c in Agent.__mro__ if c is not object]  # the agent's methods are in several files
        self._patched = [(m, m.time) for m in (*parts, controller_mod, foot, reflex_timing, vision_gps)]
        self._vg, self._retry = controller_mod.vg, (controller_mod.RETRY_S, controller_mod.RETRY_MAX_S)
        for m, _ in self._patched:
            m.time = self.clock
        controller_mod.RETRY_S = controller_mod.RETRY_MAX_S = 0.002  # its thread waits on the real clock
        self.driver = controller_mod.vg = Driver(self.clock)
        self.pad = Controller()
        self.brain = Brain(answer, self.clock)
        self.store = ProgressStore(folder / "progress.json")
        self.recorder = SessionRecorder(folder=folder / "report")
        self.learned = LearnedSteps(folder / "learned.db")
        self.copilot = NS(player_has_control=False)
        self.vision = GAME.vision()
        config = dict(objective="drive around", game=GAME.search_name, game_window=True, minimap=self.vision[0],
                      compass=self.vision[1], stick_dead_zone=GAME.stick_dead_zone, struggle_button="X",
                      run_button=GAME.run_button, autodrive_bars=True, autodrive_faster=2, wheelie=True, scan=True, couple=True, workout=True,
                      keep_distance=True, stream_delay_s=0.1)
        self.a = a = Agent(AgentConfig(**{**config, **cfg}), self.pad, self.brain, None,
                           Callbacks(log=self.say), capture=self, store=self.store, recorder=self.recorder,
                           queue=MissionQueue(list(targets)) if targets else None, learned=self.learned,
                           copilot=self.copilot,
                           footage=FootageRecorder({"model": "pretended"}, folder / "footage") if footage else None)
        a._thread = threading.current_thread()  # the loop runs here, so ``a.stop()`` from ``each`` must not wait for it
        a._stop = Stop(self.clock, self._pause)
        a._pool = Pool(self.clock, a._pool, lambda: self.rng.uniform(1.0, 5.0))
        a._look_pool = Pool(self.clock, a._look_pool, lambda: 0.015)
        a.stuck = Moving()
        a._eyes = lambda _frame, _hide: [OWN]
        a._looming = NS(see=lambda *_: 0.0)
        # Reading the picture is most of the work, and keeps nothing between two pictures but numbers.
        for reader in (a.gps, a.compass):
            reader.analyze = self._now_and_then(reader.analyze, reader.again)
        a.timing = reflex_timing.ReflexTiming(self.clock.monotonic)

    def _now_and_then(self, analyze, again):
        last = NS(n=-100, reading=None, size=None)

        def read(frame, *args):
            if self.n - last.n >= 6 or last.size != frame.shape:
                last.n, last.size, last.reading = self.n, frame.shape, analyze(frame, *args)
            else:
                last.reading = again(last.reading)
            return last.reading
        return read

    def say(self, text: str) -> None:
        self.log.write(text)
        if self.keep_logs:
            self.logs.append(text)
        elif "loop crashed" in text or "ERROR" in text:
            self.logs.append(text)

    def _pause(self, seconds: float) -> float:
        """Small steps while buttons are pressed in a rhythm; otherwise larger ones, to save time."""
        a = self.a
        if not self.coarse:
            return max(seconds, 0.02)
        busy = (a._macro or a._macro_held or a.scan is not None or self.pad._release_at or a.danger.held
                or a.ride is not None or (a.action in ("fight", "talk", "reps", "approach")
                                          and self.clock.now < a._action_until))
        return max(seconds, 0.2 if busy else 2.5)

    # ------------------------------------------------------------------ the camera
    def grab(self):
        self.n += 1
        self.each(self)
        now = self.clock.now
        if {"DPAD_DOWN", "START"} <= self.driver.buttons:  # the cinematic camera, until it ends by itself
            self.bars_until = now + self.rng.uniform(5, 400)
        shown = "bars" if self.shown == "road" and now < self.bars_until else self.shown
        if shown == "gone":
            return None
        if shown != "frozen":
            self.frame_t = now
            self.frame = self.pictures[shown][self.n % len(self.pictures[shown])]
        return self.frame

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------ running it
    def run(self) -> None:
        """Until something calls ``a.stop()``."""
        if self.a.queue is not None:
            self.a._activate_next()
        self.a._run()

    def close_all(self) -> None:
        try:
            self.a.stop()
            self.pad.close()
            self.learned.close()
            self.log.close()
        finally:
            for m, before in self._patched:
                m.time = before
            controller_mod.vg = self._vg
            controller_mod.RETRY_S, controller_mod.RETRY_MAX_S = self._retry


def open_handles() -> int:
    if sys.platform == "win32":
        n = ctypes.c_ulong()
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessHandleCount(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(n))
        return n.value
    return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else -1


def sizes(a: Agent) -> dict[str, int]:
    """Length of everything the agent keeps."""
    out = {}
    for owner in (a, a.timing, a.traffic, a.danger, a.steer, a.look, a.gps, a.compass, a.stuck, a.turn_round, a._ahead):
        for name, v in vars(owner).items():
            if isinstance(v, (list, dict, set, tuple)) or type(v).__name__ == "deque":
                out[f"{type(owner).__name__}.{name}"] = len(v)
    out.update({f"timing {k}": len(v) for k, v in a.timing._seen.items()})
    return out


class Trouble:
    """What goes wrong during the hours, one thing at a time, and what must hold meanwhile."""

    KINDS = ("gone", "black", "frozen", "police", "grabbed", "pause", "emergency", "player", "driver", "behind", "offline")

    def __init__(self, rng) -> None:
        self.rng, self.kind, self.until, self.next, self.began = rng, None, 0.0, 1060.0, 0.0
        self.count = dict.fromkeys(self.KINDS, 0)
        self.wrong: list[str] = []

    def __call__(self, sim: Sim) -> None:
        now, a = sim.clock.now, sim.a
        if self.kind is None:
            if now >= self.next:
                self.kind = str(self.rng.choice(self.KINDS))
                self.count[self.kind] += 1
                self.began, self.until = now, now + self.rng.uniform(1, 90)
                self._change(sim, True)
            return
        k = self.kind
        quiet = k in ("pause", "emergency", "behind") or (k == "black" and now - self.began > 4) or (
            k == "gone" and now - self.began > 1)
        if quiet and now > self.began + 1 and sim.driver.held():
            self.wrong.append(f"{k}: {sim.driver.held()} pressed")
        if k == "player":
            sim.pad.set_state(PadState(lx=float(self.rng.uniform(-1, 1)), rt=1.0, buttons={"A"}))
        if now >= self.until:
            self._change(sim, False)
            self.kind, self.next = None, now + self.rng.uniform(20, 240)
        if a.paused and k not in ("pause", "emergency"):  # a finished goal pauses it
            a.set_paused(False)

    def _change(self, sim: Sim, on: bool) -> None:
        k, a = self.kind, sim.a
        if k in ("gone", "black", "frozen", "police", "grabbed"):
            sim.shown = k if on else "road"
        elif k == "pause":
            a.set_paused(on)
        elif k == "emergency":
            a.emergency() if on else a.set_paused(False)
        elif k == "player":
            sim.copilot.player_has_control = on
            sim.pad.set_state(PadState())
        elif k == "behind":
            sim.in_front = not on
        elif k == "driver":
            sim.driver.broken = on
            end = real_time.monotonic() + 5
            while not on and sim.pad.lost and real_time.monotonic() < end:
                real_time.sleep(0.001)
            if not on and sim.pad.lost:
                self.wrong.append("the controller did not come back")


def random_answer(rng, trouble: Trouble):
    def answer(brain: Brain):
        if trouble.kind == "offline":
            return None
        if rng.random() < 0.01:
            return RuntimeError("pretended")
        x, y = rng.uniform(-1, 1, 2)
        some = rng.random()
        return decision(
            action=str(rng.choice(ACTIONS[:-1])), button=str(rng.choice(PRESSES)), hold_seconds=float(rng.uniform(0.3, 15)),
            speed=float(rng.uniform(0.2, 1)), stick_x=float(x), stick_y=float(y), zoom=float(x),
            target_status="collected_now" if some < 0.02 else "not_here" if some < 0.04 else "working",
            pickups_seen=[f"Letter Scrap #{rng.integers(1, 50)}"] if some > 0.97 else [],
            hazards_seen=["hostile_npc"] if some > 0.9 else [])
    return answer


def long_run(folder: Path, hours: float = 8.0, seed: int = 1, rows: int = 8, memory: bool = True, **cfg) -> dict:
    """-> what was in use after every part of the time, and what went wrong."""
    rng = np.random.default_rng(seed)
    trouble, table = Trouble(rng), []
    end, part = 1000.0 + hours * 3600, hours * 3600 / rows
    seen = NS(next=1000.0 + part)
    actions: dict[str, int] = {}

    def each(sim: Sim) -> None:
        trouble(sim)
        a, now = sim.a, sim.clock.now
        actions[a.action] = actions.get(a.action, 0) + 1
        if now < seen.next:
            return
        seen.next += part
        gc.collect()
        table.append({
            "hours": (now - 1000) / 3600, "objects": len(gc.get_objects()),
            "MB": tracemalloc.get_traced_memory()[0] / 1e6 if memory else 0.0,
            "threads": threading.active_count(), "handles": open_handles(),
            "log kB": sum(p.stat().st_size for p in folder.glob("session*.log")) / 1e3,
            "calls": len(sim.brain.asked), "events": len(sim.recorder.events), "sizes": sizes(a)})
        if now >= end:
            a.stop()

    targets = [Target(f"collect scrap {i}", f"Scrap {i}") for i in range(2000)]
    sim = Sim(folder, random_answer(rng, trouble), each, seed, coarse=True, targets=targets, **cfg)
    if memory:
        tracemalloc.start()
    t = real_time.perf_counter()
    try:
        sim.run()
        held = sim.driver.held()
        return {"table": table, "wrong": trouble.wrong, "crashed": sim.logs, "held": held, "trouble": trouble.count,
                "actions": actions, "longest": dict(sorted(sim.driver.longest.items())), "rounds": sim.n,
                "took": real_time.perf_counter() - t}
    finally:
        if memory:
            tracemalloc.stop()
        sim.close_all()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--footage", action="store_true", help="also record footage for the Lab, as the app can")
    p.add_argument("--no-memory", action="store_true", help="do not measure the memory: faster")
    o = p.parse_args()
    logging.getLogger().addHandler(logging.NullHandler())  # what matters is counted below
    logging.getLogger("agent").addHandler(logging.StreamHandler())  # ... but say where the loop crashed
    logging.getLogger("agent").setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory(prefix="leonida-") as folder:
        r = long_run(Path(folder), o.hours, o.seed, memory=not o.no_memory, footage=o.footage)
        disk = sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6
    if len(r["table"]) < 2:
        print("WRONG: it ended too early: " + "; ".join(r["wrong"] + r["crashed"]))
        return 1
    names = [n for n in r["table"][0] if n != "sizes"]
    print("".join(f"{n:>10}" for n in names))
    for row in r["table"]:
        print("".join(f"{row[n]:>10.1f}" if isinstance(row[n], float) else f"{row[n]:>10}" for n in names))
    first, last = r["table"][0]["sizes"], r["table"][-1]["sizes"]
    print("Lists that got longer:", ", ".join(f"{k} {first.get(k, 0)} -> {v}" for k, v in last.items()
                                              if v > first.get(k, 0) + 5) or "none")
    print("Trouble:", ", ".join(f"{k} {n}" for k, n in r["trouble"].items()))
    print("Rounds with each action:", ", ".join(f"{k} {n}" for k, n in sorted(r["actions"].items())))
    print("Longest press in seconds:", ", ".join(f"{k} {s:.1f}" for k, s in r["longest"].items()))
    print(f"On the disk: {disk:.1f} MB. {r['rounds']} rounds in {r['took']:.0f} s.")
    bad = r["wrong"] + r["crashed"] + ([f"still pressed after Stop: {r['held']}"] if r["held"] else [])
    print("WRONG: " + "; ".join(bad[:10]) if bad else "Nothing went wrong, nothing stayed pressed.")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
