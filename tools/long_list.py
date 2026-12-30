"""A list of goals without AI for hours, in the pretended town of the tests, with planned trouble. No game, no controller.

    python tools/long_list.py                 eight simulated hours, one in each of eight processes at the same time
    python tools/long_list.py --hours 1 --parts 1 --seed 3

The list is "go to my marker", "go to the nearest gym" and "save my game", again and again. Now and then the picture goes
away or turns black, the controller is gone, the police come, a menu opens late, a phone rings, a car stands in the way, or
the player takes over. Somebody then closes the pause menu and presses Resume, as a player would.

What must hold: a moment after every trouble that stops Leonida nothing is pressed any more, the wrong save is never
written, and memory, open files and threads stay as they were.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tools")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import night  # noqa: E402
import test_savegame  # noqa: E402
from capture import resize_max_width  # noqa: E402
from controller import PadState  # noqa: E402
from goal_list import GoalList, Step  # noqa: E402
from goals import understand  # noqa: E402
from long_run import open_handles, sizes  # noqa: E402
from test_goals import GTA, MARKER, MapTown  # noqa: E402
from test_traffic import seen as car_ahead  # noqa: E402

LIST = ("Go to my marker", "Go to the nearest gym", "Save my game")
# These stop the list and let go of everything ...
STOPS = ("gone", "black", "controller", "police", "player")
# ... and these must not leave a button pressed either, but the list goes on by itself or tries again.
OTHERS = ("late", "call", "blocked", "short gap", "pause")
KINDS = STOPS + OTHERS
SLOW_S = (0.8, 2.5)  # a menu that opens late


class NightTown(MapTown):
    """The street with a map, a pause menu, and everything that goes wrong."""

    def __init__(self, folder: Path, goals: GoalList, rng, each, kinds=KINDS, first: float = 40.0) -> None:
        self.menu, self.queue, self.pressed_now = test_savegame.Menu(), [], set()
        self.kinds, self.trouble, self.until, self.next = kinds, None, 0.0, 1000.0 + first
        self.count = dict.fromkeys(KINDS, 0)
        self.wrong: list[str] = []
        self.saves, self.last, self.resume_t, self.began = 0, None, None, 0.0
        self.seen_each = each
        super().__init__(folder, MARKER, each=lambda _t: None, road=((60, 0), (100, 0)), save_slot=test_savegame.OURS,
                         struggle_button="X", fps=12.0)
        self.each, self.rng = NightTown.watch, rng
        self.a.goals, self.a._understand = goals, lambda text: understand(text, GTA)
        self.start = self.me.x, self.me.y, self.me.way
        self.free_road, self.menu_drawn = self.a._eyes, (None, None)
        self.new_leg()

    def new_leg(self) -> None:
        """A new marker at the end of the same street, and the save has its name again."""
        self.me.x, self.me.y, self.me.way = self.start
        self.me.speed, self.place, self.at_goal = 0.0, 1, False
        self.saves += len(self.menu.saved)
        if any(s != test_savegame.OURS for s in self.menu.saved) or self.menu.deleted:
            self.wrong.append(f"saves: {self.menu.saved} {self.menu.deleted}")
        self.menu = test_savegame.Menu()
        step = self.a.goals.step
        self.game.destination = "a marker" if step is not None and "marker" in step.text else None
        self.game.map = self.game.open = False
        self.foot = step is not None and "Save" in step.text  # the game saves only there

    # ---------------------------------------------------------------- the camera
    def grab(self):
        now, t = set(self.pad.state.buttons), self.clock.now
        late = self.rng.uniform(*SLOW_S) if self.trouble == "late" else 0.0
        self.queue += [(t + late, b) for b in sorted(now - self.pressed_now)]
        self.pressed_now = now
        while self.queue and self.queue[0][0] <= t:
            b = self.queue.pop(0)[1]
            if self.game.map or b == "BACK" and self.menu.at == "game":
                self.game.tap(b)
            elif self.menu.at != "game" or b == "START":
                self.menu.tap(b)
        self.down = now  # MapTown shall not press them once more
        self.watch()
        if self.trouble in ("gone", "short gap") and self.shown == "gone":
            self.world()
            return None
        if self.menu.at != "game":
            self.moved = t  # the world stands still meanwhile
            self.n += 1
            self.frame_t = t
            g = self.menu
            if self.shown == "black":  # also covers a menu
                self.frame = self.pictures["black"][0]
                return self.frame
            key = (g.at, g.t, g.e, g.i, g.answer, tuple(g.slots))
            if key != self.menu_drawn[0]:
                self.menu_drawn = key, resize_max_width(g.picture())
            self.frame = self.menu_drawn[1]
        else:
            self.each, each = lambda _t: None, self.each  # it has been called
            try:
                f = super().grab()
            finally:
                self.each = each
            if self.shown == "black":
                self.frame = f = self.pictures["black"][0]
            if self.trouble == "call" and self.shown == "road" and not self.game.map:
                f = f.copy()
                h, w = f.shape[:2]
                cv2.rectangle(f, (int(0.78 * w), int(0.45 * h)), (int(0.92 * w), int(0.97 * h)), (40, 38, 36), -1)
                cv2.putText(f, "Incoming call", (int(0.79 * w), int(0.55 * h)), (240, 240, 240), cv2.FontFace("sans"), 14)
                self.frame = f
        return self.frame

    # ---------------------------------------------------------------- what happens
    def watch(self) -> None:
        t, a = self.clock.now, self.a
        g = a.goals
        if (now_at := (g.run, len(g.history))) != self.last:  # another goal begins
            self.last = now_at
            self.new_leg()
        if self.trouble is None and t >= self.next and not a.paused:
            self.trouble = str(self.rng.choice(self.kinds))
            self.count[self.trouble] += 1
            self.began, self.until = t, t + self.rng.uniform(*{"short gap": (0.5, 4), "call": (5, 25), "late": (30, 60), "gone": (10, 60),
                                                               "black": (22, 60), "controller": (5, 40)}.get(self.trouble, (3, 40)))
            self.change(True)
        elif self.trouble is not None and t >= self.until:
            self.change(False)
            self.trouble, self.next = None, t + self.rng.uniform(20, 90)
        if self.trouble == "police" and (self.menu.at != "game" or self.game.map):
            self.began = t  # nobody sees the bar behind a menu, and the game stands still there
        if self.trouble in STOPS and t > self.began + 25 or a.paused:
            held = self.driver.held()
            if held and self.trouble not in ("player", "controller"):  # nobody can let go of what the driver does not take
                self.wrong.append(f"{self.trouble or 'paused'}: {held} pressed")
        if a.paused:
            self.resume_t = self.resume_t or t + self.rng.uniform(5, 60)
            if self.trouble is None and t >= self.resume_t:
                self.resume_t = None
                self.menu.at, self.game.map = "game", False
                if a.goals.finished:
                    a.goals.start_over()
                self.new_leg()
                a.set_paused(False)
        self.seen_each(self)

    def change(self, on: bool) -> None:
        k = self.trouble
        if k in ("gone", "black", "police", "short gap"):
            self.shown = {"short gap": "gone"}.get(k, k) if on else "road"
        elif k == "player":
            self.copilot.player_has_control = on
            if on:
                self.pad.set_state(PadState(buttons={"A"}))
            else:
                self.pad.set_state(PadState())
        elif k == "blocked":
            self.a._eyes = (lambda _f, _h: [*self.free_road(_f, _h), car_ahead(2.0)]) if on else self.free_road
        elif k == "pause" and on:
            self.a.set_paused(True)
        elif k == "controller":
            self.driver.broken = on
            end = time.monotonic() + 5
            while not on and self.pad.lost and time.monotonic() < end:
                time.sleep(0.001)
            if not on and self.pad.lost:
                self.wrong.append("the controller did not come back")


def memory_mb() -> float:
    """What the process itself has taken."""
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    d = (ctypes.c_size_t * 12)()
    ctypes.cast(d, ctypes.POINTER(ctypes.c_ulong))[0] = ctypes.sizeof(d) - 8  # up to PrivateUsage
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()), d, ctypes.sizeof(d) - 8)
    return d[9] / 1e6


def part(folder: Path, hours: float, seed: int, rows: int = 8, **kw) -> dict:
    """One list for so long -> what was in use, and what went wrong. ``kw``: see ``NightTown``."""
    cv2.setNumThreads(1)
    night.FOLDER, old = folder / "reports", night.FOLDER
    goals = GoalList([Step(t) for t in LIST], rounds=99, file=folder / "goal-list.json")
    goals.begin()
    table, end, step = [], 1000.0 + 3600 * hours, 3600 * hours / rows
    nxt, tries = NS(t=1000.0 + step), NS(ok=0, bad=0, why={})
    seen = NS(n=0, run=None)

    def each(t: NightTown) -> None:
        if len(goals.history) != seen.n or goals.run != seen.run:
            for h in goals.history[seen.n if goals.run == seen.run else 0:]:
                tries.ok, tries.bad = tries.ok + h.ok, tries.bad + (not h.ok)
                if not h.ok:
                    tries.why[h.why] = tries.why.get(h.why, 0) + 1
            seen.n, seen.run = len(goals.history), goals.run
        if t.clock.now < nxt.t:
            return
        nxt.t += step
        gc.collect()
        table.append({"hours": (t.clock.now - 1000) / 3600, "MB": memory_mb(), "objects": len(gc.get_objects()),
                      "threads": threading.active_count(), "names": sorted(t.name for t in threading.enumerate()), "handles": open_handles(), "goals": tries.ok, "sizes": sizes(t.a)})
        if t.clock.now >= end - 1:
            t.a.stop()
    town, began = NightTown(folder, goals, np.random.default_rng(seed), each, **kw), time.perf_counter()
    town.keep_logs = False
    try:
        town.run()
        held = town.driver.held()
        wrong = town.wrong + [x for x in town.logs if "crashed" in x or "ERROR" in x]
        wrong += [f"still pressed after the end: {held}"] if held else []
        return {"table": table, "wrong": wrong, "trouble": town.count, "done": tries.ok, "not": tries.bad, "why": tries.why,
                "saves": town.saves, "rounds": town.n, "calls": town.a.brain.usage.calls, "took": time.perf_counter() - began,
                "report MB": sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6}
    finally:
        town.close_all()
        night.FOLDER = old


def grown(table: list[dict]) -> list[str]:
    """What is larger at the end than after the first quarter, by more than chance."""
    if len(table) < 4:
        return ["it ended too early"]
    a, b, out = table[len(table) // 4], table[-1], []
    for name, more in (("threads", 0), ("handles", 12), ("MB", 40.0), ("objects", 25_000)):
        # A thread may just be at work at the last look (a try to reach the controller): one that stays is there in every look.
        end = min(t[name] for t in table[-max(1, len(table) // 4):]) if name == "threads" else b[name]
        if end > a[name] + more:
            out.append(f"{name} {a[name]:.0f} -> {end:.0f}" + (f" {b['names']}" if name == "threads" else ""))
    return out + [f"{k} {a['sizes'].get(k, 0)} -> {v}" for k, v in b["sizes"].items() if v > a["sizes"].get(k, 0) + 100]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--hours", type=float, default=8.0, help="simulated hours altogether")
    p.add_argument("--parts", type=int, default=8, help="processes at the same time")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--json", action="store_true", help="one part, for the program itself")
    o = p.parse_args()
    if o.json or o.parts <= 1:
        logging.getLogger().addHandler(logging.NullHandler())
        with tempfile.TemporaryDirectory(prefix="leonida-") as d:
            results = [part(Path(d), o.hours, o.seed)]
        if o.json:
            print(json.dumps(results[0]))
            return 0
    else:
        jobs = [subprocess.Popen([sys.executable, __file__, "--json", "--hours", str(o.hours / o.parts), "--seed", str(o.seed + i)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i in range(o.parts)]
        results = []
        for j in jobs:
            out, err = j.communicate()
            results.append(json.loads(out.splitlines()[-1]) if j.returncode == 0 else {"wrong": [err[-600:]], "table": []})
    bad = []
    for i, r in enumerate(results):
        r["grown"] = grown(r["table"])
        bad += [f"part {i + 1}: {x}" for x in r["wrong"][:5] + r["grown"]]
        if r["table"]:
            a, b = r["table"][len(r["table"]) // 4], r["table"][-1]
            print(f"part {i + 1}: {r['done']} goals done, {r['not']} not, {r['saves']} saves, {r['calls']} AI calls; "
                  + ", ".join(f"{k} {a[k]:.0f} -> {b[k]:.0f}" for k in ("MB", "objects", "threads", "handles"))
                  + f"; {r['rounds']} rounds in {r['took']:.0f} s, {r['report MB']:.1f} MB of reports")
    for name in ("trouble", "why"):
        total: dict[str, int] = {}
        for r in results:
            for k, n in r.get(name, {}).items():
                total[k] = total.get(k, 0) + n
        print({"trouble": "Trouble: ", "why": "Not done because: "}[name] + "; ".join(f"{k} {n}" for k, n in sorted(total.items(), key=lambda v: -v[1])))
    print("WRONG: " + "; ".join(bad) if bad else "Nothing went wrong, nothing stayed pressed, nothing grew.")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
