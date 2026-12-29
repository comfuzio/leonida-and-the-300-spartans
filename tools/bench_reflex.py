"""How long the fast reflexes take on this computer. No console, controller or AI is used.

    python tools/bench_reflex.py                 # pictures drawn here
    python tools/bench_reflex.py FOLDER          # your own pictures (.jpg, .png), in the order of their names
    python tools/bench_reflex.py --rate 30       # pictures per second that the pretended capture delivers

First every step alone, then the real loop with a pretended capture and a controller that is not plugged in.
A folder of a Lab recording works too: its pictures are in ``frames``. Takes about 40 seconds.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from agent import Agent, AgentConfig, Callbacks  # noqa: E402
from capture import resize_max_width  # noqa: E402
from claude_brain import BrainResult, Decision, Usage  # noqa: E402
from controller import Controller  # noqa: E402
from looming import Looming  # noqa: E402
from newest import Newest  # noqa: E402
from profiles import GAME_PROFILES  # noqa: E402
from reflex_timing import NAMES, summary  # noqa: E402
from traffic import Detector  # noqa: E402
from vision_gps import CompassTracker, GpsTracker, StuckDetector, draw_overlay  # noqa: E402

GAME = GAME_PROFILES["gta_vi"]
TEAL = (215, 190, 10)


def drawn(n: int = 48, size: tuple[int, int] = (1024, 576)) -> list[np.ndarray]:
    """A plain scene with GTA VI's minimap, a bending route and the compass bar."""
    w, h = size
    rng = np.random.default_rng(1)
    ground = cv2.resize(rng.integers(40, 120, (h // 8, w // 8 + n, 3), np.uint8), (w + 8 * n, h))
    (x0, y0, x1, y1), (ax, ay) = GAME.minimap_roi, GAME.minimap_center
    out = []
    for i in range(n):
        img = ground[:, 8 * i:8 * i + w].copy()
        cv2.rectangle(img, (round(x0 * w), round(y0 * h)), (round(x1 * w), round(y1 * h)), (110, 125, 115), -1)
        px, py = round((x0 + ax * (x1 - x0)) * w), round((y0 + ay * (y1 - y0)) * h)
        bend = 40 * math.sin(i / 6)
        cv2.polylines(img, [np.int32([(px, py - 8), (px, py - 25), (px + bend, py - 60)])], False, TEAL, 5)
        for x, y in ((px, py), (w // 2, round(0.034 * h))):  # the two arrows
            cv2.circle(img, (x, y), 6, (15, 15, 15), -1)
            cv2.circle(img, (x, y), 2, (255, 255, 255), -1)
        out.append(img)
    return out


def load(folder: Path) -> list[np.ndarray]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pictures = [cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR) for p in files[:240]]
    return [resize_max_width(p) for p in pictures if p is not None]


def timed(step, pictures: list[np.ndarray], seconds: float) -> list[float]:
    """The step on every picture, again and again until the time is up; the first round only warms up."""
    for p in pictures[:5]:
        step(p)
    took, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        for p in pictures:
            t = time.perf_counter()
            step(p)
            took.append(time.perf_counter() - t)
            if time.perf_counter() > end:
                break
    return took


def steps(pictures: list[np.ndarray], seconds: float) -> dict[str, list[float]]:
    minimap, compass = GAME.vision()
    gps, bar, stuck, eyes, growing = GpsTracker(minimap), CompassTracker(compass), StuckDetector(), Detector(), Looming()
    last = {}

    def route(p):
        last["r"] = gps.analyze(p)

    def pins(p):
        last["c"] = bar.analyze(p)

    result = {}
    for name, step in (("Minimap route", route), ("Compass", pins),
                       ("Stuck check", lambda p: stuck.update(p, True, last["r"].roi_px, last["r"].center_px)),
                       ("Preview overlay", lambda p: draw_overlay(p, last["r"], last["c"])),
                       ("Car recognition", lambda p: eyes(p, last["r"].roi_px)),
                       ("Something comes closer", lambda p: growing.see(p, 0.5, 0.55, time.monotonic()))):
        result[name] = timed(step, pictures, seconds)
    return result


class PretendCapture:
    """Delivers a new picture ``rate`` times a second from a thread of its own, like a window capture does."""

    source_name, backend, error, crop, in_front = "bench", "pretended", None, (0.0, 0.0, 1.0, 1.0), True

    def __init__(self, pictures: list[np.ndarray], rate: float) -> None:
        self.pictures, self.rate, self.frame_t = pictures, rate, 0.0
        self._newest, self._stop = Newest(1000), threading.Event()
        self._newest.put(pictures[0], time.monotonic())
        threading.Thread(target=self._deliver, daemon=True).start()

    def _deliver(self) -> None:
        start, n = time.monotonic(), 0
        while not self._stop.is_set():
            n += 1
            time.sleep(max(0.0, start + n / self.rate - time.monotonic()))
            self._newest.put(self.pictures[n % len(self.pictures)], time.monotonic())

    def grab(self) -> np.ndarray:
        frame, self.frame_t = self._newest.get()
        return frame

    def wait_new(self, timeout: float) -> bool:
        return self._newest.wait(self.frame_t, timeout)

    def wake(self) -> None:
        self._newest.wake()

    def close(self) -> None:
        self._stop.set()


class PretendAI:
    provider, model = "claude", "bench"

    def __init__(self) -> None:
        self.usage = Usage()

    def decide(self, *_args, **_kw) -> BrainResult:
        d = Decision(observation="", reasoning="", action="follow_gps", button="none", hold_seconds=1, speed=0.8,
                     stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5, progress_note="", target_status="working",
                     pickups_seen=[], trophies_seen=[], needs_seen=[], hazards_seen=[])
        return BrainResult(d, 0.0, 0.0, 0, 0, "bench")


def loop(pictures: list[np.ndarray], rate: float, seconds: float) -> tuple[dict[str, list[float]], float, float]:
    """The real loop. -> (times by name, pictures used per second, processor cores used)"""
    pad = Controller(dry_run=True)
    pad.dry_run = False  # nothing is plugged in; this only makes the loop do all its work
    minimap, compass = GAME.vision()
    cfg = AgentConfig(objective="bench", minimap=minimap, compass=compass, keep_distance=True, repeat_learned=False,
                      auto_unstuck=False, autodrive_available=False)
    ready = threading.Event()
    agent = Agent(cfg, pad, PretendAI(), None,
                  Callbacks(stats=lambda s: s["action"] == "follow_gps" and ready.set()),
                  capture=PretendCapture(pictures, rate))
    kept: dict[str, list[float]] = {n: [] for n in NAMES}
    add = agent.timing.add
    agent.timing.add = lambda name, s: (kept[name].append(s), add(name, s))
    agent.start()
    ready.wait(10)
    time.sleep(1.0)  # the car recognition loads its model
    for v in kept.values():
        v.clear()
    cpu, t = time.process_time(), time.monotonic()
    time.sleep(seconds)
    took = time.monotonic() - t
    result = kept, len(kept["pad"]) / took, (time.process_time() - cpu) / took
    agent.stop()
    return result


def table(rows: dict[str, list[float]]) -> None:
    print(f"{'Step':<30}{'Median':>10}{'p95':>10}{'Count':>9}")
    for name, took in rows.items():
        if took:
            print(f"{name:<30}{summary(took)[0] * 1000:>7.1f} ms{summary(took)[1] * 1000:>7.1f} ms{len(took):>9}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path)
    ap.add_argument("--rate", type=float, default=60.0, help="pictures per second for the loop (default 60)")
    ap.add_argument("--seconds", type=float, default=40.0, help="time for everything (default 40, at most 55)")
    a = ap.parse_args()
    pictures = drawn() if a.folder is None else load(a.folder)
    if not pictures:
        print(f"No pictures (.jpg, .png) in {a.folder}")
        return 1
    h, w = pictures[0].shape[:2]
    print(f"{len(pictures)} {'drawn ' if a.folder is None else ''}pictures, {w}x{h}\n")
    budget = max(4.0, min(55.0, a.seconds)) - 3.0
    table(steps(pictures, budget / 2 / 6))
    times, used, cpu = loop(pictures, a.rate, budget / 2)
    print(f"\nThe loop at {a.rate:g} pictures/s: {used:.0f} of them used, {cpu:.2f} processor cores")
    table({NAMES[n]: v for n, v in times.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
