"""Where would the aiming loop fire on real pictures? python tools/range_replay.py <folder with pictures> --kind robbers [--out <folder>]

Looking only: no game, no controller. The recordings are single pictures, too far apart to steer through them. So every picture is held
still, and the loop of range_aim.py turns a pretended camera in it: turned by the stick that was measured in the game, 0.2 to 0.26 s late,
and the loop knows only what range_look.Look reads in the turned picture. Every shot is noted as a place in the real picture. Whether
somebody stands there has to be judged by eye: ``--out`` writes sheets for that. They show the game, so keep them private.

A picture held still is harder than the game in one way (a mistake of the reader stays) and easier in another (nobody moves).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import range_hard as hard  # noqa: E402
from range_aim import Sharpshooter  # noqa: E402
from range_look import AIM_FOCAL, BODY, Look  # noqa: E402
from range_plan import Book  # noqa: E402
from range_targets import HUD, H, W  # noqa: E402
from range_world import alone  # noqa: E402

F = AIM_FOCAL * W
SECONDS = 4.0  # for one picture
CROPS = {"aliens": (164, 2)}  # points of the picture on a sheet, and how many times as large
CROP = (110, 3)  # for the others
DISPLAY = [*HUD, (860, 400, W, H)]


@dataclass
class Shot:
    t: float
    x: float  # place in the picture, 1024 wide
    y: float
    head: bool
    off: tuple[float, float] = (0.0, 0.0)  # right and up from where the reader saw what was aimed at, in halves of a head's width


@dataclass
class Tried:
    name: str
    sure: int = 0  # targets the reader is sure of
    friends: int = 0
    shots: list[Shot] = field(default_factory=list)
    lost: int = 0  # looks in which the turning of the view could not be told
    looks: int = 0


def load(path: Path) -> np.ndarray | None:
    try:  # not cv2.imread: it cannot open paths with other than English letters
        f = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):  # an empty or unreadable file is no picture
        return None
    return f if f is None or f.shape[:2] == (H, W) else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)


class Still:
    """A real picture as something to look around in. Angles are degrees to the right and up from its middle."""

    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.bare = frame.copy()  # the display does not turn along with the view
        for x0, y0, x1, y1 in DISPLAY:
            self.bare[y0:y1, x0:x1] = frame[60:400:7, ::9].reshape(-1, 3).mean(0)
        self.k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])

    def _way(self, yaw: float, pitch: float) -> np.ndarray:
        """From a point of the turned view to one of the picture."""
        a, b = math.radians(yaw), math.radians(pitch)
        up = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])  # y goes down
        side = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        return self.k @ side @ up @ np.linalg.inv(self.k)

    def picture(self, yaw: float, pitch: float) -> np.ndarray:
        f = cv2.warpPerspective(self.bare, self._way(yaw, pitch), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(90, 90, 90))
        for x0, y0, x1, y1 in DISPLAY:
            f[y0:y1, x0:x1] = self.frame[y0:y1, x0:x1]
        return f

    def at(self, yaw: float, pitch: float) -> tuple[float, float]:
        """The point of the picture under the crosshair."""
        x, y, z = self._way(yaw, pitch) @ (W / 2, H / 2, 1)
        return float(x / z), float(y / z)


def tell(s: Sharpshooter, d: hard.Day) -> None:
    """The stick as if it had been learnt in the first seconds: a single picture is no place for pushes to and fro."""
    s.stick.dead, s.stick.curve, s.stick.learnt = d.dead, d.curve, True
    s.stick.speeds = {("aim", 0): d.gain, ("aim", 1): d.gain * d.up}
    s.stick.delay = s.delay = d.delay
    s._pulse_end, s._learnt, s.learn = 0.0, True, False


def beside(foes: list, kind: str, view, head: bool) -> tuple[float, float]:
    def off(o):
        s = o.size / BODY[kind][1]
        return (view.yaw - o.x) / s, (view.pitch - o.y - head * o.head) / s
    return min(map(off, foes), key=lambda o: math.hypot(*o))


def missed(s: Shot, kind: str) -> bool:
    """Beside the head, or beside the trunk (without the arms), if the reader saw the figure in the right place."""
    return math.hypot(*s.off) > 1.0 if s.head else abs(s.off[0]) > 1.2 * BODY[kind][1]


def try_out(frame: np.ndarray, kind: str, name: str = "", seed: int = 1, seconds: float = SECONDS) -> Tried:
    """One picture until the first shot at a head, which would end it for that target. Every shot counts as a hit for the loop."""
    still, look, out = Still(frame), Look(kind), Tried(name)
    first = Look(kind).look(frame, 0.0).seen
    foes, out.friends = [s for s in first if s.foe], sum(s.foe is False for s in first)
    out.sure = len(foes)
    if not foes:
        return out
    d = hard.day(seed)
    view, s, points = hard._View(d), Sharpshooter(Book()), 0
    s.start()
    tell(s, d)
    commands, pictures = deque(), deque()
    turn = tilt = 0.0
    for i in range(int(seconds / hard.LOOK)):
        t = i * hard.LOOK
        got = look.look(still.picture(view.yaw, view.pitch), t)
        out.looks += 1
        out.lost += i > 0 and got.moved is None
        pictures.append((t + d.delay - hard.BUTTON, got, points))
        new, way = None, (0.0, 0.0)
        while pictures and pictures[0][0] <= t:
            _, new, score = pictures.popleft()
            way = None if way is None or new.moved is None else (way[0] + new.moved[0], way[1] + new.moved[1])
        c = s.update(t, new.seen, new=True, moved=way, points=score) if new else s.update(t, [])
        commands.append((t + hard.BUTTON, c, s._aimed_at_head))
        for k in range(hard.FINE):
            while commands and commands[0][0] <= t + k * hard.LOOK / hard.FINE + 1e-9:
                _, c, head = commands.popleft()
                turn, tilt = c.turn, c.tilt
                if c.fire:
                    out.shots.append(Shot(round(t, 2), *still.at(view.yaw, view.pitch), head, beside(foes, kind, view, head)))
                    points += 25
                    if head:
                        return out
            on = any(abs(o.x - view.yaw) < o.size and -o.size < view.pitch - o.y < o.head + o.round for o in foes)
            view.move(hard.LOOK / hard.FINE, turn, tilt, on)
    return out


def cut(frame: np.ndarray, r: Tried, kind: str = "") -> np.ndarray:
    """The place around the shots, enlarged: green on the body, red at the head."""
    x, y = r.shots[-1].x, r.shots[-1].y
    size, k = CROPS.get(kind, CROP)
    a = size // 2
    page = cv2.copyMakeBorder(frame, a, a, a, a, cv2.BORDER_CONSTANT)
    x0, y0 = round(x), round(y)
    part = cv2.resize(page[y0:y0 + size, x0:x0 + size], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    for s in r.shots:
        c = round(k * (s.x - x0 + a)), round(k * (s.y - y0 + a))
        cv2.circle(part, c, 7, (0, 0, 255) if s.head else (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(part, r.name, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return part


def one(job: tuple[str, str, int]) -> tuple[Tried, np.ndarray | None] | None:
    path, kind, seed = job
    f = load(Path(path))
    if f is None:
        return None
    r = try_out(f, kind, Path(path).stem, seed)
    return r, cut(f, r, kind) if r.shots else None


def sheets(parts: list[np.ndarray], out: Path, kind: str, across: int = 6, down: int = 4) -> int:
    n = across * down
    for i in range(0, len(parts), n):
        some = parts[i:i + n] + [np.zeros_like(parts[0])] * (n - len(parts[i:i + n]))
        page = np.vstack([np.hstack(some[j:j + across]) for j in range(0, n, across)])
        cv2.imencode(".jpg", page, (cv2.IMWRITE_JPEG_QUALITY, 88))[1].tofile(out / f"{kind}_{i // n:02}.jpg")
    return (len(parts) + n - 1) // n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path, nargs="+")
    ap.add_argument("--kind", choices=list(BODY), required=True)
    ap.add_argument("--out", type=Path, help="write sheets with the places of the shots here; they show the game: keep them private")
    ap.add_argument("--step", type=int, default=1, help="only every so many pictures")
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    files = [p for d in a.folder for p in sorted([*d.glob("*.jpg"), *d.glob("*.png")])][::a.step]
    with ProcessPoolExecutor(a.jobs, initializer=alone) as pool:
        got = [g for g in pool.map(one, [(str(p), a.kind, 1 + i) for i, p in enumerate(files)], chunksize=4) if g]
    tried = [r for r, _ in got]
    sure, shot = [r for r in tried if r.sure], [r for r in tried if r.shots]
    looks = sum(r.looks for r in tried)
    print(f"{a.kind}: {len(tried)} pictures, {len(sure)} with a sure target, fired in {len(shot)}, {sum(len(r.shots) for r in shot)} shots, "
          f"{sum(s.head for r in shot for s in r.shots)} at heads; first shot after {np.median([r.shots[0].t for r in shot]) if shot else 0:.1f} s (median); "
          f"turning not told in {sum(r.lost for r in tried) / max(1, looks):.0%} of {looks} looks")
    beside = [(r.name, s) for r in shot for s in r.shots if missed(s, a.kind)]
    print("  beside what was aimed at:", ", ".join(f"{n} ({'head' if s.head else 'body'})" for n, s in beside) or "none")
    print("  a sure target, but no shot:", ", ".join(r.name for r in sure if not r.shots) or "none")
    if a.out and shot:
        a.out.mkdir(parents=True, exist_ok=True)
        print(f"  {sheets([p for _, p in got if p is not None], a.out, a.kind)} sheets in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
