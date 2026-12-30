"""The morning report of a list of goals (goal_list.py): what was done when, what failed and why, what it cost, and which
numbers changed. One page and a small log for each run of the list, written anew after every goal, so that a power cut
loses nothing. The pictures stay on this PC, and the oldest ones are deleted when they need too much space.

Leonida cannot tell where on the map it is, so it does not know when it is near the nudist camp. That is why only the
inside of a gym and a gas station it has gone to are shown as they are. All other pictures are so coarse that no person
can be made out; only the minimap in them is sharp.
"""

from __future__ import annotations

import html
import logging
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from goal_list import GoalList, Tried
from paths import DATA_DIR

log = logging.getLogger(__name__)

FOLDER = DATA_DIR / "reports"
WIDE, COARSE = 960, 24  # pixels of a picture; blocks from side to side when the place is not known
PICTURES_MB = 200
MOST_ROWS = 400  # on the page; the log has all
_NEVER = re.compile(r"nudis|naturis|nude|naked", re.I)


# ------------------------------------------------------------------ pictures
def shows_people(goal, ok: bool, text: str) -> bool:
    """May the whole picture be kept? Only where Leonida knows where it is."""
    known = goal.kind in ("workout", "refuel") or goal.kind == "place" and goal.find is not None and goal.find.kind in ("gym", "gas")
    return ok and known and not _NEVER.search(text)


def picture(frame: np.ndarray, sharp: bool, minimap: tuple[int, int, int, int] | None) -> bytes:
    f = frame
    if not sharp:
        h, w = frame.shape[:2]
        rows = max(1, round(COARSE * h / w))
        f = cv2.resize(cv2.resize(frame, (COARSE, rows), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
        if minimap is not None:
            x0, y0, x1, y1 = minimap
            f[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    if f.shape[1] > WIDE:
        f = cv2.resize(f, (WIDE, round(WIDE * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes() if ok else b""


def tidy(limit_mb: float, folder: Path | None = None) -> int:
    """Delete the oldest pictures of these reports until they fit -> how many."""
    files = []
    for p in (folder or FOLDER).glob("goals-*/goal-*.jpg"):
        try:
            s = p.stat()
            files.append((s.st_mtime, s.st_size, p))
        except OSError:  # gone already
            continue
    files.sort(key=lambda f: f[0])
    size, gone = sum(f[1] for f in files), 0
    for _, much, p in files:
        if size <= limit_mb * 1e6:
            break
        try:
            p.unlink()
        except OSError as exc:  # open in another program: the next one then
            log.debug("%s was not deleted: %s", p, exc)
            continue
        size, gone = size - much, gone + 1
    return gone


# ------------------------------------------------------------------ the page
def folder_of(goals: GoalList) -> Path:
    return FOLDER / f"goals-{goals.run}"


def clock(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def long(seconds: float) -> str:
    m = round(seconds / 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min" if seconds >= 60 else f"{max(0, round(seconds))} s"


def sums(tries: list[Tried]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in tries:
        for name, v in t.numbers.items():
            out[name] = out.get(name, 0) + v
    return out


def _numbers(d: dict[str, float]) -> list[tuple[str, str]]:
    return [(name[2:], f"${v:g}") if name.startswith("$ ") else (name, f"{v:g}") for name, v in d.items()]


def _missed(tries: list[Tried]) -> list[Tried]:
    """The last failure of every goal that was not done in its round after all."""
    done = {(t.round, t.text) for t in tries if t.ok}
    return list({(t.round, t.text): t for t in tries if not t.ok and (t.round, t.text) not in done}.values())


def in_short(goals: GoalList) -> list[str]:
    tries = goals.history
    if not tries:
        return ["Nothing was done yet."]
    done, missed = sum(t.ok for t in tries), _missed(tries)
    out = [f"{done} goal{'s' * (done != 1)} done, {len(missed)} not, from {clock(tries[0].began)} to {clock(tries[-1].ended)} "
           f"({long(tries[-1].ended - tries[0].began)})."]
    if goals.stopped and not goals.finished:
        out.append(f"It stopped at goal {goals.at + 1} of {len(goals.steps)} in round {goals.round + 1} of {goals.rounds}: {goals.stopped}.")
    elif goals.finished:
        out.append("The list is finished.")
    spent = sums(tries).get("$ spent on cabs", 0)
    out.append("Money: no AI was asked, so no real money was spent. " + (f"In the game, cabs cost ${spent:g}." if spent else "No cab was taken in the game."))
    return out


def page(goals: GoalList, pictures: Path) -> str:
    e, tries = html.escape, goals.history
    rows = []
    for t in tries[-MOST_ROWS:]:
        there = t.picture and (pictures / t.picture).exists()
        pic = f'<a href="{e(t.picture)}"><img src="{e(t.picture)}" alt="The screen when this goal was over" loading="lazy"></a>' if there else ""
        more = " · ".join(f"{k}: {v}" for k, v in _numbers(t.numbers))
        rows.append(f'<tr><td>{clock(t.began)}</td><td><b>{e(t.text)}</b><div class="d">round {t.round}</div></td>'
                    f'<td class="{"ok" if t.ok else "no"}">{"✓ done" if t.ok else "✗ not done"}</td><td>{long(t.ended - t.began)}</td>'
                    f'<td>{e(t.why)}{f"<div class=d>{e(more)}</div>" if more else ""}</td><td>{pic}</td></tr>')
    missed = "".join(f"<li><b>{e(t.text)}</b> (round {t.round}, {clock(t.ended)}): {e(t.why)}</li>" for t in _missed(tries)[-20:])
    numbers = "".join(f"<li>{e(k)}: <b>{v}</b></li>" for k, v in _numbers(sums(tries)))
    day = time.strftime("%Y-%m-%d", time.localtime(tries[0].began)) if tries else ""
    left = len(tries) - MOST_ROWS
    return _PAGE.format(
        day=day, short="".join(f"<p>{e(s)}</p>" for s in in_short(goals)),
        missed=f"<h2>What failed</h2><ul>{missed}</ul>" if missed else "",
        numbers=f"<h2>Numbers</h2><ul>{numbers}</ul>" if numbers else "",
        left=f"<p class=d>{left} older rows are only in the log.</p>" if left > 0 else "",
        rows="".join(rows) or "<tr><td colspan=6>Nothing yet.</td></tr>")


def lines(goals: GoalList) -> str:
    """The small log."""
    out = [f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t.began))}  {long(t.ended - t.began):>10}  "
           f"{'done    ' if t.ok else 'NOT DONE'}  round {t.round}  {t.text}: {t.why}"
           + "".join(f"  [{k}: {v}]" for k, v in _numbers(t.numbers)) for t in goals.history]
    return "\n".join([*out, "", *in_short(goals)]) + "\n"


class NightReport:
    """Writes the report of one list while it runs. An error here never disturbs the list."""

    def __init__(self, goals: GoalList, pictures_mb: float = PICTURES_MB) -> None:
        self.goals, self.pictures_mb = goals, pictures_mb
        self._n = 0

    @property
    def file(self) -> Path:
        return folder_of(self.goals) / "morning.html"

    def keep(self, frame: np.ndarray, goal, ok: bool, text: str, minimap) -> str:
        """Save a picture of the end of a goal -> its name, or "" for none."""
        if self.pictures_mb <= 0 or frame is None:
            return ""
        try:
            jpeg = picture(frame, shows_people(goal, ok, text), minimap)
            folder = folder_of(self.goals)
            folder.mkdir(parents=True, exist_ok=True)
            self._n += 1
            name = f"goal-{time.strftime('%d-%H%M%S')}-{self._n}.jpg"
            (folder / name).write_bytes(jpeg)
            tidy(self.pictures_mb)
            return name
        except (OSError, cv2.error) as exc:
            log.warning("No picture for the report: %s", exc)
            return ""

    def write(self) -> Path | None:
        try:
            folder = folder_of(self.goals)
            folder.mkdir(parents=True, exist_ok=True)
            for name, text in (("morning.html", page(self.goals, folder)), ("log.txt", lines(self.goals))):
                new = folder / f"{name}.new"
                new.write_text(text, encoding="utf-8")
                os.replace(new, folder / name)
            return self.file
        except OSError as exc:
            log.warning("The report was not written: %s", exc)
            return None


_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Leonida · morning report {day}</title>
<style>
:root{{color-scheme:dark light;--bg:#0b0d12;--fg:#e7e9ee;--dim:#a3aabb;--line:#2b3240;--ok:#4ade80;--no:#f87171;--link:#2dd4bf}}
@media (prefers-color-scheme:light){{:root{{--bg:#fff;--fg:#15181e;--dim:#555c6b;--line:#d5d9e0;--ok:#15803d;--no:#b91c1c;--link:#0f766e}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.5 "Segoe UI",system-ui,sans-serif;margin:0 auto;padding:32px;max-width:1100px}}
h1{{margin:0 0 8px;font-size:26px}}h2{{margin-top:28px;font-size:18px}}p{{margin:4px 0}}a{{color:var(--link)}}
.d{{color:var(--dim);font-size:14px}}.ok{{color:var(--ok);white-space:nowrap}}.no{{color:var(--no);white-space:nowrap}}
.t{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
img{{width:180px;border-radius:6px}}
</style></head><body>
<h1>Morning report, {day}</h1>
{short}
{missed}{numbers}
<h2>Everything, in order</h2>{left}
<div class="t"><table><tr><th>Began</th><th>Goal</th><th>Result</th><th>Took</th><th>What the picture showed</th><th>Screen</th></tr>{rows}</table></div>
<p class="d">Medals and money on the screen are not read. Most pictures are coarse on purpose: Leonida does not know where it is, and
people in places like the nudist camp shall not be on them. The pictures stay on this PC; the oldest are deleted when they need too much space.</p>
</body></html>
"""
