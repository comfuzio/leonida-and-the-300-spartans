"""A list of goals without AI that Leonida works through by itself: "go to the nearest gym", "work out", "save my game".

Only goals that fixed rules can reach (goals.py) are accepted, so the list can never cost AI money. A step counts as
done when its rules saw that in the picture, and the next one only begins when the game is on the screen again as usual.
A step that fails is tried once more; then the list goes on with the next one or stops, as the player chose. The list and
the place in it are written down after every step, so both survive a restart.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from goals import Goal, understand
from paths import DATA_DIR

log = logging.getLogger(__name__)

FILE = DATA_DIR / "goal-list.json"
MOST_STEPS, MOST_ROUNDS, MOST_HISTORY = 50, 99, 2000
TRIES = 2  # once more after it has failed
LATE_S = 5 * 60.0  # a step that is running at the set time may take so much longer

SKIP, STOP = "skip", "stop"
SIGNS = {"": "·", "done": "✓", "failed": "✗", "now": "▶"}


@dataclass
class Step:
    text: str
    state: str = ""  # "", "done", "failed": in this round
    why: str = ""


@dataclass
class Tried:
    """One try of one step, for the report."""

    text: str
    round: int  # from 1
    began: float  # time.time()
    ended: float
    ok: bool
    why: str
    picture: str = ""  # file beside the report
    numbers: dict[str, float] = field(default_factory=dict)  # what changed: repetitions, breaths, dollars of the game


@dataclass
class GoalList:
    steps: list[Step] = field(default_factory=list)
    rounds: int = 1
    until: str = ""  # "07:30", or "" = no set time
    on_fail: str = SKIP
    # ---- the place in it
    round: int = 0
    at: int = 0
    tries: int = 0
    ends_at: float = 0.0  # time.time(); 0 = no set time
    stopped: str = ""  # why it has ended or stopped
    history: list[Tried] = field(default_factory=list)
    run: str = ""  # when it was begun; names the folder of its report (night.py)
    file: Path | None = field(default=None, compare=False)
    most_tries: int = field(default=TRIES, compare=False)
    _began: float = field(default=0.0, compare=False)

    # ------------------------------------------------------------------ the file
    @classmethod
    def load(cls, file: Path | None = None) -> GoalList:
        """The saved list; what cannot be read is left out, never a reason not to start."""
        file = file or FILE
        out = cls(file=file)
        try:
            d = json.loads(file.read_text(encoding="utf-8"))
            out.steps = [Step(str(s["text"])[:200], s.get("state") if s.get("state") in ("done", "failed") else "", str(s.get("why", "")))
                         for s in d["steps"][:MOST_STEPS]]
            out.rounds = min(MOST_ROUNDS, max(1, int(d.get("rounds", 1))))
            out.until = d["until"] if clock(d.get("until", "")) else ""
            out.on_fail = STOP if d.get("on_fail") == STOP else SKIP
            out.round = min(out.rounds, max(0, int(d.get("round", 0))))
            out.at = min(max(0, len(out.steps) - 1), max(0, int(d.get("at", 0))))
            out.tries = min(TRIES, max(0, int(d.get("tries", 0))))
            out.stopped = str(d.get("stopped", ""))
            out.history = [Tried(str(t["text"]), int(t["round"]), float(t["began"]), float(t["ended"]), bool(t["ok"]), str(t["why"]),
                                 Path(str(t.get("picture", ""))).name, {str(k): float(v) for k, v in t.get("numbers", {}).items()})
                           for t in d.get("history", [])[-MOST_HISTORY:]]
            out.run = str(d.get("run", "")) if str(d.get("run", "")).replace("-", "").isdigit() else ""
        except FileNotFoundError:  # there is no list yet
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            log.warning("The list of goals could not be read completely: %r", exc)
        return out

    def save(self) -> None:
        if self.file is None:
            return
        d = {k: v for k, v in asdict(self).items() if k not in ("file", "_began", "ends_at", "most_tries")}
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            new = self.file.with_suffix(".new")
            new.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(new, self.file)  # never half a file, also when the PC goes off now
        except OSError as exc:
            log.warning("The list of goals could not be saved: %s", exc)

    # ------------------------------------------------------------------ changing it
    def add(self, text: str, game) -> str:
        """-> "" or why it cannot be in the list."""
        text = " ".join(text.split())
        if not text:
            return "Type a goal first."
        if len(self.steps) >= MOST_STEPS:
            return f"The list has {MOST_STEPS} goals already."
        if understand(text, game) is None:
            return f'"{text}" needs the AI, and the list works without it.'
        if self.finished:
            self.start_over()
        self.steps.append(Step(text))
        self.save()
        return ""

    def remove(self, i: int) -> None:
        if 0 <= i < len(self.steps):
            del self.steps[i]
            if i < self.at:
                self.at -= 1
            elif i == self.at:
                self.tries = 0
            self._past_the_end()
            self.save()

    def move(self, i: int, by: int) -> int:
        """-> where it is now. The place in the list stays at the same step."""
        j = i + by
        if not (0 <= i < len(self.steps) and 0 <= j < len(self.steps)):
            return i
        # As long as nothing of this round was tried, it begins at the top.
        now = self.steps[self.at] if self.at < len(self.steps) and (self.at or self.tries) else None
        self.steps.insert(j, self.steps.pop(i))
        if now is not None:
            self.at = next(k for k, s in enumerate(self.steps) if s is now)
        self.save()
        return j

    def start_over(self) -> None:
        self.round = self.at = self.tries = 0
        self.stopped = self.run = ""
        self.history.clear()
        for s in self.steps:
            s.state = s.why = ""
        self.save()

    def rehearsal(self) -> GoalList:
        """A copy for a dry run: every step once, and nothing is written down."""
        return GoalList([Step(s.text) for s in self.steps], most_tries=1)

    # ------------------------------------------------------------------ working through it
    @property
    def finished(self) -> bool:
        return not self.steps or self.round >= self.rounds

    @property
    def step(self) -> Step | None:
        return None if self.finished else self.steps[self.at]

    def goal(self, game) -> Goal | None:
        return None if self.step is None else understand(self.step.text, game)

    def unknown(self, game) -> list[str]:
        """Steps that this game cannot do without the AI."""
        return [s.text for s in self.steps if understand(s.text, game) is None]

    def begin(self, now: float | None = None) -> None:
        """Start was pressed: go on where it was."""
        now = time.time() if now is None else now
        self.stopped, self.ends_at, self._began = "", next_time(self.until, now), now
        self.run = self.run or datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S")
        self.save()

    def step_begins(self, now: float | None = None) -> None:
        self._began = time.time() if now is None else now

    def time_is_up(self, now: float | None = None, late: float = 0.0) -> bool:
        return bool(self.ends_at) and (time.time() if now is None else now) >= self.ends_at + late

    def result(self, ok: bool, why: str, now: float | None = None, stop: bool = False, picture: str = "", numbers: dict | None = None) -> bool:
        """The step is over -> does the list go on? ``stop``: whatever the player chose, nothing may follow now."""
        now = time.time() if now is None else now
        step = self.step
        if step is None:
            return False
        self.tries += 1
        self.history.append(Tried(step.text, self.round + 1, self._began or now, now, ok, why, picture, numbers or {}))
        del self.history[:-MOST_HISTORY]
        step.state, step.why = "done" if ok else "failed", why
        if ok:
            self._next()
        elif stop:
            self.tries = 0  # Start tries it again
            self.stopped = why
        elif self.tries >= self.most_tries:
            if self.on_fail == STOP:
                self.tries = 0
                self.stopped = f'"{step.text}" failed {self.most_tries} times: {why}'
            else:
                self._next()
        if not self.stopped:
            if self.finished:
                self.stopped = self.sum_up()
            elif self.time_is_up(now):
                self.stopped = f"it is {self.until}"
        self._began = now
        self.save()
        return not self.stopped

    def halt(self, why: str) -> None:
        """Stopped between two steps, or by the player: the place in the list stays."""
        self.stopped = why
        self.save()

    def _next(self) -> None:
        self.at, self.tries = self.at + 1, 0
        self._past_the_end()

    def _past_the_end(self) -> None:
        if self.steps and self.at >= len(self.steps):
            self.round, self.at = self.round + 1, 0
            if not self.finished:
                for s in self.steps:
                    s.state = s.why = ""

    # ------------------------------------------------------------------ in words
    def sum_up(self) -> str:
        done = sum(t.ok for t in self.history)
        bad = len({(t.round, t.text) for t in self.history if not t.ok} - {(t.round, t.text) for t in self.history if t.ok})
        return f"the list is finished: {done} done" + (f", {bad} not" if bad else "")

    def line(self, i: int) -> str:
        """One row for the window."""
        s = self.steps[i]
        sign = SIGNS["now" if not self.finished and i == self.at else s.state]
        return f"{sign} {s.text}" + (f"  ({s.why})" if s.why else "")

    @property
    def place(self) -> str:
        if not self.steps:
            return "The list is empty."
        if self.finished:
            return self.sum_up().capitalize() + "."
        return f"Next: goal {self.at + 1} of {len(self.steps)}, round {self.round + 1} of {self.rounds}." + (
            f" Stopped: {self.stopped}." if self.stopped else "")


def clock(text) -> tuple[int, int] | None:
    """"7:30" -> (7, 30)."""
    try:
        t = datetime.strptime(str(text).strip(), "%H:%M")
    except ValueError:
        return None
    return t.hour, t.minute


def next_time(until: str, now: float) -> float:
    """When it is this time of day next, as time.time(); 0 for no time."""
    at = clock(until)
    if at is None:
        return 0.0
    here = datetime.fromtimestamp(now)
    then = here.replace(hour=at[0], minute=at[1], second=0, microsecond=0)
    if then <= here:
        then += timedelta(days=1)
    return then.timestamp()
