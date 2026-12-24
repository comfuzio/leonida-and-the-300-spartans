"""Leonida's own memory: menu and map steps that led to a finished objective, repeated without an AI call.

A step is "on this screen, for this objective, do this". Steps are kept only when the objective was finished,
and repeated only when the objective is the same and the screen looks the same (menus and maps do; the open
world hardly ever does, and then the AI is asked as before). A step that changes nothing, or that was used in
an attempt that failed, loses its credit and is no longer used. Whether an objective is finished is always
decided by the AI.

Stored in SQLite in the data folder (``learned.db``): a 96 x 54 picture of the screen and the action. Nothing
is sent anywhere.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError

from claude_brain import Decision, clamp_decision
from paths import DATA_DIR

log = logging.getLogger(__name__)

DB_FILE = DATA_DIR / "learned.db"
LEARNABLE = {"interact", "open_map", "map_cursor"}  # what is done in menus and on the map
SIZE = (96, 54)
MAX_STEPS = 1000  # the least recently used ones go first
MAX_IN_ROW = 8  # then the AI looks again, whatever the memory says


def fingerprint(frame: np.ndarray) -> np.ndarray:
    """A small colour picture of the screen, to compare with ``same_screen``."""
    return cv2.resize(frame[:, :, :3], SIZE, interpolation=cv2.INTER_AREA)


def same_screen(a: np.ndarray, b: np.ndarray) -> bool:
    """Strict on purpose: another highlighted menu row or a moved map is a different screen."""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float(diff.mean()) <= 3.0 and int((diff > 30).sum()) <= 6


@dataclass
class Step:
    screen: np.ndarray
    decision: Decision
    id: int | None = None  # None: from the AI, not stored yet


@dataclass
class Episode:
    """One attempt at one objective."""
    scope: str
    objective: str
    known: list[Step] = field(default_factory=list)  # best first
    steps: list[Step] = field(default_factory=list)  # done in this attempt, without detours
    used: set[int] = field(default_factory=set)
    in_row: int = 0
    last: Step | None = None  # a repeated step whose effect has not been seen yet
    spoiled: bool = False  # the player took over: what follows is not the result of these steps


class LearnedSteps:
    def __init__(self, path: Path | str = DB_FILE) -> None:
        self._lock = threading.Lock()
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=2.0)
        with self._lock, self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS steps (id INTEGER PRIMARY KEY, scope TEXT, objective TEXT, "
                             "screen BLOB, decision TEXT, good INTEGER, bad INTEGER, used REAL)")
            self._db.execute("CREATE INDEX IF NOT EXISTS steps_by_objective ON steps (scope, objective)")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT count(*) FROM steps").fetchone()[0]

    def clear(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM steps")

    # ------------------------------------------------------------------ one attempt
    def begin(self, scope: str, objective: str) -> Episode:
        ep = Episode(scope, " ".join(objective.lower().split()))
        ep.known = [s for s, good, bad in self._load(ep) if good > bad]
        return ep

    def _load(self, ep: Episode) -> list[tuple[Step, int, int]]:
        with self._lock:
            rows = self._db.execute("SELECT id, screen, decision, good, bad FROM steps WHERE scope = ? AND objective = ? "
                                    "ORDER BY good - bad DESC, used DESC", (ep.scope, ep.objective)).fetchall()
        out = []
        for sid, screen, decision, good, bad in rows:
            try:
                pic = np.frombuffer(zlib.decompress(screen), np.uint8).reshape(SIZE[1], SIZE[0], 3)
                out.append((Step(pic, clamp_decision(Decision.model_validate_json(decision)), sid), good, bad))
            except (ValueError, ValidationError, zlib.error):  # written by another version: ignore it
                continue
        return out

    def recall(self, ep: Episode, screen: np.ndarray) -> Decision | None:
        """The step that worked on this screen before, or None to ask the AI."""
        self._check_last(ep, screen)
        if ep.spoiled or ep.in_row >= MAX_IN_ROW:
            return None
        step = next((s for s in ep.known if s.id not in ep.used and same_screen(s.screen, screen)), None)
        if step is None:
            return None
        ep.used.add(step.id)  # once per attempt, so repeated steps can never run in circles
        ep.in_row += 1
        ep.last = step
        self._add(ep, step)
        return step.decision.model_copy(deep=True)

    def observe(self, ep: Episode, screen: np.ndarray, d: Decision) -> None:
        """The AI answered ``d`` for ``screen``."""
        ep.in_row = 0
        if d.action not in LEARNABLE or d.target_status != "working":
            return
        # What the AI read from that one picture must not be "seen" again when the step is repeated.
        clean = d.model_copy(deep=True, update=dict(pickups_seen=[], trophies_seen=[], needs_seen=[], hazards_seen=[]))
        self._add(ep, Step(screen, clean))

    @staticmethod
    def _add(ep: Episode, step: Step) -> None:
        # Back on a screen from before: everything since then led nowhere.
        for i, s in enumerate(ep.steps):
            if same_screen(s.screen, step.screen):
                del ep.steps[i:]
                break
        ep.steps.append(step)

    def _check_last(self, ep: Episode, screen: np.ndarray) -> None:
        last, ep.last = ep.last, None
        if last is not None and same_screen(last.screen, screen):
            self._write("UPDATE steps SET bad = bad + 1 WHERE id = ?", (last.id,))
            ep.steps = [s for s in ep.steps if s is not last]

    def finish(self, ep: Episode, done: bool) -> int:
        """Keep the steps of a finished objective; returns how many are new."""
        steps, ep.steps, ep.last = ep.steps, [], None
        if ep.spoiled:
            return 0
        if not done:
            for sid in ep.used:
                self._write("UPDATE steps SET bad = bad + 1 WHERE id = ?", (sid,))
            return 0
        new, now, stored = 0, time.time(), self._load(ep)
        for s in steps:
            known = next((k for k, _, _ in stored if k.id == s.id or (
                same_screen(k.screen, s.screen) and _same_action(k.decision, s.decision))), None)
            if known is not None:
                self._write("UPDATE steps SET good = good + 1, used = ? WHERE id = ?", (now, known.id))
            else:
                self._write("INSERT INTO steps (scope, objective, screen, decision, good, bad, used) "
                            "VALUES (?, ?, ?, ?, 1, 0, ?)",
                            (ep.scope, ep.objective, zlib.compress(np.ascontiguousarray(s.screen).tobytes()),
                             s.decision.model_dump_json(), now))
                new += 1
        self._write("DELETE FROM steps WHERE id NOT IN (SELECT id FROM steps ORDER BY used DESC LIMIT ?)", (MAX_STEPS,))
        return new

    def _write(self, sql: str, args: tuple) -> None:
        try:
            with self._lock, self._db:
                self._db.execute(sql, args)
        except sqlite3.Error as exc:  # a full disk or a second Leonida must not stop the game loop
            log.warning("Learned steps could not be saved: %s", exc)


def _same_action(a: Decision, b: Decision) -> bool:
    if a.action != b.action:
        return False
    if a.action == "interact":
        return a.button == b.button
    if a.action == "map_cursor":
        return all(abs(getattr(a, k) - getattr(b, k)) < 0.1 for k in ("stick_x", "stick_y", "zoom")) \
            and abs(a.hold_seconds - b.hold_seconds) < 0.2
    return True


def open_steps() -> LearnedSteps | None:
    """The user's database, or None when it cannot be opened (Leonida then simply asks the AI)."""
    try:
        return LearnedSteps()
    except (sqlite3.Error, OSError) as exc:
        log.warning("Learned steps are not available: %s", exc)
        return None
