"""Leonida's own memory: menu and map steps that led to a finished objective, repeated without an AI call.

A step is "on this screen, for this objective, do this". Steps are kept only when the objective was finished,
and repeated only when the objective is the same and the screen looks the same (menus and maps do; the open
world hardly ever does, and then the AI is asked as before). A step that changes nothing, or that was used in
an attempt that failed, loses its credit and is no longer used. Whether an objective is finished is always
decided by the AI.

The same database holds notes in plain words: the player's own tips, and what Leonida wrote down when it
finished a goal or could not find something. The AI gets the ones that fit the goal, so it does not have to
find out the same things again.

Stored in SQLite in the data folder (``learned.db``): a 96 x 54 picture of the screen and the action, and the
notes. The pictures never leave the PC; a note goes to the AI provider together with a goal that it fits.
"""

from __future__ import annotations

import logging
import re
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
FAILED = "Not found before, look somewhere else"
MAX_STEPS = 1000  # the least recently used ones go first
MAX_TOPIC, MAX_NOTE = 120, 400  # characters
MAX_OWN_NOTES = 500  # Leonida's; the player's are never dropped
NOTES_PER_GOAL = 5
MAX_IN_ROW = 8  # then the AI looks again, whatever the memory says


def fingerprint(frame: np.ndarray) -> np.ndarray:
    """A small colour picture of the screen, to compare with ``same_screen``."""
    return cv2.resize(frame[:, :, :3], SIZE, interpolation=cv2.INTER_AREA)


def same_screen(a: np.ndarray, b: np.ndarray) -> bool:
    """Strict on purpose: another highlighted menu row or a moved map is a different screen."""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float(diff.mean()) <= 3.0 and int((diff > 30).sum()) <= 6


@dataclass(frozen=True)
class Note:
    topic: str  # the words a goal must contain
    text: str
    mine: bool = False  # written by the player


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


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
            self._db.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, game TEXT, topic TEXT, "
                             "text TEXT, mine INTEGER, updated REAL)")
            self._db.execute("CREATE TABLE IF NOT EXISTS facts (game TEXT, kind TEXT, topic TEXT, text TEXT, "
                             "updated REAL, UNIQUE (game, kind, topic, text))")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def count(self) -> int:
        """Steps, notes and facts that Leonida learned by itself."""
        try:
            with self._lock:
                return self._db.execute("SELECT (SELECT count(*) FROM steps) + "
                                        "(SELECT count(*) FROM notes WHERE mine = 0) + "
                                        "(SELECT count(*) FROM facts)").fetchone()[0]
        except sqlite3.Error as exc:  # damaged or in use: no reason for Leonida not to start
            log.warning("Learned steps could not be read: %s", exc)
            return 0

    def clear(self) -> None:
        """Forget what Leonida learned; the player's own notes stay."""
        self._write("DELETE FROM steps", ())
        self._write("DELETE FROM notes WHERE mine = 0", ())
        self._write("DELETE FROM facts", ())

    # ------------------------------------------------------------------ notes
    def notes(self, game: str) -> list[Note]:
        """All notes of a game: the player's first, then the newest."""
        try:
            with self._lock:
                rows = self._db.execute("SELECT topic, text, mine FROM notes WHERE game = ? "
                                        "ORDER BY mine DESC, updated DESC, id DESC", (game,)).fetchall()
        except sqlite3.Error as exc:
            log.warning("Notes could not be read: %s", exc)
            return []
        return [Note(t, x, bool(m)) for t, x, m in rows]

    def replace_notes(self, game: str, notes: list[Note]) -> None:
        now = time.time()
        try:
            with self._lock, self._db:
                self._db.execute("DELETE FROM notes WHERE game = ?", (game,))
                # reversed: ``notes`` is newest first, and a higher id counts as newer
                self._db.executemany("INSERT INTO notes (game, topic, text, mine, updated) VALUES (?, ?, ?, ?, ?)",
                                     [(game, n.topic, n.text, int(n.mine), now) for n in reversed(notes)])
        except sqlite3.Error as exc:
            log.warning("Your notes could not be saved: %s", exc)

    def write_down(self, game: str, goal: str, text: str, done: bool) -> bool:
        """Leonida's own note about a goal. One per goal: a newer one replaces it, but a failed search never
        replaces the way that worked."""
        goal, text = " ".join(goal.split())[:MAX_TOPIC], " ".join(text.split())
        if not _words(goal) or not text:
            return False
        text = ("Worked before: " if done else FAILED + ": ") + text
        old = next((n for n in self.notes(game) if not n.mine and _words(n.topic) == _words(goal)), None)
        if old is not None:
            if not done and not old.text.startswith(FAILED):
                return False
            self._write("DELETE FROM notes WHERE game = ? AND topic = ? AND mine = 0", (game, old.topic))
        self._write("INSERT INTO notes (game, topic, text, mine, updated) VALUES (?, ?, ?, 0, ?)",
                    (game, goal, text[:MAX_NOTE], time.time()))
        self._write("DELETE FROM notes WHERE mine = 0 AND id NOT IN "
                    "(SELECT id FROM notes WHERE mine = 0 ORDER BY updated DESC, id DESC LIMIT ?)", (MAX_OWN_NOTES,))
        return True

    def notes_for(self, game: str, goal: str, mine_only: bool = False) -> str:
        """The notes that fit ``goal`` as a short text for the AI, or ""."""
        asked = _words(goal)
        fit = [n for n in self.notes(game) if _words(n.topic) and _words(n.topic) <= asked
               and (n.mine or not mine_only)][:NOTES_PER_GOAL]
        if not fit:
            return ""
        return ("NOTES FROM EARLIER SESSIONS (hints only; the current screen is right if they disagree):\n"
                + "\n".join(f"- {'The player' if n.mine else 'You'}: {n.text}" for n in fit))

    # ------------------------------------------------------------------ facts
    def add_fact(self, game: str, kind: str, topic: str, text: str = "") -> None:
        """Something the game showed: kind "studied" (topic: the animal) or "clue" (topic: the goal)."""
        self._write("INSERT OR REPLACE INTO facts (game, kind, topic, text, updated) VALUES (?, ?, ?, ?, ?)",
                    (game, kind, " ".join(topic.lower().split()), text, time.time()))

    def forget_facts(self, game: str, kind: str, topic: str) -> None:
        self._write("DELETE FROM facts WHERE game = ? AND kind = ? AND topic = ?",
                    (game, kind, " ".join(topic.lower().split())))

    def facts(self, game: str, kind: str, topic: str | None = None) -> list[tuple[str, str]]:
        """(topic, text), oldest first."""
        try:
            with self._lock:
                return self._db.execute(
                    "SELECT topic, text FROM facts WHERE game = ? AND kind = ? AND (? IS NULL OR topic = ?) "
                    "ORDER BY updated, rowid", (game, kind, *[topic and " ".join(topic.lower().split())] * 2)).fetchall()
        except sqlite3.Error as exc:
            log.warning("Facts could not be read: %s", exc)
            return []

    # ------------------------------------------------------------------ one attempt
    def begin(self, scope: str, objective: str) -> Episode:
        ep = Episode(scope, " ".join(objective.lower().split()))
        ep.known = [s for s, good, bad in self._load(ep) if good > bad]
        return ep

    def _load(self, ep: Episode) -> list[tuple[Step, int, int]]:
        try:
            with self._lock:
                rows = self._db.execute("SELECT id, screen, decision, good, bad FROM steps WHERE scope = ? AND "
                                        "objective = ? ORDER BY good - bad DESC, used DESC",
                                        (ep.scope, ep.objective)).fetchall()
        except sqlite3.Error as exc:  # as in _write: the AI is asked instead
            log.warning("Learned steps could not be read: %s", exc)
            return []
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
        clean = d.model_copy(deep=True, update=dict(pickups_seen=[], trophies_seen=[], needs_seen=[], hazards_seen=[],
                                                scene=None))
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
