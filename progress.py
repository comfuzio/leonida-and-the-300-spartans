"""Persistent record of what you have already collected / unlocked, across sessions.

Stored as JSON in %LOCALAPPDATA%\\Leonida\\progress.json. The agent uses it to skip targets
you already have (including ones picked up by chance while doing something else) and the
reports use it for overall completion.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Leonida"
PROGRESS_FILE = DATA_DIR / "progress.json"

DONE_STATUSES = {"collected", "already_collected", "unlocked"}
_NUM_WORDS = {"no", "number", "num"}


def normalize(name: str) -> str:
    """'Letter Scrap #12', 'letter scrap no. 12', 'Letter Scrap 12/50' -> 'letter scrap 12'."""
    s = name.lower()
    s = re.sub(r"(\d+)\s*/\s*\d+", r"\1", s)  # "7/50" -> "7"
    s = re.sub(r"[^a-z0-9]+", " ", s)
    words = [w for w in s.split() if w not in _NUM_WORDS and w not in ("collected", "found", "the")]
    return " ".join(words)


@dataclass
class Record:
    name: str
    kind: str = "collectible"  # collectible | trophy | mission | activity | other
    status: str = "collected"  # collected | already_collected | unlocked | not_found | pending
    how: str = "agent"  # agent | incidental | already | manual
    at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    note: str = ""

    @property
    def done(self) -> bool:
        return self.status in DONE_STATUSES


class ProgressStore:
    def __init__(self, path: Path = PROGRESS_FILE, game: str = "GTA VI") -> None:
        self.path = path
        self.game = game
        self._lock = threading.Lock()
        self.records: dict[str, Record] = {}
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for key, rec in data.get("records", {}).items():
            try:
                self.records[key] = Record(**rec)
            except TypeError:
                continue

    def save(self) -> None:
        with self._lock:
            payload = {"game": self.game, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "records": {k: asdict(v) for k, v in sorted(self.records.items())}}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                pass

    def get(self, name: str) -> Record | None:
        return self.records.get(normalize(name))

    def is_done(self, name: str) -> bool:
        rec = self.get(name)
        return rec is not None and rec.done

    def mark(self, name: str, status: str = "collected", how: str = "agent", kind: str = "collectible",
             note: str = "") -> tuple[Record, bool]:
        """Record an outcome. Returns (record, is_new) where is_new is False when it was already done
        (so repeated sightings of the same on-screen toast are not counted twice)."""
        key = normalize(name)
        if not key:
            raise ValueError("empty name")
        old = self.records.get(key)
        if old is not None and old.done and status in DONE_STATUSES:
            return old, False
        rec = Record(name=name.strip(), kind=kind, status=status, how=how, note=note)
        self.records[key] = rec
        self.save()
        return rec, True

    def remove(self, name: str) -> None:
        if self.records.pop(normalize(name), None) is not None:
            self.save()

    def done_records(self) -> list[Record]:
        return [r for r in self.records.values() if r.done]

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.done_records():
            out[r.kind] = out.get(r.kind, 0) + 1
        return out
