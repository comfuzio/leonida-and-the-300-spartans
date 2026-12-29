"""Persistent record of what you have already collected / unlocked, across sessions.

Stored as JSON in %LOCALAPPDATA%\\Leonida\\progress.json. The agent uses it to skip targets
you already have (including ones picked up by chance while doing something else) and the
reports use it for overall completion.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from paths import DATA_DIR  # noqa: E402 - per-OS data folder

log = logging.getLogger(__name__)
PROGRESS_FILE = DATA_DIR / "progress.json"

DONE_STATUSES = {"collected", "already_collected", "unlocked"}
UID_PREFIX = "guide:"  # records of guide targets; a normalized name never contains ':'
_NUM_WORDS = {"no", "number", "num"}


def normalize(name: str) -> str:
    """'Letter Scrap #12', 'letter scrap no. 12', 'Letter Scrap 12/50' -> 'letter scrap 12'."""
    s = name.lower()
    s = re.sub(r"(\d+)\s*/\s*\d+", r"\1", s)  # "7/50" -> "7"
    # Latin letters without accents, digits, and the letters of every other script
    s = "".join(c if c.isascii() and c.isalnum() or c >= "\u0250" and c.isalnum() else " " for c in s)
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
        self._save_failed = False
        self._unread = False  # the file is there, but could not be read
        self.records: dict[str, Record] = {}
        self.load()

    def load(self) -> None:
        before, self._unread = self._unread, False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            records = dict(data.get("records", {}))
        except FileNotFoundError:
            return  # the first start
        except OSError as exc:
            if not before:  # said once
                log.warning("Could not read your progress (%s): %s", self.path, exc)
            self._unread = True
            return
        except (ValueError, TypeError, AttributeError) as exc:
            log.warning("Your progress file is damaged (%s): %s", self.path, exc)
            self._keep_copy()
            return
        known, lost = {f.name for f in fields(Record)}, []
        for key, rec in records.items():
            try:  # a newer version may have written more fields
                self.records[key] = Record(**{k: v for k, v in rec.items() if k in known})
            except (TypeError, AttributeError):
                lost.append(key)
        if lost:
            log.warning("%d entries of your progress could not be read: %s", len(lost), ", ".join(lost[:5]))
            self._keep_copy()

    def _keep_copy(self) -> None:
        """The next save writes the file anew, so what could not be read is put aside first."""
        copy = self.path.with_suffix(".damaged.json")
        try:
            shutil.copyfile(self.path, copy)
            log.warning("A copy is kept as %s", copy)
        except OSError as exc:
            log.warning("No copy of it could be kept: %s", exc)

    def save(self) -> None:
        if self._unread:  # writing now would delete what is in the file
            new = dict(self.records)
            self.load()
            self.records.update(new)
            if self._unread:
                if not self._save_failed:
                    log.warning("Your progress could not be saved (%s): the file there cannot be read", self.path)
                self._save_failed = True
                return
        with self._lock:
            payload = {"game": self.game, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "records": {k: asdict(v) for k, v in sorted(self.records.items())}}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
                self._save_failed = False
            except OSError as exc:  # the next save tries again
                if not self._save_failed:
                    log.warning("Your progress could not be saved (%s): %s", self.path, exc)
                self._save_failed = True

    def _find(self, name: str, uid: str = "") -> str | None:
        """Key of the record for an item. ``uid`` (guide address + '#' + target id) is the item's own
        record; without one, the name decides. A name also finds items recorded under a uid, so a plan
        made from another guide skips them too."""
        plain = normalize(name) or name.strip().lower()
        found = [k for k in (UID_PREFIX + uid if uid else "", plain) if k and k in self.records]
        if not found and not uid and plain:
            found = [k for k, r in self.records.items() if k.startswith(UID_PREFIX) and normalize(r.name) == plain]
        return next((k for k in found if self.records[k].done), found[0] if found else None)

    def get(self, name: str, uid: str = "") -> Record | None:
        key = self._find(name, uid)
        return self.records[key] if key is not None else None

    def is_done(self, name: str, uid: str = "") -> bool:
        rec = self.get(name, uid)
        return rec is not None and rec.done

    def mark(self, name: str, status: str = "collected", how: str = "agent", kind: str = "collectible",
             note: str = "", uid: str = "") -> tuple[Record, bool]:
        """Record an outcome. Returns (record, is_new) where is_new is False when it was already done
        (so repeated sightings of the same on-screen toast are not counted twice)."""
        key = UID_PREFIX + uid if uid else normalize(name) or name.strip().lower()
        if not key:
            raise ValueError("empty name")
        old = self.get(name, uid)
        if old is not None and old.done and status in DONE_STATUSES:
            return old, False
        rec = Record(name=name.strip(), kind=kind, status=status, how=how, note=note)
        self.records[key] = rec
        self.save()
        return rec, True

    def remove(self, name: str, uid: str = "") -> None:
        key = self._find(name, uid)
        if key is not None:
            del self.records[key]
            self.save()

    def done_records(self) -> list[Record]:
        return [r for r in self.records.values() if r.done]

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.done_records():
            out[r.kind] = out.get(r.kind, 0) + 1
        return out
