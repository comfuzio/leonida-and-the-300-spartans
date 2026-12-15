"""Mission queue: an ordered list of targets (collectibles, trophy steps) the agent works through.

The queue consults the ``ProgressStore`` before each target, so anything you already have,
including items picked up by chance, is skipped instead of driven to again.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field

from ign_scraper import Guide
from progress import ProgressStore, normalize

FINISHED = {"collected", "already_collected", "not_found", "skipped"}
STATUS_ICON = {"pending": "○", "active": "▶", "collected": "✓", "already_collected": "↷",
               "not_found": "✗", "skipped": "–"}


@dataclass
class Target:
    objective: str
    name: str = ""
    kind: str = "collectible"
    location_hint: str = ""
    completion_signal: str = ""
    guide_urls: list[str] = field(default_factory=list)
    status: str = "pending"
    note: str = ""
    character: str = ""  # playable character this step needs ("" = any)
    uid: str = ""  # guide address + '#' + target id for targets of a Leonida guide: the key for progress
    guide: Guide | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.name = self.name or self.objective

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    def label(self) -> str:
        extra = f"  ({self.note})" if self.note else ""
        return f"{STATUS_ICON.get(self.status, '?')}  {self.name}{extra}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("guide", None)
        return d


class MissionQueue:
    def __init__(self, targets: list[Target] | None = None, title: str = "") -> None:
        self.targets: list[Target] = list(targets or [])
        self.title = title

    def __len__(self) -> int:
        return len(self.targets)

    def add(self, target: Target) -> None:
        self.targets.append(target)

    def active(self) -> Target | None:
        return next((t for t in self.targets if t.status == "active"), None)

    def advance(self, store: ProgressStore | None) -> tuple[Target | None, list[Target]]:
        """Activate the next pending target. Targets already recorded as done in ``store``
        are marked already_collected and skipped. Returns (new active target, skipped list)."""
        skipped: list[Target] = []
        names = self._record_names()
        for t in self.targets:
            if t.status == "active":
                return t, skipped
            if t.status != "pending":
                continue
            rec = store.get(names[id(t)], t.uid) if store is not None else None
            if rec is not None and rec.done:
                t.status = "already_collected"
                t.note = f"in your records ({rec.how})"
                skipped.append(t)
                continue
            t.status = "active"
            return t, skipped
        return None, skipped

    def _record_names(self) -> dict[int, str]:
        """id(target) -> name to look it up by in the records. Empty when the target has its own id and shares
        its name with another one ("Hidden Package" twice): the name cannot tell which of them you have."""
        keys = {id(t): normalize(t.name) for t in self.targets}
        count = Counter(keys.values())
        return {id(t): "" if t.uid and count[keys[id(t)]] > 1 else t.name for t in self.targets}

    def recorded(self, store: ProgressStore) -> list[Target]:
        """Targets you already have according to your records."""
        names = self._record_names()
        return [t for t in self.targets if store.is_done(names[id(t)], t.uid)]

    def finish_active(self, status: str, note: str = "") -> Target | None:
        t = self.active()
        if t is not None:
            t.status = status
            t.note = note
        return t

    def match_pending(self, name: str) -> Target | None:
        """A queued (not yet finished) target whose name matches an item seen on screen."""
        key = normalize(name)
        return next((t for t in self.targets if not t.finished and normalize(t.name) == key), None)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.targets:
            out[t.status] = out.get(t.status, 0) + 1
        return out

    def to_json(self) -> str:
        return json.dumps({"title": self.title, "targets": [t.to_dict() for t in self.targets]})

    @classmethod
    def from_json(cls, text: str) -> MissionQueue:
        try:
            data = json.loads(text)
            targets = [Target(**t) for t in data.get("targets", [])]
        except (ValueError, TypeError):
            return cls()
        for t in targets:  # a target left active by a crash/stop is pending again
            if t.status == "active":
                t.status = "pending"
        return cls(targets, data.get("title", ""))
