"""Mission queue: an ordered list of targets (collectibles, trophy steps) the agent works through.

The queue consults the ``ProgressStore`` before each target, so anything you already have,
including items picked up by chance, is skipped instead of driven to again.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from ign_scraper import Guide
from progress import ProgressStore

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
        for t in self.targets:
            if t.status == "active":
                return t, skipped
            if t.status != "pending":
                continue
            if store is not None and store.is_done(t.name):
                rec = store.get(t.name)
                t.status = "already_collected"
                t.note = f"in your records ({rec.how})" if rec else "in your records"
                skipped.append(t)
                continue
            t.status = "active"
            return t, skipped
        return None, skipped

    def finish_active(self, status: str, note: str = "") -> Target | None:
        t = self.active()
        if t is not None:
            t.status = status
            t.note = note
        return t

    def match_pending(self, name: str) -> Target | None:
        """A queued (not yet finished) target whose name matches an item seen on screen."""
        from progress import normalize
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
