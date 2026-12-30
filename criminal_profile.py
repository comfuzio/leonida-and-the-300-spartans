"""GTA VI's criminal profile, counted along: what moves it, what a plan would bring, and what the pop-ups in the game said.

The numbers are in ``assets/gta_vi_criminal_profile.json`` with their source. They are not official: Rockstar has published
none, and where one profile ends and the next begins is not known. So everything here is an estimate and says so. Leonida only
counts; it never commits a crime because of these numbers.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from paths import DATA_DIR

log = logging.getLogger(__name__)

DATA_FILE = Path(__file__).resolve().parent / "assets" / "gta_vi_criminal_profile.json"
FILE = DATA_DIR / "criminal-profile.json"
ORDER = ("psycho", "violent", "hardened", "professional")  # from the worst to the best
NEAR = 20.0  # points above the bottom of the scale: from here on it is dangerous
MOST_COUNT = 9999
LAST_WARNING = ("Careful: at the bottom of the scale the character becomes irredeemable, and that cannot be undone. The game "
                "warns several times before; stop at the first warning.")


@lru_cache(maxsize=1)
def facts() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Points:
    """From ``low`` to ``high``. ``unknown``: what nobody has a number for, so it is not counted."""

    low: float = 0.0
    high: float = 0.0
    unknown: tuple[str, ...] = ()

    def text(self) -> str:
        t = signed(self.low) if self.low == self.high else f"{signed(self.low)} to {signed(self.high)}"
        return t + (" points, and some without a known number" if self.unknown else " points")


def signed(v: float) -> str:
    return f"{v:+g}".replace("-", "−") if v else "0"


def one(event: dict, profile: str) -> tuple[float, float] | None:
    """Points for doing this once with this profile; None: not known."""
    by = event.get("points_by_profile", {})
    if profile in by:
        return float(by[profile]), float(by[profile])
    if event.get("points") is not None:
        return float(event["points"]), float(event["points"])
    if "points_range" in event:
        low, high = event["points_range"]
        return float(low), float(high)
    return None


def plan(counts: dict[str, int], profile: str) -> Points:
    """What all of it together would bring, for somebody who has this profile the whole time."""
    low = high = 0.0
    unknown = []
    for e in facts()["events"]:
        n = max(0, int(counts.get(e["id"], 0)))
        if not n:
            continue
        p = one(e, profile)
        if p is None:
            unknown.append(e["id"])
        else:
            low, high = low + n * p[0], high + n * p[1]
    return Points(low, high, tuple(unknown))


def lands(points: float | None, change: Points) -> tuple[float, float] | None:
    """Where that would end on the scale, when it is known where it starts."""
    if points is None:
        return None
    s = facts()["scale"]
    return tuple(min(s["max"], max(s["min"], points + v)) for v in (change.low, change.high))


def warning(profile: str, points: float | None, change: Points) -> str:
    """"" or why this comes near to "irredeemable", which cannot be undone."""
    bottom = facts()["scale"]["min"]
    worse = change.low < 0
    after = lands(points, change)
    if points is not None and points <= bottom + NEAR or after is not None and worse and after[0] <= bottom + NEAR:
        return LAST_WARNING
    if profile == "psycho" and worse:
        return LAST_WARNING
    if points is None and change.low <= -NEAR:
        return "This costs many points, and it is not known how far the bottom of the scale is. " + LAST_WARNING
    return ""


@dataclass
class Book:
    """What the player told and what was counted. In a file, so that it survives a restart."""

    profile: str = "hardened"
    points: float | None = None  # the player's own estimate
    counts: dict[str, int] = field(default_factory=dict)  # the plan: how often each thing
    seen: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ORDER, 0))  # pop-ups in the game
    since: str = ""
    file: Path | None = None

    @classmethod
    def load(cls, file: Path | None = None) -> Book:
        out = cls(file=file or FILE)
        try:
            d = json.loads(out.file.read_text(encoding="utf-8"))
            known = {e["id"] for e in facts()["events"]}
            out.profile = d["profile"] if d.get("profile") in ORDER else out.profile
            if d.get("points") is not None:
                s = facts()["scale"]
                out.points = float(min(s["max"], max(s["min"], float(d["points"]))))
            out.counts = {str(k): _count(v) for k, v in dict(d.get("counts", {})).items() if k in known and _count(v)}
            out.seen.update({k: _count(v) for k, v in dict(d.get("seen", {})).items() if k in ORDER})
            out.since = str(d.get("since", ""))[:10]
        except FileNotFoundError:  # nothing counted yet
            pass
        except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
            log.warning("The criminal profile could not be read completely: %r", exc)
        return out

    def save(self) -> None:
        if self.file is None:
            return
        d = {"profile": self.profile, "points": self.points, "counts": self.counts, "seen": self.seen, "since": self.since}
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            new = self.file.with_suffix(".new")
            new.write_text(json.dumps(d, indent=1), encoding="utf-8")
            os.replace(new, self.file)  # never half a file
        except OSError as exc:
            log.warning("The criminal profile could not be saved: %s", exc)

    def saw(self, icon: str) -> None:
        """A pop-up was seen in the game."""
        self.seen[icon] = min(MOST_COUNT, self.seen.get(icon, 0) + 1)
        self.since = self.since or date.today().isoformat()

    def forget(self) -> None:
        self.seen, self.since = dict.fromkeys(ORDER, 0), ""

    def tally(self) -> str:
        if not any(self.seen.values()):
            return "No pop-up counted yet."
        return ", ".join(f"{k} {n}" for k, n in self.seen.items()) + (f" (since {self.since})" if self.since else "")


def _count(v) -> int:
    return min(MOST_COUNT, max(0, int(v)))
