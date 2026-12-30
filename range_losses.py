"""Shooting range: where did the points of a round go? Compares a round with one in which every target gets two hits on the
body and one on the head without a miss, and gives each lost point one reason, so that the reasons add up to the difference.

A round is a small text file, one JSON object per line. ``range_aim.Sharpshooter`` writes one from what it saw itself, and
``tools/range_hard.py`` one from what really happened in the pretended range. No picture is in it.

    {"round": "2026-12-30 21:14", "score": 7525}
    {"target": 3, "came": 4.1, "went": 7.0, "seen": 4.3, "aimed": 4.9, "off": 0.4}
    {"shot": 5.1, "target": 3, "head": false, "points": 25}
    {"reload": 9.0, "until": 10.7}

``seen`` and ``aimed`` are null when that never happened; ``off``: how many degrees beside the expected place it stood.
A miss is a shot with 0 points; its target is the one that was aimed at.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from shooting_range import BULLSEYE, HIT, Score

WANTED = (HIT, HIT, BULLSEYE)
REASONS = ("never seen", "wrong place", "reloading", "missed", "too slow", "no bullseye", "multiplier")
FAR_OFF = 2.0  # degrees
MOST_OF_IT = 0.4  # reloading for so much of the time that a target stood there


@dataclass
class Target:
    name: int
    came: float
    went: float
    seen: float | None = None
    aimed: float | None = None
    off: float = 0.0


@dataclass
class Shot:
    t: float
    target: int | None
    head: bool
    points: int


@dataclass
class Round:
    name: str = ""
    score: int | None = None  # as the game shows it at the end
    targets: list[Target] = field(default_factory=list)
    shots: list[Shot] = field(default_factory=list)
    reloads: list[tuple[float, float]] = field(default_factory=list)

    def text(self) -> str:
        lines: list[dict] = [{"round": self.name, "score": self.score}]
        lines += [{"target": t.name, "came": t.came, "went": t.went, "seen": t.seen, "aimed": t.aimed, "off": t.off} for t in self.targets]
        lines += [{"shot": s.t, "target": s.target, "head": s.head, "points": s.points} for s in self.shots]
        lines += [{"reload": a, "until": b} for a, b in self.reloads]
        return "\n".join(json.dumps(d) for d in lines) + "\n"

    @classmethod
    def read(cls, text: str) -> Round:
        """A line that cannot be read is left out: a round that was broken off still tells something."""
        out = cls()
        for line in text.splitlines():
            try:
                d = json.loads(line)
                if "round" in d:
                    out.name, out.score = str(d["round"]), None if d.get("score") is None else int(d["score"])
                elif "shot" in d:
                    out.shots.append(Shot(float(d["shot"]), d["target"], bool(d["head"]), int(d["points"])))
                elif "reload" in d:
                    out.reloads.append((float(d["reload"]), float(d["until"])))
                elif "target" in d:
                    seen, aimed = (None if d.get(k) is None else float(d[k]) for k in ("seen", "aimed"))
                    out.targets.append(Target(d["target"], float(d["came"]), float(d["went"]), seen, aimed, float(d.get("off") or 0.0)))
            except (ValueError, KeyError, TypeError, AttributeError):  # half a line, or none of ours: the others still count
                continue
        return out


def best(targets: int) -> int:
    """What so many targets bring without a miss."""
    s = Score()
    for _ in range(targets):
        for points in WANTED:
            s.hit(points == BULLSEYE)
    return s.points


def _why(t: Target, r: Round) -> str:
    if t.seen is None:
        return "wrong place" if abs(t.off) > FAR_OFF else "never seen"
    busy = sum(max(0.0, min(b, t.went) - max(a, t.came)) for a, b in r.reloads)
    if busy > MOST_OF_IT * (t.went - t.came):
        return "reloading"
    if any(s.target == t.name and s.points == 0 for s in r.shots):
        return "missed"
    return "wrong place" if abs(t.off) > FAR_OFF else "too slow"


def losses(r: Round) -> dict[str, int]:
    """Points per reason. Together with the points that were won they are ``best(len(r.targets))``."""
    out = dict.fromkeys(REASONS, 0)
    ideal = Score()
    for t in sorted(r.targets, key=lambda t: t.came):
        hits = [s for s in r.shots if s.target == t.name and s.points > 0]
        head = next((s for s in hits if s.head), None)
        body = [s for s in hits if not s.head]
        slots = [body[0] if body else None, body[1] if len(body) > 1 else None, head or (body[2] if len(body) > 2 else None)]
        for wanted, got in zip(WANTED, slots):
            factor = ideal.factor
            ideal.hit(wanted == BULLSEYE)
            if got is None:
                # the head first knocks it down: the body hits were given away
                out["no bullseye" if head is None and len(body) > 2 else "too slow" if head else _why(t, r)] += wanted * factor
                continue
            base = BULLSEYE if got.head else HIT
            out["no bullseye"] += (wanted - base) * factor
            out["multiplier"] += base * factor - got.points
    return out


def table(rounds: list[Round]) -> str:
    """One line per round, and the sum."""
    short = {"never seen": "unseen", "wrong place": "place", "reloading": "reload", "missed": "missed", "too slow": "slow",
             "no bullseye": "no head", "multiplier": "factor"}
    lines = [f"{'round':18}{'points':>8}{'best':>8}" + "".join(f"{short[k]:>9}" for k in REASONS)]
    total = dict.fromkeys(REASONS, 0)
    for r in rounds:
        lost, won = losses(r), sum(s.points for s in r.shots)
        for k, v in lost.items():
            total[k] += v
        note = "" if r.score is None or r.score == won else f"  the game showed {r.score}"
        lines.append(f"{r.name[:17]:18}{won:8}{best(len(r.targets)):8}" + "".join(f"{lost[k]:9}" for k in REASONS) + note)
    everything = sum(total.values())
    if everything:
        lines.append(f"{'share of the loss':34}" + "".join(f"{total[k] / everything:9.0%}" for k in REASONS))
    return "\n".join(lines)


def main() -> int:
    import sys
    files = [Path(p) for p in sys.argv[1:]]
    if not files:
        print("python range_losses.py ROUND.jsonl [...]")
        return 1
    print(table([Round.read(p.read_text(encoding="utf-8")) for p in files]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
