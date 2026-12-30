"""Shooting range, second part: the targets come in fixed groups, always the same. ``Book`` remembers them from a round that
was only watched, and ``Marksman`` uses that: it waits already aimed where the next group comes up, chooses whom to shoot
by points per second, and reloads in the gaps. Groundwork as well: the app does not use it yet.

What was learned by playing on a PS5 (December 2026):

* Two hits on the body and then one on the head bring the most; a third one on the body knocks the target down without a
  bullseye. Five hits in a row raise the multiplier, up to x5; a miss sets it back to x1.
* The magazine holds 33. Square reloads while aiming.
* In slow motion the view turns only about half as far for the same push of the stick.

The rules of shooting_range.py stay as they are: never at, or close to, somebody who is a friend or cannot be told.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

from shooting_range import BULLSEYE, HIT, Command, Score, Seen, Shooter, _Track

TOGETHER_S = 1.2  # what comes up within this time of each other is one group
SAME_DEG = 4.0  # the same target again, in another round
MOST_S = 6.0  # more than this is a mistake
LAST_SHOT_S = 0.1  # s before a target goes: no more shots
LATE_S = 4.0  # a group may come so much later than last time; then it is left out
EARLY_S = 1.0  # or so much earlier, both compared with the group before
LAST_S = 2.5  # how long a target stays, when that is not known
WATCH_DEG = 10.0  # how far to look left and right while watching
DUCK_S = 1.6  # s; who comes up again at the same place so soon had only ducked
SHORT_S = 0.4  # seen for less: a mistake of the recogniser
HEAD_R = 0.45  # radius of the head, as a part of half the body's width
BODY = 2  # hits on the body before the one on the head


@dataclass
class Place:
    """One target as it was seen: in degrees of the range, and seconds since the round began."""

    x: float
    y: float
    foe: bool
    begin: float
    end: float
    speed: float = 0.0


@dataclass
class Book:
    """The groups of one range."""

    places: list[Place] = field(default_factory=list)
    gain: float = 0.0  # the turning speed that was learnt meanwhile; 0 = not yet
    delay: float = 0.0

    def groups(self) -> list[list[Place]]:
        out: list[list[Place]] = []
        for p in sorted(self.places, key=lambda p: p.begin):
            if out and p.begin - out[-1][0].begin < TOGETHER_S:
                out[-1].append(p)
            else:
                out.append([p])
        return out

    def add(self, seen: list[Place], new: bool = True) -> None:
        """What another round has shown. Known places get a little more exact. ``new``: others are added; in a round with
        shots somebody who ducks looks like a new one, so then only where nobody is known."""
        known = list(self.places)
        for p in _once(seen):
            if p.end - p.begin < SHORT_S:
                continue
            old = min((o for o in known if o.foe == p.foe and abs(o.begin - p.begin) < LATE_S
                       and math.hypot(o.x - p.x, o.y - p.y) < SAME_DEG), key=lambda o: abs(o.begin - p.begin), default=None)
            if old is None:
                if new or not any(math.hypot(o.x - p.x, o.y - p.y) < SAME_DEG and o.begin - 1 < p.begin < o.end + LATE_S for o in self.places):
                    self.places.append(p)
                continue
            known.remove(old)  # once each
            old.x, old.y = (old.x + p.x) / 2, (old.y + p.y) / 2
            if p.begin < old.begin:  # it was there before the view came round
                old.begin = p.begin
            old.end = max(old.end, p.end)

    def text(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def read(cls, text: str) -> Book:
        try:
            d = json.loads(text)
            out = cls([Place(float(p["x"]), float(p["y"]), p["foe"] is True, float(p["begin"]), float(p["end"]), float(p["speed"]))
                       for p in d["places"]], float(d["gain"]), float(d["delay"]))
        except (ValueError, KeyError, TypeError, AttributeError):
            return cls()
        numbers = [out.gain, out.delay, *(v for p in out.places for v in (p.x, p.y, p.begin, p.end, p.speed))]
        return out if all(map(math.isfinite, numbers)) else cls()


def _once(seen: list[Place]) -> list[Place]:
    """Somebody who ducks for a moment and comes up at the same place is one target, not two."""
    out: list[Place] = []
    for p in sorted(seen, key=lambda p: p.begin):
        same = next((o for o in reversed(out) if o.foe == p.foe and -0.3 < p.begin - o.end < DUCK_S
                     and math.hypot(o.x + o.speed * (p.begin - o.begin) - p.x, o.y - p.y) < SAME_DEG / 2), None)
        if same is None:
            out.append(Place(**asdict(p)))
        else:
            same.end = max(same.end, p.end)
    return out


class Marksman(Shooter):
    """A ``Shooter`` that knows the groups. ``watch``: only look on, press nothing but the stick, and fill the book."""

    LAST_SHOT = LAST_SHOT_S
    LEAD = 0.25  # s: be there so much before the group
    HEAD_ROOM = 0.45  # as a part of the head's radius: how exactly it has to be aimed

    def __init__(self, book: Book | None = None, watch: bool = False, magazine: int = 33, **kw) -> None:
        self.book, self.watch = book if book is not None else Book(), watch
        if self.book.gain > 0:
            kw = {"gain": self.book.gain, "delay": self.book.delay, **kw}
        self.score = Score()  # what it believes; a real display would be better
        super().__init__(magazine=magazine, **kw)

    def _reset(self) -> None:
        super()._reset()
        self._begun: float | None = None
        self._now_t = 0.0
        self._notes: list[Place] = []
        self._hurt: list[tuple[float, float, float, int]] = []  # who ducked with hits: when, where, how many
        self._groups = self.book.groups()
        self._group = 0
        self._late = 0.0  # how much later than last time the groups come at the moment, or earlier
        self._came: set[int] = set()
        self._aimed_at_head = False
        self.score = Score()

    # ------------------------------------------------------------ one step
    def update(self, now: float, seen: list[Seen], on_range: bool = True, slow: float = 1.0) -> Command:
        """``slow``: how far the view turns for the same push of the stick, compared with normal; about 0.5 in slow motion."""
        if self._begun is None:
            self._begun = now
        self._now_t, self._slow = now, slow
        was = self.active
        c = super().update(now, seen, on_range)
        if was and self.active:
            self._write_down(now)
        # The stick has to be pushed further for the same turn.
        if slow < 1.0 and (c.turn or c.tilt):
            turn, tilt = (max(-1.0, min(1.0, v / slow)) for v in (c.turn, c.tilt))
            self._now = (turn * slow, tilt * slow)
            c = Command(turn, tilt, c.fire, c.reload)
        return c

    def stop(self) -> None:
        if self.active and self._begun is not None:
            self.book.add(self._notes, new=self.watch or not self.book.places)
            if self.learn and len(self._moves) >= 25:
                self.book.gain, self.book.delay = self.gain, self.delay
            self._notes = []
        super().stop()

    def _write_down(self, now: float) -> None:
        """Where and when everybody came up. Which group is on is told by where, not only by when."""
        for tr in self._tracks:
            if tr.foe is None:
                continue
            x, y = tr.where(self.gain, tr.last)
            t = tr.last - self._begun
            p = tr.note
            if p is None or p.foe != tr.foe:
                tr.note = Place(x, y, tr.foe, t, t)
                self._notes.append(tr.note)
                self._found(x, y, t)
                # Somebody who ducked and comes up again still has the hits from before.
                tr.body = max([n for when, hx, hy, n in self._hurt if now - when < 4.0 and math.hypot(hx - x, hy - y) < 2.0], default=tr.body)
            else:
                p.end, p.speed = t, tr.speed(self.gain) or 0.0

    def _found(self, x: float, y: float, t: float) -> None:
        """Somebody came up: which group is that? The one that fits the place and changes the delay least; one that would
        skip another group has to fit much better."""
        fits = []
        for i in range(self._group, min(len(self._groups), self._group + 3)):
            for p in self._groups[i]:
                late = t - p.begin
                if math.hypot(p.x - x, p.y - y) < SAME_DEG and -EARLY_S < late - self._late < LATE_S and -MOST_S / 2 < late < MOST_S:
                    fits.append((abs(late - self._late) + 1.5 * (i - self._group), i, late))
        if not fits:
            return
        _, i, late = min(fits)
        # Whoever was looked at too late seems to come late: within a group the smallest number is the best one.
        if i not in self._came or -0.7 < late - self._late < 0:
            self._late = late
        self._group = i
        self._came.add(i)

    def _next(self, now: float) -> list[Place] | None:
        """The group that is expected now, or next."""
        t = now - self._begun - self._late
        while self._group < len(self._groups):
            g = self._groups[self._group]
            if self._group in self._came:
                if t < max(p.end for p in g) and any(tr.foe for tr in self._tracks):
                    return g
            elif t < g[0].begin + LATE_S / 2:
                return g
            self._group += 1
        return None

    # ------------------------------------------------------------ what to do
    def _aim(self, tr: _Track) -> tuple[float, bool]:
        """How far above its middle to aim, and whether that is the head."""
        return (tr.head, True) if tr.head and (tr.body >= BODY or not self._time_for_more(tr)) else (0.0, False)

    def _time_for_more(self, tr: _Track) -> bool:
        return self._left(tr) > (BODY + 1 - tr.body) * (self.PAUSE + 0.06) + self.delay

    def _left(self, tr: _Track) -> float:
        """Seconds until it is likely to be gone."""
        end = self._end(tr)
        t = self._now_t - self._begun
        return end - t if end is not None else (tr.note.begin if tr.note else t) + LAST_S - t

    def _end(self, tr: _Track) -> float | None:
        """When it goes, if the book knows it."""
        n = tr.note
        if n is None:
            return None
        return max((p.end + self._late for p in self.book.places if p.foe and math.hypot(p.x - n.x, p.y - n.y) < SAME_DEG
                    and -EARLY_S < n.begin - p.begin - self._late and n.begin < p.end + self._late), default=None)

    def _off(self, now: float, tr: _Track) -> tuple[float, float]:
        x, y = super()._off(now, tr)
        return x, y + (self._aim(tr)[0] if tr.foe else 0.0)

    def _top(self) -> float:
        """Degrees per second at full stick."""
        return self.gain

    def _choose(self, now: float) -> _Track | None:
        """Whoever brings the most points per second, with the way there."""
        if self.watch:
            return None
        able = [tr for tr in self._tracks if tr.foe and now >= tr.waits_until]
        if self._target in able and self._target.body:
            return self._target  # the head is worth the most: finish it

        def worth(tr: _Track) -> float:
            head_only = self._aim(tr)[1]
            shots = 1 if head_only or not tr.head else BODY + 1 - tr.body
            points = (BULLSEYE + (shots - 1) * HIT) * self.score.factor
            points += 40 * shots * (self.score.factor < Score.MOST)  # every hit brings the next multiplier nearer
            took = 0.15 + math.hypot(*self._off(now, tr)) / (0.6 * self._top()) + shots * self.PAUSE
            return points / took * (0.2 if self._left(tr) < 0.1 else 1.0) * (1.2 if tr is self._target else 1.0)
        self._target = max(able, key=worth, default=None)
        return self._target

    def _may_fire(self, now: float, tr: _Track) -> bool:
        if self.watch or not super()._may_fire(now, tr):
            return False
        if self._end(tr) is not None and self._left(tr) < self.LAST_SHOT:
            return False  # the shot would come too late, and a miss costs the multiplier
        if self._friend_comes(now):
            return False
        head = self._aim(tr)[1]
        if head and math.hypot(*self._off(now, tr)) > self.HEAD_ROOM * (tr.round or HEAD_R * tr.size):
            return False
        self._aimed_at_head = head
        return True

    def _friend_comes(self, now: float) -> bool:
        """The book knows somebody who must not be hit and who comes up right here about now, before a picture can show it."""
        t = now - self._begun - self._late
        x, y = self._turned[-1] * self.gain, self._tilted[-1] * self.gain
        return any(not p.foe and p.begin - 0.6 < t < p.begin + 1.0 and math.hypot(p.x - x, p.y - y) < SAME_DEG for p in self.book.places)

    def _fired(self, now: float, tr: _Track) -> None:
        if self._aimed_at_head or not tr.head:
            super()._fired(now, tr)  # wait and see what happened
        else:
            tr.body += 1
            self._hurt = [h for h in self._hurt if now - h[0] < 4.0] + [(now, *tr.where(self.gain, now), tr.body)]
        self.score.hit(self._aimed_at_head)

    def _wants_reload(self, now: float) -> bool:
        if self.watch or self.shots >= self.magazine:
            return False
        if self.shots <= 0:
            return True
        if any(tr.foe for tr in self._tracks) or now - self._last_foe < 0.2:
            return False
        g = self._next(now)
        if g is None:
            return self.shots <= self.magazine // 2 and now - self._last_foe > 0.35
        gap = g[0].begin + self._late - (now - self._begun)
        need = (BODY + 1) * sum(p.foe for p in g)
        return gap > self.reload_s and self.shots <= self.magazine // 2 or self.shots < need and gap > 0.0

    def _idle(self, now: float) -> tuple[float, float]:
        """Nobody to shoot: wait where the next one comes up."""
        if self.watch:  # slowly to and fro: nearly everything stays in the picture, and the turning speed can be learnt
            here = self._turned[-1] * self.gain
            if abs(here - self._side * WATCH_DEG) < 1.0:
                self._side = -self._side
            return max(-1.5, min(1.5, self._side * WATCH_DEG - here)), -self._tilted[-1] * self.gain
        g = self._next(now)
        foes = [p for p in g or [] if p.foe]
        if not foes:
            return super()._idle(now)
        first = min(foes, key=lambda p: (round(p.begin, 1), abs(p.x - self._turned[-1] * self.gain)))
        return first.x - self._turned[-1] * self.gain, first.y - self._tilted[-1] * self.gain
