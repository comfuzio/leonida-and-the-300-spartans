"""Shooting range: whom to shoot, when, and how far to turn. Groundwork: the app does not use it yet.

It gets what a recogniser sees in the picture (``Seen``: where, how big, friend or not) and answers with a
``Command``: turn, fire, reload. It knows no pictures and no controller, so ``tools/range_sim.py`` can play whole
rounds with it. What it has to cope with, from playing on a PS5:

* Pictures are old when they arrive and buttons take time as well: together ``delay`` seconds.
* How far the view turns for a push of the stick differs a lot from what one expects (68 % in one round), so it
  is measured while playing, and so is the delay.
* Targets walk, hide and stand close to people who must not be hit.

It only acts between ``start()`` and ``stop()``, and stops by itself when the range is no longer on screen. It
never fires at, or close to, something that is a friend or that it cannot tell.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field

import numpy as np

BULLSEYE, HIT = 100, 25
TOGETHER = 3.0  # degrees per second
CALM = 15.0  # degrees per second: slower than this, the picture tells the truth about who walks


class Score:
    """The game's counting, as its own display showed it in 14 real rounds: every 5 hits in a row raise the multiplier, up to x5.
    A miss empties the bar below it and takes one step away: x4 becomes x3, not x1."""

    MOST = 5

    def __init__(self) -> None:
        self.points = self.hits = self.bullseyes = self.misses = self.row = 0

    @property
    def factor(self) -> int:
        return min(self.MOST, 1 + self.row // 5)

    def hit(self, bullseye: bool) -> int:
        won = (BULLSEYE if bullseye else HIT) * self.factor
        self.points += won
        self.hits += 1
        self.bullseyes += bullseye
        self.row = min(5 * self.MOST, self.row + 1)
        return won

    def miss(self) -> None:
        self.misses += 1
        self.row = max(0, 5 * (self.factor - 2))


@dataclass(frozen=True)
class Seen:
    """Something in the picture, in degrees from the crosshair (right and up are positive)."""

    x: float
    y: float
    size: float  # half its width
    foe: bool | None  # None: cannot tell
    head: float = 0.0  # how far above (x, y) the head is; 0 = not known
    round: float = 0.0  # half as wide as the head; 0 = not known


@dataclass(frozen=True)
class Command:
    turn: float = 0.0  # right stick, -1..1
    tilt: float = 0.0
    fire: bool = False
    reload: bool = False


@dataclass
class _Track:
    """One target over time, in degrees of the range (0 = where the view was at the start)."""

    samples: list[tuple[float, float, float, float, float]] = field(default_factory=list)  # t, turned, tilted, x, y
    size: float = 1.0
    foe: bool | None = None
    waits_until: float = 0.0  # shot at: wait and see what happened
    head: float = 0.0  # how far above its middle
    round: float = 0.0  # half as wide as the head, if that is known
    body: int = 0  # hits there so far (range_plan.py)
    note: object = None  # what range_plan.py remembers about it
    calm: float = CALM
    steady: int = 1  # its place is the average of so many pictures
    sure: int = 0  # pictures in which it certainly was a target, one after another
    unsure: int = 0  # and since then pictures in which it could not be told

    @property
    def last(self) -> float:
        return self.samples[-1][0]

    def where(self, gain: float, t: float) -> tuple[float, float]:
        s, v = self.samples[-self.steady:], self.speed(gain) or 0.0
        return (sum(a[1] * gain + a[3] + v * (t - a[0]) for a in s) / len(s), sum(a[2] * gain + a[4] for a in s) / len(s))

    def speed(self, gain: float) -> float | None:
        """Degrees per second to the right. Only from pictures between which the view hardly turned: in a quick
        turn a small mistake in ``gain`` looks like somebody running. None: not enough of those yet."""
        way = time = 0.0
        for a, b in zip(self.samples, self.samples[1:]):
            dt = b[0] - a[0]
            if dt > 0 and abs(b[1] - a[1]) * gain < self.calm * dt:
                way += (b[1] - a[1]) * gain + b[3] - a[3]
                time += dt
        return way / time if time > 0.09 else None


class Shooter:
    ROOM = 0.3  # how exactly it has to be aimed, as a part of half the width
    OLD = 0.05  # s: older than this, a target's last picture is not good enough to fire at it
    TRACK_CALM, STEADY = CALM, 1
    FORGET = 0.25  # s without seeing it: the target is gone
    PAUSE = 0.28  # s between two shots
    HIDDEN = 3.0  # s: so long somebody who is no target and is not seen any more counts as still there
    GLIMPSE, GLIMPSE_S = 3, 0.5  # seen in fewer pictures than this: likely a mistake of the reader, so it counts only so long
    NOT_LEARNT = 2.0  # degrees more until the turning speed has been measured
    KEEP_AWAY = 0.8  # degrees between the shot and anybody who is not a certain target

    def __init__(self, gain: float = 90.0, delay: float = 0.15, magazine: int = 6, reload_s: float = 1.8,
                 sweep: float = 25.0, learn: bool = True) -> None:
        """``gain``: degrees per second at full stick, the first guess. ``sweep``: how far to look left and right
        while nothing is there."""
        self.gain = self._first_gain = gain
        self.delay, self.magazine, self.reload_s, self.sweep, self.learn = delay, magazine, reload_s, sweep, learn
        self.active = False
        self._reset()

    def _reset(self) -> None:
        self.shots = self.magazine
        self._tracks: list[_Track] = []
        # what the stick did: time, and the sum of push x time so far, sideways and up
        self._t: list[float] = []
        self._turned: list[float] = []
        self._tilted: list[float] = []
        self._now: tuple[float, float] = (0.0, 0.0)  # the push since the last call
        self._busy_until = 0.0
        self._last_shot = self._last_foe = -math.inf
        self._side = 1.0
        self._moves: deque[tuple[float, float, float]] = deque(maxlen=120)  # from, to, how far the picture moved
        self._seen_at: float | None = None
        self._target: _Track | None = None
        self._count = 0
        self._learnt = False
        self._hidden: list[tuple[float, float, float, float, float, float]] = []  # when, where, how big, how high the head, how fast

    def start(self) -> None:
        self._reset()
        self.active = True

    def stop(self) -> None:
        self.active = False
        self._now = (0.0, 0.0)

    # ------------------------------------------------------------ one step
    def update(self, now: float, seen: list[Seen], on_range: bool = True) -> Command:
        """``seen``: the newest picture. ``on_range``: the range's own display is on screen."""
        if self.active and not on_range:
            self.stop()
        if not self.active:
            return Command()
        self._remember(now)
        self._match(now, seen)
        self._learn()
        if any(tr.foe for tr in self._tracks):
            self._last_foe = now
        if now < self._busy_until:  # reloading: the view may go on turning
            return self._turn(now, self._choose(now))
        if self._wants_reload(now):
            self.shots, self._busy_until = self.magazine, now + self.reload_s
            return Command(reload=True)
        target = self._choose(now)
        if target is not None and self._may_fire(now, target):
            self.shots -= 1
            self._last_shot = now
            self._fired(now, target)
            self._now = (0.0, 0.0)
            return Command(fire=True)
        return self._turn(now, target)

    def _wants_reload(self, now: float) -> bool:
        return self.shots <= 0 or (self.shots <= self.magazine // 2 and now - self._last_foe > 0.35)

    def _fired(self, now: float, tr: _Track) -> None:
        tr.waits_until = now + self.delay + 0.15

    # ------------------------------------------------------------ where am I, where are they
    def _remember(self, now: float) -> None:
        dt = min(0.2, now - self._t[-1]) if self._t else 0.0
        self._turned.append((self._turned[-1] if self._turned else 0.0) + self._now[0] * dt)
        self._tilted.append((self._tilted[-1] if self._tilted else 0.0) + self._now[1] * dt)
        self._t.append(now)
        if len(self._t) > 400:
            del self._t[:200], self._turned[:200], self._tilted[:200]

    def _at(self, t: float) -> tuple[float, float]:
        """How far the stick had been pushed at ``t`` (between two calls: in proportion)."""
        i = bisect_right(self._t, t)
        if i == 0:
            return self._turned[0], self._tilted[0]
        if i == len(self._t):
            return self._turned[-1], self._tilted[-1]
        part = (t - self._t[i - 1]) / (self._t[i] - self._t[i - 1])
        return tuple(v[i - 1] + part * (v[i] - v[i - 1]) for v in (self._turned, self._tilted))

    def _match(self, now: float, seen: list[Seen]) -> None:
        """Which of the things in the picture is which of those before? The closest pairs first."""
        t = now - self.delay
        turned, tilted = self._at(t)
        pairs = []
        for i, s in enumerate(seen):
            x, y = turned * self.gain + s.x, tilted * self.gain + s.y
            for tr in self._tracks:
                px, py = tr.where(self.gain, t)
                off = math.hypot(px - x, py - y)
                # the faster the view turned since, the less certain the place
                room = 1.0 + s.size + 0.5 * self.gain * abs(turned - tr.samples[-1][1])
                if off < room and {tr.foe, s.foe} != {True, False}:  # nobody turns from a target into a friend
                    pairs.append((off, i, tr))
        moved, found, taken = [], {}, set()
        for _, i, tr in sorted(pairs, key=lambda p: p[0]):
            if i in found or id(tr) in taken:
                continue
            found[i] = tr
            taken.add(id(tr))
            if self._seen_at is not None and abs(tr.samples[-1][0] + self.delay - self._seen_at) < 1e-6:
                moved.append(tr.samples[-1][3] - seen[i].x)
        if moved:
            self._moves.append((self._seen_at, now, sorted(moved)[len(moved) // 2]))
        self._seen_at = now
        for i, s in enumerate(seen):
            if i not in found:
                self._tracks.append(tr := _Track(calm=self.TRACK_CALM, steady=self.STEADY))
                found[i] = tr
            tr = found[i]
            tr.samples.append((t, turned, tilted, s.x, s.y))
            del tr.samples[:-10]
            tr.size, tr.foe, tr.head, tr.round = s.size, self._believe(tr, s.foe), s.head, s.round
        self._hidden = [h for h in self._hidden if now - h[0] < self.HIDDEN]
        for tr in self._tracks:
            if t - tr.last >= self.FORGET and not tr.foe:
                since = now if len(tr.samples) >= self.GLIMPSE else now - self.HIDDEN + self.GLIMPSE_S
                self._hidden.append((since, *tr.where(self.gain, now), tr.size, tr.head, tr.speed(self.gain) or 0.0))
        self._tracks = [tr for tr in self._tracks if t - tr.last < self.FORGET]

    def _believe(self, tr: _Track, foe: bool | None) -> bool | None:
        return foe

    def _learn(self) -> None:
        """Turning speed and delay together: for which delay do the pushes of the stick explain best how the
        picture moved? Looking at one of them alone gives a wrong answer for both."""
        self._count += 1
        if not self.learn or self._count % 8 or len(self._moves) < 25:
            return
        t0, t1, moved = np.array(self._moves).T
        if np.abs(moved).sum() < 25:
            return  # hardly turned yet
        delays = np.arange(0.05, 0.36, 0.01)[:, None]
        pushed = np.interp(t1 - delays, self._t, self._turned) - np.interp(t0 - delays, self._t, self._turned)
        gains = (pushed * moved).sum(1) / np.maximum((pushed ** 2).sum(1), 1e-9)
        left = np.abs(moved - gains[:, None] * pushed).sum(1)
        best = int(left.argmin())
        if left[best] < 0.4 * np.abs(moved).sum() and 0.3 < gains[best] / self._first_gain < 3.0:
            self._learnt = True
            self.gain += 0.5 * (float(gains[best]) - self.gain)
            self.delay += 0.5 * (float(delays[best, 0]) - self.delay)

    def _off(self, now: float, tr: _Track) -> tuple[float, float]:
        """Where ``tr`` will be, seen from the crosshair, when a button pressed now arrives in the game."""
        x, y = tr.where(self.gain, now)
        return x - self._turned[-1] * self.gain, y - self._tilted[-1] * self.gain

    # ------------------------------------------------------------ what to do
    def _choose(self, now: float) -> _Track | None:
        able = [tr for tr in self._tracks if tr.foe and now >= tr.waits_until]
        if self._target not in able:
            self._target = min(able, key=lambda tr: math.hypot(*self._off(now, tr)), default=None)
        return self._target

    def _may_fire(self, now: float, tr: _Track) -> bool:
        if tr.speed(self.gain) is None or now - self.delay - tr.last > self.OLD or now - self._last_shot < self.PAUSE:
            return False  # hardly seen yet, or not in the newest picture
        if abs(self._turned[-1] - self._at(now - self.delay)[0]) * self.gain > CALM * self.delay:
            return False  # still turning: the newest picture shows another place
        x, y = self._off(now, tr)
        if math.hypot(x, y) > self.ROOM * tr.size or abs(tr.speed(self.gain)) > 15.0:
            return False  # nobody runs that fast: two people were mixed up
        speeds = [v for q in self._tracks if (v := q.speed(self.gain)) is not None]
        if len(speeds) > 1 and (min(speeds) > TOGETHER or max(speeds) < -TOGETHER):
            return False  # everybody "runs" the same way: that is the view, which turns differently than believed
        lead = tr.samples[-1][3]  # where the newest picture shows it
        for other in self._tracks:
            if other is tr or other.foe:
                continue
            # judged by the plan and by the newest picture as it is: both must leave room
            ox, oy = self._off(now, other)
            near = min(math.hypot(ox, oy), math.hypot(other.samples[-1][3], other.samples[-1][4]),
                       abs(other.samples[-1][3] - lead) + abs(oy), math.hypot(ox, oy + other.head))  # nor their head
            speed = other.speed(self.gain)
            if near < other.size + self.keep_away + 0.1 * abs(8.0 if speed is None else speed):
                return False
        # Who has just ducked may come up again at any moment.
        here = self._turned[-1] * self.gain, self._tilted[-1] * self.gain
        return all(math.hypot(x + v * (now - t) - here[0], y + up - here[1]) > size + self.keep_away + 0.2 * abs(v)
                   for t, x, y, size, head, v in self._hidden for up in (0.0, head))

    @property
    def keep_away(self) -> float:
        """More room until it is known how fast the view turns in this round."""
        return self.KEEP_AWAY + (0.0 if self._learnt or not self.learn else self.NOT_LEARNT)

    def _idle(self, now: float) -> tuple[float, float]:
        """Nobody there: look around, not too fast to see."""
        here = self._turned[-1] * self.gain
        if abs(here - self._side * self.sweep) < 2.0:
            self._side = -self._side
        return max(-8.0, min(8.0, self._side * self.sweep - here)), -self._tilted[-1] * self.gain

    def _turn(self, now: float, target: _Track | None) -> Command:
        if target is not None:
            x, y = self._off(now, target)
            x += 0.05 * (target.speed(self.gain) or 0.0)  # keep up with somebody who walks
        else:
            x, y = self._idle(now)
        push = [max(-1.0, min(1.0, v / (self.gain * 0.09))) for v in (x, y)]
        self._now = (push[0], push[1])
        return Command(turn=push[0], tilt=push[1])
