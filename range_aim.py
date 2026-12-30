"""Shooting range, fourth part: one closed aiming loop for all ranges. Look, predict, turn, look at the error again, and fire only
inside the target and with a calm view. Groundwork: the app does not use it yet.

``Marksman`` (range_plan.py) believes that the view turns in proportion to the stick. In the game it does not: there is a dead zone,
a curve, another speed sideways than up and in slow motion, and a target slows the crosshair. So ``Sharpshooter``

* measures in every picture how far the background moved (range_place.moved) and takes that for the truth about the view. Its
  own idea of the stick only bridges the time until the next picture is there. This is the idea of a Smith predictor.
* learns that idea in the first seconds of every round with a few pushes to and fro: dead zone, curve, delay, and one speed each
  for normal, aiming and focus, sideways and up (``Stick``).
* looks at the score after every shot, and does not fire again before it knows what the last one did. After a miss it aims at the
  body and more strictly; after two in a row it stops firing and measures again.
"""

from __future__ import annotations

import math
from collections import deque
from itertools import product

import numpy as np

from range_losses import Round, Shot, Target
from range_plan import Book, Marksman, Place
from shooting_range import Command, Seen, _Track

PULSES = (1.0, -1.0, 0.7, -0.7, 0.85, -0.85)  # to and fro: the view is back where it was
PULSE_S = 0.2
FOCUS = 0.5  # how much slower the view turns in focus, until it is measured
STILL = 0.02  # a push below this is none


class Stick:
    """How far the view turns for a push of the stick: degrees per second = speed * ((push - dead) / (1 - dead)) ** curve."""

    DEAD, CURVE = (0.0, 0.05, 0.1, 0.15, 0.2), (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)  # measured in the game: about 3.8
    DELAYS = np.arange(0.08, 0.66, 0.02)  # measured: 0.22 s in one setup, 0.5 s in another
    LEAST = 4.0  # degrees of turning, before a speed is believed

    def __init__(self, speed: float = 30.0, delay: float = 0.25) -> None:
        self.first, self.delay, self.dead, self.curve = speed, delay, 0.1, 3.5
        self.speeds: dict[tuple[str, int], float] = {}  # (normal, aim or focus; 0 sideways, 1 up)
        self.learnt = False
        self.forget()

    def forget(self) -> None:
        """What was measured so far does not count any more; what was learnt stays until there is something better."""
        self.pushes: deque[tuple[float, float, float]] = deque(maxlen=400)  # when, and the push from then on
        self.moves: deque[tuple[float, float, float, float, str]] = deque(maxlen=150)

    def speed(self, mode: str, axis: int) -> float:
        for key, factor in (((mode, axis), 1.0), ((mode, 0), 1.0), (("aim", axis), FOCUS if mode == "focus" else 1.0),
                            (("aim", 0), FOCUS if mode == "focus" else 1.0)):
            if key in self.speeds:
                return self.speeds[key] * factor
        return self.first * (FOCUS if mode == "focus" else 1.0)

    def rate(self, push: float, mode: str, axis: int = 0) -> float:
        """Degrees per second for a push."""
        p = max(0.0, (abs(push) - self.dead) / (1 - self.dead)) ** self.curve
        return math.copysign(p * self.speed(mode, axis), push)

    def push(self, rate: float, mode: str, axis: int = 0) -> float:
        """The push for so many degrees per second."""
        part = min(1.0, abs(rate) / self.speed(mode, axis))
        return 0.0 if part < 0.002 else math.copysign(self.dead + (1 - self.dead) * part ** (1 / self.curve), rate)

    def learn(self) -> bool:
        """Which delay, dead zone and curve explain best how the pictures moved? The speeds follow from that."""
        if len(self.moves) < 12 or len(self.pushes) < 12:
            return False
        t0, t1 = (np.array([m[i] for m in self.moves]) for i in (0, 1))
        moved = np.array([m[2:4] for m in self.moves])
        modes = np.array([m[4] for m in self.moves])
        whole = np.abs(moved).sum(0)
        if whole[0] < 2 * self.LEAST:
            return False
        when = np.array([p[0] for p in self.pushes])
        push = np.array([p[1:3] for p in self.pushes])
        step = np.diff(when, append=when[-1])[:, None]
        t = np.concatenate([t0[None] - self.DELAYS[:, None], t1[None] - self.DELAYS[:, None]])
        best = None
        for dead, curve in product(self.DEAD, self.CURVE):
            p = np.sign(push) * np.maximum(0.0, (np.abs(push) - dead) / (1 - dead)) ** curve
            way = np.vstack([np.zeros((1, 2)), np.cumsum(p * step, 0)[:-1]])
            both = np.stack([np.interp(t, when, way[:, a]) for a in (0, 1)], -1)
            n = len(self.DELAYS)
            turned = both[n:] - both[:n]  # delay, picture, axis
            left, speeds = np.zeros(n), {}
            for mode in set(modes):
                m = modes == mode
                for a in (0, 1):
                    x, y = turned[:, m, a], moved[m, a]
                    if np.abs(y).sum() < self.LEAST:
                        left += np.abs(y).sum()
                        continue
                    g = (x * y).sum(1) / np.maximum((x ** 2).sum(1), 1e-9)
                    left += np.abs(y - g[:, None] * x).sum(1)
                    speeds[str(mode), a] = g
            i = int(left.argmin())
            if best is None or left[i] < best[0]:
                best = float(left[i]), dead, curve, float(self.DELAYS[i]), {k: float(g[i]) for k, g in speeds.items()}
        left, dead, curve, delay, speeds = best
        speeds = {k: v for k, v in speeds.items() if 0.1 < v / self.first < 4.0}
        if left > 0.35 * whole.sum() or not speeds:
            return False
        self.dead, self.curve, self.delay, self.learnt = dead, curve, delay, True
        self.speeds.update(speeds)
        return True


class Sharpshooter(Marksman):
    """``update`` needs more than its parents: ``new``: there is a new picture; ``moved``: how far the view turned since the last one
    in degrees (None: cannot tell); ``mode``: "normal", "aim" or "focus"; ``points``: the score on the display (None: not read);
    ``view``: where it looks compared with the start picture, if that could be told. It takes away what adds up over time;
    ``bullets``: what the display says is left in the magazine (None: not read). How many fit in is learned from it."""

    REACH = 0.10  # s in which an error is to be gone
    FORGET = 0.3
    KEEP_AWAY = 1.4  # degrees; with 0.8 it hit 3 friends in 200 rounds, and this costs about a twentieth of the points
    OLD = 0.12  # a picture may be missing: the way since then is known well enough, and counts as doubt
    STEADY = 4
    TRACK_CALM = 150.0  # the turning is measured, not believed: who walks can be seen while turning as well
    CERTAIN, UNSURE = 4, 2  # pictures
    HEAD_ROOM = 0.45
    ROOM = BODY_ROOM = 0.45  # as a part of half the width
    STRICT = 0.6  # stricter after a miss
    BODY_LEAST, HEAD_LEAST = 0.2, 0.1  # degrees: more exactly it does not try to aim. Small heads are only 0.4 wide
    HEAD_DOUBT = 0.4  # the game slows the view on a target, so the way from chest to head is shorter than believed
    DOUBT, WALKS = 0.2, 0.02  # of the way since the newest picture; s of a walking target's way
    KNOWN_S, GIVE_UP_S = 0.05, 0.4  # so long after a shot, and the delay, the score has to have changed; and then it was not readable
    AGAIN_S = 4 * PULSE_S  # s of measuring after two misses

    def __init__(self, book: Book | None = None, watch: bool = False, stands: tuple[float, float] = (0.0, 0.0), name: str = "",
                 heads_from: int | None = None, **kw) -> None:
        """``stands``: how far the view is turned at the start, compared with the start picture (range_place.compare).
        ``heads_from``: from this multiplier on aim at heads only. Players advise it for x5; in the simulation it costs points."""
        self.heads_from = heads_from
        self.stick, self._stands, self._name = Stick(kw.pop("gain", 30.0), kw.pop("delay", 0.25)), stands, name
        super().__init__(book, watch, gain=1.0, delay=self.stick.delay, **kw)

    def _reset(self) -> None:
        super()._reset()
        self.gain = 1.0  # everything in here is in degrees already
        self._mode = "aim"
        self._truth = list(self._stands)  # where the newest picture looked
        self._picture: float | None = None
        self._pulse = [(self.PULSE_AT + i * PULSE_S, p) for i, p in enumerate(PULSES)]
        self._pulse_end = self.PULSE_AT + len(PULSES) * PULSE_S
        self._checked = 0.0
        self._points: int | None = None
        self._pending: tuple[float, _Track, bool, int | None] | None = None
        self.row = 0  # misses in a row
        self.noticed: list[tuple[float, float]] = []  # when a miss happened and when it was noticed
        self._diary, self._ids = Round(self._name), {}
        self._reload_from = 0.0
        self._bullets: int | None = None  # what the newest picture said
        self._fits: int | None = None  # the most that was ever in the magazine
        self._shot_at: list[float] = []
        self._reloaded = -9.0
        self._target = None
        self._i, self._hit_places, self._came_at, self._gone_at, self._since = 0, set(), None, None, 0.0

    PULSE_AT = 0.1

    # ------------------------------------------------------------ one step
    def update(self, now: float, seen: list[Seen], on_range: bool = True, new: bool = False, moved: tuple[float, float] | None = None,
               mode: str = "aim", points: int | None = None, view: tuple[float, float] | None = None,
               bullets: int | None = None) -> Command:
        if self.active and on_range:
            self._new, self._moved, self._view, self._mode = new, moved, view, mode if new else self._mode
            if new:
                self._look_at_score(now, points)
                self._look_at_bullets(now, bullets)
        c = super().update(now, seen, on_range)
        if self.active:
            self.stick.pushes.append((now, *self._now))
            if c.fire:
                self._shot_at = [t for t in self._shot_at if now - t < 2.0] + [now]
            if c.reload:
                self._reloaded = now
                self._diary.reloads.append((round(now - self._begun, 2), round(now - self._begun + self.reload_s, 2)))
        return c

    def stop(self) -> None:
        if self.active:
            learn, self.learn = self.learn, False  # the book keeps the old kind of turning speed, which is none of ours
            super().stop()
            self.learn = learn
            self._diary.score = self._points
        super().stop()

    # ------------------------------------------------------------ where the view is
    def _remember(self, now: float) -> None:
        dt = min(0.2, now - self._t[-1]) if self._t else 0.0
        for way, push, axis, start in ((self._turned, self._now[0], 0, self._stands[0]), (self._tilted, self._now[1], 1, self._stands[1])):
            way.append((way[-1] if way else start) + self.stick.rate(push, self._mode, axis) * dt)
        self._t.append(now)
        if len(self._t) > 400:
            del self._t[:200], self._turned[:200], self._tilted[:200]
        if not self._new:
            return
        guess = self._at(now - self.delay)
        if self._moved is None or self._picture is None:
            self._truth = list(guess)
        else:
            self._truth = [a + b for a, b in zip(self._truth, self._moved)]
            self.stick.moves.append((self._picture, now, *self._moved, self._mode))
        self._picture = now
        if self._view is not None:
            off = [v - t for v, t in zip(self._view, self._truth)]
            if math.hypot(*off) > 1.0:  # lost, after the stream hung: everything known so far lies elsewhere
                for tr in self._tracks:
                    tr.samples = [(t, a + off[0], b + off[1], x, y) for t, a, b, x, y in tr.samples]
                self._truth = list(self._view)
        # what the picture shows is true: everything after it moves along
        for way, true, g in zip((self._turned, self._tilted), self._truth, guess):
            way[:] = [w + true - g for w in way]

    def _match(self, now: float, seen: list[Seen]) -> None:
        if self._new:
            super()._match(now, seen)

    def _believe(self, tr: _Track, foe: bool | None) -> bool | None:
        """One picture in which it cannot be told does not turn a known target into a stranger. ``_may_fire`` still waits."""
        if foe is None and tr.foe and tr.sure >= self.CERTAIN and tr.unsure < self.UNSURE:
            tr.unsure += 1
            return True
        tr.sure, tr.unsure = (tr.sure + 1 if foe else 0), 0
        return foe

    def _learn(self) -> None:
        now = self._now_t
        if not self._new or not self.learn or now - self._begun < self.PULSE_AT + 2 * PULSE_S or now - self._checked < (3.0 if self.stick.learnt else 0.4):
            return
        self._checked = now
        if self.stick.learn():
            self._learnt, self.delay = True, self.stick.delay

    # ------------------------------------------------------------ the magazine
    LATE = 0.1  # s: so near a shot it is not certain whether the picture counts it

    def _look_at_bullets(self, now: float, bullets: int | None) -> None:
        """The display knows better than counting: weapons hold different numbers, and a button may be lost. Two pictures have to agree."""
        if bullets is None:
            return
        same, self._bullets = bullets == self._bullets, bullets
        then = now - self.delay  # when the picture was true
        if not same or then < self._reloaded + self.reload_s + self.LATE or any(abs(t - then) < self.LATE for t in self._shot_at):
            return  # reloading, or just fired: it may be the number before or the one after
        if self._fits is None or bullets > self._fits:
            self._fits = self.magazine = bullets
        self.shots = max(0, bullets - sum(t > then for t in self._shot_at))

    # ------------------------------------------------------------ what a shot did
    def _look_at_score(self, now: float, points: int | None) -> None:
        if points is None:
            pass
        elif self._pending is not None:
            t, tr, head, before = self._pending
            if before is not None and points > before:
                self._happened(now, t, tr, head, points - before)
            elif now - self.delay >= t + self.KNOWN_S:
                self._happened(now, t, tr, head, 0 if before is not None else None)
        if self._pending is not None and now - self._pending[0] > self.delay + self.GIVE_UP_S:
            t, tr, head, _ = self._pending
            self._happened(now, t, tr, head, None)
        if points is not None:
            self._points = points

    def _happened(self, now: float, t: float, tr: _Track, head: bool, won: int | None) -> None:
        self._pending = None
        if won is None:  # the display could not be read
            tr.body += not head
            return
        self._diary.shots.append(Shot(round(t - self._begun, 2), self._ids.get(id(tr)), head and won > 0, won))
        if won:
            self.row = 0
            self.score.hit(head)
            if not head:
                tr.body += 1
                self._hurt = [h for h in self._hurt if now - h[0] < 4.0] + [(now, *tr.where(self.gain, now), tr.body)]
            if head or tr.body >= 3:
                tr.waits_until = now + 0.3
                self._knocked_down(now, tr)
            return
        self.score.miss()
        self.noticed.append((t, now))
        self.row += 1
        tr.waits_until = 0.0
        if self.row >= 2:
            self.stick.forget()
            self._pulse = [(now + i * PULSE_S, p) for i, p in enumerate((0.7, -0.7, 1.0, -1.0))]
            self._pulse_end = now + self.AGAIN_S
            self.row = 1  # another one, and it measures again

    def _fired(self, now: float, tr: _Track) -> None:
        self._pending = now, tr, self._aimed_at_head, self._points

    # ------------------------------------------------------------ what to do
    def _write_down(self, now: float) -> None:
        super()._write_down(now)
        for tr in self._tracks:
            if not tr.foe or tr.note is None:
                continue
            t = tr.last - self._begun
            if id(tr) not in self._ids:
                self._ids[id(tr)] = len(self._diary.targets)
                self._diary.targets.append(Target(len(self._diary.targets), round(tr.note.begin, 2), round(t, 2), round(tr.note.begin, 2)))
                self._keep = [*getattr(self, "_keep", []), tr]  # so that no other one gets the same id
            d = self._diary.targets[self._ids[id(tr)]]
            d.went = round(t, 2)
            if d.aimed is None and math.hypot(*Marksman.__mro__[1]._off(self, now, tr)) < tr.size:
                d.aimed = round(t, 2)

    # ------------------------------------------------------------ which group is on
    # In the game the next group comes when the one before is cleared, not at a certain time. So the order counts, not the clock.
    WAIT, EMPTY = 9.0, 1.5  # s: nobody of the group came at all; nobody of it is to be seen any more
    STANDS = 5.5  # s that a target stays, when the book does not know

    def _found(self, x: float, y: float, t: float) -> None:
        """Somebody came up. Usually of the group that is expected; perhaps already of the next one."""
        for i in range(self._i, min(len(self._groups), self._i + 3)):
            if any(p.foe and math.hypot(p.x - x, p.y - y) < 4.0 for k, p in enumerate(self._groups[i]) if (i, k) not in self._hit_places):
                if i != self._i:
                    self._go_on(t, i)
                self._came_at = t if self._came_at is None else self._came_at
                return

    def _go_on(self, t: float, i: int) -> None:
        self._i, self._came_at, self._gone_at, self._since = i, None, None, t

    def _knocked_down(self, now: float, tr: _Track) -> None:
        x, y = tr.where(1.0, now)
        t = now - self._begun
        if self._i >= len(self._groups):
            return
        g = self._groups[self._i]
        near = min((k for k, p in enumerate(g) if p.foe and (self._i, k) not in self._hit_places),
                   key=lambda k: math.hypot(g[k].x - x, g[k].y - y), default=None)
        if near is not None and math.hypot(g[near].x - x, g[near].y - y) < 8.0:
            self._hit_places.add((self._i, near))
        if all((self._i, k) in self._hit_places for k, p in enumerate(g) if p.foe):
            self._go_on(t, self._i + 1)

    def _next(self, now: float) -> list[Place] | None:
        t = now - self._begun
        if self._i < len(self._groups):
            if any(tr.foe for tr in self._tracks):
                self._gone_at = None
            elif self._came_at is not None:
                self._gone_at = t if self._gone_at is None else self._gone_at
                if t - self._gone_at > self.EMPTY:
                    self._go_on(t, self._i + 1)
            elif t - self._since > self.WAIT:
                self._go_on(t, self._i + 1)
        return [p for k, p in enumerate(self._groups[self._i]) if (self._i, k) not in self._hit_places] if self._i < len(self._groups) else None

    def _end(self, tr: _Track) -> float | None:
        n = tr.note
        if n is None:
            return None
        stay = [p.end - p.begin for p in self.book.places if p.foe and math.hypot(p.x - n.x, p.y - n.y) < 4.0]
        return n.begin + (max(stay) if stay else self.STANDS)

    def _friend_comes(self, now: float) -> bool:
        """The book knows somebody of this group who must not be hit, right here, and who is not to be seen yet."""
        x, y = self._turned[-1], self._tilted[-1]
        return any(not p.foe and math.hypot(p.x - x, p.y - y) < 4.0 and not any(
            tr.foe is False and math.hypot(tr.where(1.0, now)[0] - p.x, tr.where(1.0, now)[1] - p.y) < 4.0 for tr in self._tracks)
            for p in (self._groups[self._i] if self._i < len(self._groups) and self._came_at is not None
                      and now - self._begun - self._came_at < 1.0 else []))

    def _wants_reload(self, now: float) -> bool:
        if self.watch or self.shots >= self.magazine or self._pending is not None:
            return False
        if self.shots <= 0:
            return True
        if any(tr.foe for tr in self._tracks) or now - self._last_foe < 0.2:
            return False
        g = self._next(now)
        return self.shots <= self.magazine // 3 or bool(g) and self.shots < 3 * sum(p.foe for p in g) + 2

    def diary(self) -> Round:
        """The round as it was seen, for range_losses.py. A target that was never seen is missing in it."""
        return self._diary

    def _top(self) -> float:
        return self.stick.speed(self._mode, 0)

    def _aim(self, tr: _Track) -> tuple[float, bool]:
        if self.row:
            return 0.0, False  # after a miss: the easier one first
        if tr.head and self.heads_from is not None and self.score.factor >= self.heads_from:
            return tr.head, True
        return super()._aim(tr)

    def _may_fire(self, now: float, tr: _Track) -> bool:
        if tr.unsure or self._pending is not None or now < self._pulse_end or not super()._may_fire(now, tr):
            return False
        # The way since the newest picture is only believed, and so is where a walking target went.
        believed = math.hypot(self._turned[-1] - self._truth[0], self._tilted[-1] - self._truth[1])
        doubt = (self.HEAD_DOUBT if self._aimed_at_head else self.DOUBT) * believed + self.WALKS * abs(tr.speed(self.gain) or 0.0)
        room = (self.HEAD_ROOM * (tr.round or 0.45 * tr.size) if self._aimed_at_head else self.BODY_ROOM * tr.size) * (self.STRICT if self.row else 1.0)
        return math.hypot(*self._off(now, tr)) + doubt < max(room, self.HEAD_LEAST if self._aimed_at_head else self.BODY_LEAST)

    def _turn(self, now: float, target: _Track | None) -> Command:
        if now < self._pulse_end:
            p = next((p for t, p in reversed(self._pulse) if now >= t), 0.0)
            self._now = (p, 0.8 * p)
            return Command(*self._now)
        if target is not None:
            (x, y), v = self._off(now, target), target.speed(self.gain) or 0.0
            rates = (x / self.REACH + v, y / self.REACH)
        elif self.watch:
            x, y = self._idle(now)
            rates = (x * 8.0, y / self.REACH)
        else:
            rates = tuple(v / self.REACH for v in self._idle(now))
        push = [self.stick.push(r, self._mode, a) for a, r in enumerate(rates)]
        self._now = tuple(0.0 if abs(p) < STILL else p for p in push)
        return Command(*self._now)
