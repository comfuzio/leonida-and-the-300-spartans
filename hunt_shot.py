"""Hunting: one bullet, or none. Not used by the app yet, tried only in a pretended world (tools/hunt_sim.py).

``OneShot`` looks through the scope, learns how the view answers the stick, keeps the red spot in the middle and fires once.
Breathing moves the view, the animal walks, and the picture is late. None of that has known numbers, so it measures how good its own
forecast is: it says where the spot will be when the bullet leaves, looks a moment later how wrong that was, and fires only when
even its worst recent mistakes would have been inside the spot. If it does not come to that, it lets the animal go.

It never fires with a person, a pet or a vehicle in or near the line, nor when it does not know whether there is one. How far a
bullet drops in the game is not known either, so it wants the spot large in the scope: near enough that it hardly matters.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from range_aim import Stick

PULSES = (0.8, -0.8, 1.0, -1.0, 0.7, -0.7)
PULSE_S = 0.28


@dataclass(frozen=True)
class Spot:
    """A red spot (hunt_eyes.Red) in degrees from the crosshair, to the right and up."""

    x: float
    y: float
    size: float
    sure: bool


@dataclass(frozen=True)
class Thing:
    """Anybody or anything that must not be hit: its middle in degrees from the crosshair, and half its width and height."""

    x: float
    y: float
    wide: float
    high: float


@dataclass(frozen=True)
class Act:
    turn: float = 0.0
    tilt: float = 0.0
    scope: bool = False  # hold L2
    focus: bool = False  # press L3 and R3 once
    fire: bool = False
    state: str = "waiting"  # "waiting", "fired" or "let go"
    why: str = ""


class OneShot:
    SETTLE = 0.7  # s until the scope is up
    ROOM = 0.8  # the part of the spot that counts
    NEAR = 0.3  # degrees: a smaller spot is too far away
    WALKS = 3.0  # degrees per second: faster than this it runs
    KEEP = 1.0  # s of looking on which the own mistakes are judged
    FIT = 0.35  # s from which the forecast is made
    CLEAR = 2.0  # degrees between the shot and anybody else, on every side
    KNOWN = 0.6  # s: older news about others is none
    REMEMBER = 2.0  # s: who was there and is not seen any more may still be there
    REACH = 0.18
    PATIENCE = 20.0  # s

    def __init__(self, stick: Stick | None = None, focus_s: float = 6.0) -> None:
        self.stick, self.focus_s = stick or Stick(10.0, 0.25), focus_s
        self.stick.LEAST = 1.2  # degrees: through the scope the view turns little
        self.start(0.0)

    def start(self, now: float) -> None:
        self._begun, self._fired, self._over, self._why = now, False, "", ""
        self._t: list[float] = []
        self._way: list[tuple[float, float]] = []  # how far the stick has turned the view, as believed
        self._push = (0.0, 0.0)
        self._z: deque[tuple[float, float, float, float]] = deque(maxlen=60)  # when, the spot without the stick's part, its size
        self._said: deque[tuple[float, float, float]] = deque(maxlen=60)  # for when, and where the spot would be
        self._wrong: deque[tuple[float, float]] = deque(maxlen=60)
        self._others: list[tuple[float, float, float, float, float]] = []
        self._looked = -9.0
        self._picture: float | None = None
        self._focus_at: float | None = None
        self._checked = 0.0

    # ------------------------------------------------------------ where things are
    def _at(self, t: float) -> tuple[float, float]:
        if not self._t:
            return 0.0, 0.0
        return tuple(float(np.interp(t, self._t, [w[a] for w in self._way])) for a in (0, 1))

    def _forecast(self, t: float) -> tuple[float, float, float] | None:
        """Where the spot is at that time, and how fast it moves. In degrees as if the stick had never been touched."""
        if not self._z:
            return None
        last = self._z[-1][0]
        z = [q for q in self._z if last - q[0] <= self.FIT]
        if len(z) < 4 or z[-1][0] - z[0][0] < 0.6 * self.FIT:
            return None
        ts = np.array([q[0] for q in z]) - last
        out, speed = [], []
        for a in (1, 2):
            v, c = np.polyfit(ts, [q[a] for q in z], 1)
            out.append(c + v * (t - last)), speed.append(v)
        return out[0], out[1], math.hypot(*speed)

    def update(self, now: float, spots: list[Spot], others: list[Thing] | None, new: bool = True,
               moved: tuple[float, float] | None = None, in_focus: bool = True) -> Act:
        """``others``: who else is in the picture; None: nobody has looked. ``moved``: how far the view turned since the last picture."""
        if self._over:
            return Act(state=self._over, why=self._why)
        dt = min(0.2, now - self._t[-1]) if self._t else 0.0
        last = self._way[-1] if self._way else (0.0, 0.0)
        self._way.append(tuple(w + self.stick.rate(p, "aim", a) * dt for a, (w, p) in enumerate(zip(last, self._push))))
        self._t.append(now)
        del self._t[:-400], self._way[:-400]
        then = now - self.stick.delay
        view = self._at(then)
        if new:
            self._see(now, then, view, spots, others, moved)
        if now - self._begun > self.PATIENCE:
            return self._end("let go", self._why or "no good moment came")
        t = now - self._begun - self.SETTLE
        if t < 0:
            return self._go(now, 0.0, 0.0, "the scope comes up")
        if t < len(PULSES) * PULSE_S:
            p = PULSES[int(t / PULSE_S)]
            return self._go(now, p, 0.8 * p, "measuring the stick")
        if self._focus_at is None or not in_focus and now - self._focus_at > self.focus_s:
            self._focus_at = now
            return self._go(now, 0.0, 0.0, "focus", focus=True)
        lead = now + 0.05  # the button needs a moment
        aim = self._forecast(lead)
        if aim is None or not self._z or then - self._z[-1][0] > 0.35:
            return self._go(now, 0.0, 0.0, "no sure red spot")
        here = self._way[-1]
        x, y = aim[0] - here[0], aim[1] - here[1]
        why = self._not_yet(now, then, x, y, aim[2])
        if not why:
            self._fired = True
            self._over, self._why = "fired", "one shot"
            return Act(scope=True, fire=True, state="fired", why="one shot")
        return self._go(now, *(self.stick.push(v / self.REACH, "aim", a) for a, v in enumerate((x, y))), why)

    def _go(self, now: float, turn: float, tilt: float, why: str, focus: bool = False) -> Act:
        self._push, self._why = (turn, tilt), why
        self.stick.pushes.append((now, turn, tilt))
        return Act(turn, tilt, True, focus, why=why)

    def _end(self, state: str, why: str) -> Act:
        self._over, self._why = state, why
        return Act(state=state, why=why)

    # ------------------------------------------------------------ what the picture says
    def _see(self, now: float, then: float, view, spots: list[Spot], others: list[Thing] | None, moved) -> None:
        if moved is not None and self._picture is not None:
            self.stick.moves.append((self._picture, now, *moved, "aim"))
        self._picture = now
        t = now - self._begun - self.SETTLE
        if t > len(PULSES) * PULSE_S and not self.stick.learnt and now - self._checked > 0.3:
            self._checked = now
            if self.stick.learn():  # what was believed until now was wrong
                self._z.clear(), self._said.clear(), self._wrong.clear()
        if others is not None:
            self._looked = then
            fresh = [(then, o.x + view[0], o.y + view[1], o.wide, o.high) for o in others]
            self._others = fresh + [o for o in self._others if then - o[0] < self.REMEMBER and
                                    not any(math.hypot(o[1] - f[1], o[2] - f[2]) < 1.5 for f in fresh)]
        sure = [s for s in spots if s.sure]
        if sure:
            old = self._forecast(then)
            s = min(sure, key=lambda s: math.hypot(s.x + view[0] - old[0], s.y + view[1] - old[1]) if old else math.hypot(s.x, s.y))
            zx, zy = s.x + view[0], s.y + view[1]
            if old and math.hypot(zx - old[0], zy - old[1]) > 1.5 + 2 * s.size:  # another animal, or it ran
                self._z.clear(), self._said.clear(), self._wrong.clear()
            self._z.append((then, zx, zy, s.size))
            while self._said and self._said[0][0] <= then:  # how wrong was the forecast for this moment?
                at, x, y = self._said.popleft()
                if then - at < 0.12:
                    self._wrong.append((then, math.hypot(x - zx, y - zy)))
        f = self._forecast(now + 0.05)
        if f:
            self._said.append((now + 0.05, f[0], f[1]))

    def _not_yet(self, now: float, then: float, x: float, y: float, speed: float) -> str:
        """What speaks against the shot; nothing: fire."""
        if not self.stick.learnt:
            return "the stick is not measured yet"
        if then - self._z[-1][0] > 0.1:
            return "the spot is not in the newest picture"
        size = min(q[3] for q in list(self._z)[-4:])
        if size < self.NEAR:
            return "too far away"
        if speed > self.WALKS:
            return "it runs"
        if then - self._looked > self.KNOWN:
            return "nobody looked whether the line is clear"
        here = self._way[-1]
        for t, ox, oy, wide, high in self._others:
            room = self.CLEAR + 0.8 * (now - t)  # they may walk
            if abs(ox - here[0]) < wide + room and abs(oy - here[1]) < high + room:
                return "somebody is near the line"
        wrong = [w for t, w in self._wrong if then - t <= self.KEEP]
        if len(wrong) < 6:
            return "not long enough in view"
        believed = 0.25 * math.dist(here, self._at(then))  # this part of the way no picture has shown yet
        stops = 0.7 * speed * (now - then)  # it may stop at any moment, and no picture would show it in time
        return "" if math.hypot(x, y) + max(max(wrong), stops) + believed < self.ROOM * size else "not steady enough"
