"""Finding a place to scan by the controller's vibration, as a player does it in GTA VI.

Measured on a PS5 (December 2026) at a monument: near a place that was not scanned yet, the controller gives a pulse
of about a second every 3 to 4.5 seconds. It is stronger the nearer the character is (0.6 beside it, 0.4 after 8 m,
0.25 after 16 m, 0.15 after 25 m) and more than twice as strong while the camera looks at the place as when it looks
away. After the scan it stops. Bumping into things and footsteps on some ground vibrate too, so Leonida only
listens while the character stands still, and leaves out what lasts longer than a pulse.
"""

from __future__ import annotations

from scan import FAR, HIDDEN, REFUSED, SETTLE_S, VEHICLES, Pad, Scan

LISTEN_S = 5.2  # the pulses come every 3 to 4.5 s
STILL_S = 0.8  # the last step and the phone being put away have ended
GAP_S = 0.35  # so long silent: the pulse is over
LONG_S = 2.0  # what lasts longer is something else: a passing train shook the controller for 9 s
PATIENCE_S = 40.0  # for that to end
QUARTER_S = 0.62  # full stick for a quarter turn of the camera
WALK_S = 6.0  # one leg, about 8 m
LEGS = 8
ASIDE_S, ASIDES = 3.0, 2  # out of a bush or away from an engine that shakes the controller all the time, so often
GAIN = 1.08  # a leg in the right direction makes it at least so much stronger
HUNTS = 2  # so often it goes closer and scans again
CLOSER = (FAR, HIDDEN, REFUSED, VEHICLES)  # vehicles near by can take the scan, so the place may still be there


class Homing:
    """Turn, listen, walk towards the strongest side. ``update`` gives the sticks; ``done`` when it is over,
    ``ok`` when it came closer."""

    def __init__(self, rumble, now: float) -> None:
        self.done = self.ok = False
        self.log: list[str] = []
        self._rumble = rumble
        self._from = now + STILL_S  # listening since
        self._until = now  # the stick is held until
        self._pad = Pad()
        self._sides: list[float] = []  # strength on each side, a quarter turn to the right apart
        self._was: float | None = None  # strength before this leg
        self._legs = self._failed = self._asides = 0
        self.drowned = False  # something else shook the controller the whole time

    def _move(self, now: float, seconds: float, **sticks: float) -> Pad:
        self._pad, self._until = Pad(**sticks), now + seconds
        self._from = self._until + (STILL_S if "ly" in sticks else SETTLE_S)
        return self._pad

    def _walk(self, now: float, strength: float, turns: int = 0) -> Pad:
        self._was, self._sides = strength, []
        self._legs += 1
        self._turns = turns
        return self._go(now)

    def _go(self, now: float) -> Pad:
        """First the turns that are left, then the walk."""
        if self._turns:
            n, self._turns = self._turns, 0
            self._then_walk = True
            return self._move(now, QUARTER_S * abs(n), rx=1.0 if n > 0 else -1.0)
        self._then_walk = False
        return self._move(now, WALK_S, ly=1.0)

    _turns = 0
    _then_walk = False

    def update(self, now: float) -> Pad:
        if self.done:
            return Pad()
        if now < self._until:
            return self._pad
        if self._then_walk:
            return self._go(now) if now >= self._from else Pad()
        if now < self._from:
            return Pad()
        strength = self._listen(now)
        if strength is None:
            return Pad()
        return self._heard(now, strength)

    def _listen(self, now: float) -> float | None:
        """The strength of the first whole pulse; 0 when there is none; None: listen on. A pulse that was already
        there at the start does not count: its strongest moment may have been before."""
        since = self._from
        for begin, end, peak in self._rumble.pulses(now, GAP_S):
            if end <= self._from:
                continue
            if end - begin > LONG_S:
                since = end  # listen again after it
            elif begin >= since and now - end >= GAP_S:
                return peak
            if begin <= self._from + 1.0 and now - end < GAP_S and now >= self._from + PATIENCE_S:
                self.drowned = True
        return 0.0 if now >= min(since + LISTEN_S, self._from + PATIENCE_S) else None

    def _heard(self, now: float, strength: float) -> Pad:
        if self.drowned and self._asides < ASIDES:
            self.drowned = False
            self._asides += 1
            self.log.append("Vibration: something else shakes the controller here, going a few steps on.")
            return self._move(now, ASIDE_S, ly=1.0)
        if self._was is not None:  # after a leg
            was, self._was = self._was, None
            if strength >= GAIN * was:
                self.ok, self._failed = True, 0
                if self._legs >= LEGS:
                    return self._end()
                self.log.append(f"Vibration: stronger ({was:.2f} to {strength:.2f}), going on.")
                return self._walk(now, strength)
            self._failed += 1
            self.log.append(f"Vibration: not stronger ({was:.2f} to {strength:.2f}).")
            if self._failed > 1 or self._legs >= LEGS or self.ok:  # right beside it, or something is in the way
                return self._end()
        self._sides.append(strength)
        if len(self._sides) < 4:
            return self._move(now, QUARTER_S, rx=1.0)
        best = max(range(4), key=self._sides.__getitem__)
        if self._sides[best] <= 0:
            return self._end()
        self.log.append("Vibration: strongest " + ("ahead", "to the right", "behind", "to the left")[best]
                        + " (" + ", ".join(f"{s:.2f}" for s in self._sides) + ").")
        # the camera is three quarters round
        return self._walk(now, self._sides[best], {0: 1, 1: 2, 2: -1, 3: 0}[best])

    def _end(self) -> Pad:
        self.done = True
        return Pad()


class Hunt:
    """A scan; when the place is too far away or hidden and the controller's vibration can be read, go closer by it
    and scan again. Used like ``Scan``."""

    def __init__(self, now: float, rumble=None) -> None:
        self.done = self.ok = False
        self.why = ""
        self.log: list[str] = []
        self._rumble = rumble
        self._scan, self._homing = Scan(now), None
        self._hunts = 0

    def update(self, frame, now: float) -> Pad:
        if self.done:
            return Pad()
        if self._homing is not None:
            pad = self._homing.update(now)
            self.log += self._homing.log
            self._homing.log.clear()
            if self._homing.done:
                if self._homing.ok:
                    self._scan = Scan(now)
                    self.log.append("Vibration: scanning again from here.")
                else:
                    self.done = True
                    self.why += ("; something else shook the controller all the time, so its vibration was no help"
                                 if self._homing.drowned else "; the controller's vibration did not lead closer either")
                self._homing = None
            return pad
        pad = self._scan.update(frame, now)
        self.log += self._scan.log
        self._scan.log.clear()
        if self._scan.done:
            self.ok, self.why = self._scan.ok, self._scan.why
            if not self.ok and self.why in CLOSER and self._rumble is not None and self._hunts < HUNTS:
                self._hunts += 1
                self._homing = Homing(self._rumble, now)
                self.log.append("Scan: nothing yet. Feeling for the controller's vibration, which gets stronger "
                                "towards the place.")
            else:
                self.done = True
                if not self.ok and self._hunts:
                    self.why += "; it was tried again closer by, as far as the controller's vibration led"
        return pad
