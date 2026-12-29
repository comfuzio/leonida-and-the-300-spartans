"""Simple goals without any AI: "go to my marker", "work out", "scan this place" (GTA VI).

Fixed rules join what Leonida can do anyway: follow the route, the game's autodrive, workouts, scans. ``understand``
says whether a goal is one of them; ``Rules`` decides from round to round what comes next. It only sees the answers of
the parts that read the picture (``Seen``) and names what to do; agent.py does it. When something is unclear or takes
too long it stops, lets go of everything and says why. It never guesses, never fights and never asks the AI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from claude_brain import Usage
from traffic import RIDER, Box, _area, _overlap

EXAMPLES = ('Without an AI, Leonida can do "Go to my marker" (set it on the map first), "Work out" (stand at the '
            'equipment) and "Scan this place" (stand near it), all in GTA VI.')

# ---- limits, in seconds ----
LOOK_S = 10.0  # to see where the character is
FOOT_S, ROAD_S = 5 * 60.0, 30 * 60.0  # to walk, to drive. How far it is cannot be read from the picture
WORK_S, SCAN_S = 4 * 60.0, 3 * 60.0
TOTAL_S = 40 * 60.0
UNCLEAR_S = 5.0  # neither a route nor a marker
LOST_S = 1.5  # they are gone for so long: probably arrived
NEAR_S = 10.0  # ... if they were near so shortly before
BESIDE_S = 20.0  # near for so long: it does not get nearer
STOP_S = 20.0  # to leave the autodrive's camera and to brake
# ---- how sure ----
SURE, LOOKS_S = 5, 1.0  # so many looks have to agree, over at least so long ...
MOST = 0.8  # ... and so many of those in the last two seconds; the others may only be unclear
STUCK = 3  # times it reverses before it gives up
RESTARTS = 5  # after a pause or a lost picture


@dataclass(frozen=True)
class Goal:
    kind: str  # marker | workout | scan
    exercise: str = "workout"  # bench_press | kettlebell | workout (whichever it stands at)

    @property
    def text(self) -> str:
        return {"marker": "go to the marker on the map", "scan": "scan the place near by"}.get(
            self.kind, {"bench_press": "bench press", "kettlebell": "kettlebell"}.get(self.exercise, "work out"))


# The whole goal has to be one of these sentences. Any word more ("... and rob it") means that the AI is needed.
_MARKER = re.compile(r"(?:(?:go|drive|walk|travel|head|get|take me|bring me|navigate) )?to (?:my|the) "
                     r"(?:(?:map|gps) )?(?:marker|marked place|marked spot|waypoint|destination|pin)(?: on the map)?"
                     r"|(?:follow|drive along) (?:my|the) (?:gps )?route")
_WORKOUT = re.compile(r"(?:(?:do|start) (?:a|the|my) )?(?:work ?out|exercise|bench ?press|kettlebells?)(?: here)?"
                      r"|lift (?:the )?(?:weights?|kettlebells?)(?: here)?")
_SCAN = re.compile(r"scan (?:(?:the|this|a|the nearest|the closest) )?(?:wai?nk )?"
                   r"(?:place|landmark|curiosity|sculpture)(?: here| near ?by)?|(?:do|start) a (?:wai?nk )?scan(?: here)?")


def understand(text: str, game) -> Goal | None:
    """The goal in ``text`` when it needs no AI in this game (a ``GameProfile``), else None."""
    said = " ".join(text.lower().split()).rstrip(".!")
    said = re.sub(r"^please ", "", said)
    if _MARKER.fullmatch(said):  # how an arrival looks is only known there
        return Goal("marker") if game.search_name == "GTA VI" else None
    if game.workout and _WORKOUT.fullmatch(said):
        return Goal("workout", "bench_press" if "bench" in said else "kettlebell" if "kettle" in said else "workout")
    if game.scan and _SCAN.fullmatch(said):
        return Goal("scan")
    return None


class NoAI:
    """Stands where the AI would be. Nobody may ask it."""

    provider, model, currency = "none", "none", "$"

    def __init__(self) -> None:
        self.usage = Usage()

    def decide(self, *_args, **_kwargs):
        raise RuntimeError("a goal without AI has asked the AI")

    structured = decide


# ------------------------------------------------------------------ on foot or in a vehicle?
def posture(boxes: list[Box]) -> str:
    """"foot", "vehicle", or "" when one picture does not make it clear. A wrong "vehicle" would press R2 on foot."""
    low = [b for b in boxes if 0.4 < b.cx < 0.6 and b.y1 > 0.62]
    people = [b for b in low if b.kind == "person" and b.y1 - b.y0 > 0.15]
    bikes = [b for b in low if b.kind in RIDER and b.kind != "person" and b.y1 > 0.7]
    cars = [b for b in low if b.kind not in RIDER and b.y1 > 0.74 and 0.18 < b.x1 - b.x0 < 0.75]
    if len(people) > 1 or len(cars) > 1 or cars and bikes:
        return ""
    if cars:
        # Somebody lower in the picture than the car's wheels stands in front of it.
        return "vehicle" if all(p.y1 < cars[0].y1 - 0.05 and _overlap(p, cars[0]) > 0.7 * _area(p) for p in people) else ""
    if bikes:
        # A rider's feet are above the wheels' lowest point; who stands beside a parked bike has them on the ground.
        return "vehicle" if len(bikes) == 1 and people and people[0].y1 < bikes[0].y1 - 0.03 \
            and abs(people[0].cx - bikes[0].cx) < 0.05 else ""
    return "foot" if people else ""


@dataclass
class Seen:
    """What is known in this round."""
    looked: str | None = None  # a new answer of ``posture``; None = no new one
    blind: bool = False  # the car recognition does not work
    minimap: bool = False
    route: bool = False  # the line on the minimap
    pin: bool = False  # the marker on the compass bar
    on_map: bool = False  # the destination lies within the minimap
    near: bool = False  # ... right beside the character
    beside: bool = False  # the vehicle cannot get nearer
    arrived: bool = False  # the game's autodrive has ended by itself
    lost_way: bool = False  # it could not turn round
    busy: bool = False  # the game drives, or a button sequence is running
    braking: bool = False
    stuck: bool = False  # just now
    held: bool = False  # somebody holds the character
    police: bool = False
    again: bool = False  # nobody was looking for a while: a pause, a lost picture, the player drove
    ended: tuple[bool, str] | None = None  # the workout or the scan is over: worked, why


class Rules:
    """``update`` names what to do: "" (go on), "look", "drive", "walk", "work", "scan", "wait", "brake"."""

    def __init__(self, goal: Goal, now: float, dry_run: bool = False) -> None:
        self.goal, self.dry_run = goal, dry_run
        self.done, self.ok, self.why = False, False, ""
        self.log: list[str] = []
        self.vehicle = self._drove = False
        self._began, self._restarts, self._held = now, 0, False
        self._first(now)

    # -- helpers
    def _go(self, step, now: float) -> None:
        self._step, self._t = step, now

    def _first(self, now: float) -> None:
        self._go(self._look, now)
        self._looks: list[tuple[float, str]] = []
        self._way = self._on_map = False
        self._lost_t: float | None = None
        self._near_t, self._near_since = float("-inf"), None
        self._stuck = 0
        self._sent = False

    def _end(self, ok: bool, why: str, now: float) -> str:
        """Stand first, then it is over."""
        self.ok, self.why = ok, why
        self._go(self._halt, now)
        return "brake" if self._drove else "wait"

    @property
    def limit(self) -> float:
        """How long the step that is running may take."""
        return {self._work: WORK_S if self.goal.kind == "workout" else SCAN_S}.get(self._step, TOTAL_S)

    @property
    def looking(self) -> bool:
        return self._step == self._look

    def late(self, now: float) -> str:
        """Why the workout or the scan has to end now, or ""."""
        return "" if now - self._t <= self.limit else f"it was not finished after {self.limit / 60:.0f} minutes"

    # -- every round
    def update(self, s: Seen, now: float) -> str:
        if self.done:
            return ""
        if self._step != self._halt:
            if s.police:
                return self._end(False, "the police are after the character", now)
            if s.held:  # the reflexes shake them off, see agent.py
                self._held = True
                return ""
            if self._held:
                return self._end(False, "somebody grabbed the character", now)
            if now - self._began > TOTAL_S:
                return self._end(False, f"it was not finished after {TOTAL_S / 60:.0f} minutes", now)
            if s.again and self._step != self._look:
                return self._restart(now)
        return self._step(s, now)

    def _restart(self, now: float) -> str:
        self._restarts += 1
        if self._restarts > RESTARTS:
            return self._end(False, "it was interrupted too often", now)
        self.log.append("Interrupted: beginning again.")
        self._first(now)
        return "wait"

    def _halt(self, s: Seen, now: float) -> str:
        if s.held:
            return ""
        if now - self._t < 0.3 or s.braking and now - self._t < STOP_S:
            return ""
        self.done = True
        return "wait"

    # -- 1. where is the character?
    def _look(self, s: Seen, now: float) -> str:
        if self.goal.kind == "workout":  # the heart beside the Triangle prompt says more than any look round
            return self._begin(now)
        if s.blind:
            return self._end(False, "the car recognition does not work here (the log file says why), so it is not clear "
                                    "whether the character is on foot or in a vehicle", now)
        if s.busy:  # the game's autodrive camera hides the minimap; it is being left
            self._t = now
        if s.looked is not None and s.minimap:
            self._looks = [(t, k) for t, k in self._looks if now - t <= 2 * LOOKS_S] + [(now, s.looked)]
        self._way |= s.route or s.pin
        self._on_map |= s.on_map or s.near
        told = [k for _, k in self._looks]
        for k, other in (("foot", "vehicle"), ("vehicle", "foot")):
            if told.count(k) >= max(SURE, MOST * len(told)) and other not in told and self._looks[-1][0] - self._looks[0][0] >= LOOKS_S:
                self.vehicle = k == "vehicle"
                return self._begin(now)
        if now - self._t > LOOK_S:
            return self._end(False, "the minimap is not on the screen" if not self._looks else
                             "it is not clear whether the character is on foot or in a vehicle", now)
        return "look"

    def _begin(self, now: float) -> str:
        """The step after looking round."""
        if self.goal.kind == "scan" and self.vehicle:
            return self._end(False, "the character sits in a vehicle: get out near the place first", now)
        if self.goal.kind == "marker":
            if not self._way:
                return self._end(False, "there is no route and no marker: set your destination on the map first", now)
            if not self.vehicle and not self._on_map:
                return self._end(False, "the marker is too far away to walk: get into your vehicle first", now)
        what = {"marker": f"{'drive' if self.vehicle else 'walk'} to the marker", "scan": "scan the place",
                "workout": "start the exercise"}[self.goal.kind]
        if self.dry_run:
            return self._end(False, f"this is a dry run, else Leonida would now {what}", now)
        self.log.append(f"Now: {what}.")
        self._go(self._travel if self.goal.kind == "marker" else self._work, now)
        return ""

    # -- 2. on the way
    def _travel(self, s: Seen, now: float) -> str:
        if s.busy:  # the game drives and hides the minimap; it has its own limits
            self._lost_t = None
            self._drove = self.vehicle
            return "" if now - self._t < ROAD_S else self._too_long(now)
        if s.beside:
            return self._end(True, "the marker is right beside the vehicle", now)
        if s.lost_way:
            return self._end(False, "the vehicle could not be turned round towards the marker", now)
        if s.stuck:
            self._stuck += 1
            if self._stuck > STUCK or not self.vehicle:
                return self._end(False, "something is in the way", now)
        if s.near:
            self._near_t = now
            self._near_since = now if self._near_since is None else self._near_since
            if now - self._near_since > BESIDE_S:
                return self._end(True, "the marker is right beside the character", now)
        elif now - self._near_t > 3.0:
            self._near_since = None
        if now - self._t > (ROAD_S if self.vehicle else FOOT_S):
            return self._too_long(now)
        if s.route or s.pin:
            self._lost_t = None
            self._drove = self.vehicle
            return "drive" if self.vehicle else "walk"
        self._lost_t = now if self._lost_t is None else self._lost_t
        gone = now - self._lost_t
        if gone > LOST_S:
            if s.arrived or self._lost_t - self._near_t < NEAR_S:
                return self._end(True, "arrived", now)
            if gone > UNCLEAR_S:
                return self._end(False, "the route and the marker are gone, but the character was not near them", now)
        return "wait"

    def _too_long(self, now: float) -> str:
        return self._end(False, f"it did not arrive within {(ROAD_S if self.vehicle else FOOT_S) / 60:.0f} minutes", now)

    # -- 3. the workout or the scan, which have rules of their own
    def _work(self, s: Seen, now: float) -> str:
        if s.ended is not None:
            return self._end(s.ended[0], plain(s.ended[1]), now)
        if not self._sent:
            self._sent = True
            return "work" if self.goal.kind == "workout" else "scan"
        return self._restart(now)  # it is not running and has not said why: a lost picture or a short pause


_FOR_THE_AI = re.compile(r"\. If (?:you see one|the weights are shown),.*|: look how far it is, and use reps.*"
                         r"|, (?:confirm it with A, )?and (?:then )?use reps.*", re.DOTALL)


def plain(why: str) -> str:
    """Without the advice that is meant for the AI."""
    return _FOR_THE_AI.sub("", why)
