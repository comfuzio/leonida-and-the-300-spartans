"""Simple goals without any AI: "go to my marker", "go to the nearest gym", "take a cab to my marker", "work out",
"meditate", "refuel", "save my game", "scan this place" (GTA VI).

Fixed rules join what Leonida can do anyway: set a destination, follow the route, take a cab, workouts, meditating, scans. ``understand``
says whether a goal is one of them; ``Rules`` decides from round to round what comes next. It only sees the answers of
the parts that read the picture (``Seen``) and names what to do; agent.py does it. When something is unclear or takes
too long it stops, lets go of everything and says why. It never guesses, never fights and never asks the AI.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

import cab
import mapindex
import meditate
import places
import refuel
import savegame
from claude_brain import Usage
from mapindex import Find
from traffic import RIDER, Box, _area, _overlap

EXAMPLES = ('Without an AI, Leonida can do "Go to my marker" (set it on the map first), "Go to the nearest gym", "gas '
            'station" or "food place", "Work out" (stand at the equipment), "Meditate" (stand at the spot), "Refuel" (stop beside a pump), "Save my game" (choose the save in the Controls tab) and "Scan this place" (stand near it), all in '
            'GTA VI. "Take a cab to my marker" costs money of the game, up to the limit in the Controls tab.')

# ---- limits, in seconds ----
LOOK_S = 10.0  # to see where the character is
FOOT_S, ROAD_S = 5 * 60.0, 30 * 60.0  # to walk, to drive. How far it is cannot be read from the picture
WORK_S, SCAN_S = 4 * 60.0, 3 * 60.0
CALM_S = meditate.MAX_S + 60.0  # it has a limit of its own
MAP_S = mapindex.MAX_S + 30.0  # it has a limit of its own, and then closes the map
FUEL_S = refuel.MAX_S  # the steps in it have limits, this one is for all
SAVE_S = savegame.MAX_S + 30.0  # the same
CALM_BEFORE_S, NOT_CALM_S = 4.0, 30.0  # so long everything has to be quiet before saving; and to wait for that
CAB_S = cab.MAX_S + 30.0  # the same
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
    kind: str  # marker | place | workout | meditate | refuel | save | scan
    exercise: str = "workout"  # bench_press | kettlebell | workout (whichever it stands at)
    find: Find | None = None  # for "place"
    fuel: bool = False  # and refuel there
    cab: bool = False  # it was asked for; without that a cab is only taken when the player allows it and it is too far to walk

    @property
    def text(self) -> str:
        if self.cab:
            return replace(self, cab=False).text.replace("go to", "take a cab to", 1)
        if self.find is not None:
            return f"go to {self.find.name or 'the nearest ' + _CALLED[self.find.kind]}" + " and refuel" * self.fuel
        return {"marker": "go to the marker on the map", "scan": "scan the place near by", "meditate": "meditate",
                "save": "save the game", "refuel": "refuel the vehicle"}.get(
            self.kind, {"bench_press": "bench press", "kettlebell": "kettlebell"}.get(self.exercise, "work out"))


# The whole goal has to be one of these sentences. Any word more ("... and rob it") means that the AI is needed.
_MARKER = re.compile(r"(?:(?:go|drive|walk|travel|head|get|take me|bring me|navigate) )?to (?:my|the) "
                     r"(?:(?:map|gps) )?(?:marker|marked place|marked spot|waypoint|destination|pin)(?: on the map)?"
                     r"|(?:follow|drive along) (?:my|the) (?:gps )?route")
_WORKOUT = re.compile(r"(?:(?:do|start) (?:a|the|my) )?(?:work ?out|exercise|bench ?press|kettlebells?)(?: here)?"
                      r"|lift (?:the )?(?:weights?|kettlebells?)(?: here)?")
_MEDITATE = re.compile(r"meditate(?: here)?|(?:do|start) (?:a|the|my) meditation(?: here)?")
_REFUEL = r"(?:re ?fuel|fill (?:it )?up|get (?:some )?(?:gas|fuel|petrol))(?: (?:my|the) (?:car|vehicle|truck|bike|tank))?(?: here| there)?"
_SAVE = re.compile(r"(?:quick ?)?save(?: (?:my|the) game| game| my progress)?(?: now)?")
_SCAN = re.compile(r"scan (?:(?:the|this|a|the nearest|the closest) )?(?:wai?nk )?"
                   r"(?:place|landmark|curiosity|sculpture)(?: here| near ?by)?|(?:do|start) a (?:wai?nk )?scan(?: here)?")


_TAKE_CAB = re.compile(r"(?:take|get|call|book|order) (?:me )?(?:a |the )?(?:cab|taxi|rydeme(?: cab)?)(?: (to .+))?"
                       r"|(.+) (?:by|in a|with a) (?:cab|taxi)")

_GO = r"(?:go|drive|walk|travel|head|get|take me|bring me|navigate) to "
_NEAREST = re.compile(_GO + r"(?:(?:the |my )?(?:nearest|closest) |an? )(.+)")
_CALLED = {"gym": "gym", "gas": "gas station", "food": "food place"}
_KIND = {"gym": r"gym", "gas": r"(?:gas|petrol|fuel|filling) station", "food": r"food(?: place)?|fast food(?: place)?|place to eat"}


def _find(said: str) -> Find | None:
    """The nearest place of a kind, or one that is meant by its name and by nothing else."""
    if nearest := _NEAREST.fullmatch(said):
        return next((Find(k) for k, words in _KIND.items() if re.fullmatch(words, nearest[1])), None)
    named = re.fullmatch(_GO + r"(.+)", said)
    if named is None:
        return None
    return _named().get(_same(named[1]))


@lru_cache(maxsize=1)
def _named() -> dict[str, Find]:
    """Every way to type the places that the Index can find, alone or with their area. It shows names only, so a name
    that several places have is left out: it would be a guess."""
    names = [_same(p.name) for p in places.load()]
    count = Counter(names)
    out: dict[str, Find] = {}
    for p, name in zip(places.load(), names):
        kind = next((k for k in mapindex.KINDS if k in p.kinds), None)
        if kind is not None and count[name] == 1 and not p.is_area and not any(
                re.fullmatch(asked, name) for asked, _ in places.KINDS.values()):  # "Pizza" may mean any
            areas = {p.area, p.area.split(",")[0]} - {""}
            for typed in {name, *(_same(f"{name}{between}{a}") for between in (" ", " in ") for a in areas)}:
                if count[typed] == (typed == name):
                    out[typed] = Find(kind, p.name)
    return out


def _same(name: str) -> str:
    """As a name is typed: without capitals, "the" and signs."""
    return re.sub(r"^the ", "", " ".join(re.sub(r"[^\w\s]", " ", name.lower().replace("'", "").replace("\u2019", "")).split()))


def others(find: Find) -> tuple[str, ...]:
    """The other names of this kind."""
    return tuple(sorted({p.name for p in places.load() if find.kind in p.kinds and p.name != find.name}))


def understand(text: str, game) -> Goal | None:
    """The goal in ``text`` when it needs no AI in this game (a ``GameProfile``), else None."""
    said = " ".join(text.lower().split()).rstrip(".!")
    said = re.sub(r"^please ", "", said)
    if ride := _TAKE_CAB.fullmatch(said):
        goal = understand(ride[2] or f"go {ride[1] or 'to my marker'}", game)
        return replace(goal, cab=True) if goal is not None and goal.kind in ("marker", "place") and not goal.fuel else None
    if game.refuel and re.fullmatch(_REFUEL, said):
        return Goal("refuel")
    if game.refuel and (there := re.fullmatch(rf"(.+?)(?:,| and|, and)(?: then)? {_REFUEL}", said)):
        goal = understand(there[1], game)
        return replace(goal, fuel=True) if goal is not None and goal.find is not None and goal.find.kind == "gas" and not goal.cab else None
    if _MARKER.fullmatch(said):  # how an arrival looks is only known there
        return Goal("marker") if game.search_name == "GTA VI" else None
    if game.search_name == "GTA VI" and (find := _find(said)):  # the only map whose Index is known
        return Goal("place", find=find)
    if game.workout and _WORKOUT.fullmatch(said):
        return Goal("workout", "bench_press" if "bench" in said else "kettlebell" if "kettle" in said else "workout")
    if game.meditate and _MEDITATE.fullmatch(said):
        return Goal("meditate")
    if game.save_menu and _SAVE.fullmatch(said):
        return Goal("save")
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
    on_the_map: bool = False  # the big map is open
    route: bool = False  # the line on the minimap
    pin: bool = False  # the marker on the compass bar
    on_map: bool = False  # the destination lies within the minimap
    near: bool = False  # ... right beside the character
    beside: bool = False  # the vehicle cannot get nearer
    arrived: bool = False  # the game's autodrive has ended by itself
    lost_way: bool = False  # it could not turn round
    busy: bool = False  # the game drives, or a button sequence is running
    braking: bool = False
    passenger: bool = False  # it sits in a cab
    phone: bool = False  # the phone is out
    stuck: bool = False  # just now
    held: bool = False  # somebody holds the character
    police: bool = False
    again: bool = False  # nobody was looking for a while: a pause, a lost picture, the player drove
    trouble: bool = False  # police, a fight, "Wasted" or "Busted" a short time ago
    ended: tuple[bool, str] | None = None  # the workout or the scan is over: worked, why


class Rules:
    """``update`` names what to do: "" (go on), "look", "map", "cab", "drive", "walk", "work", "calm", "fuel", "save", "scan", "wait", "brake"."""

    def __init__(self, goal: Goal, now: float, dry_run: bool = False, cab_alone: bool = False, save_after: bool = False) -> None:
        self.goal, self.dry_run = goal, dry_run
        self.may_ride = goal.cab or cab_alone  # else it takes no cab, which costs money of the game
        self.save_after = save_after and goal.kind in ("marker", "place")
        self._after = ["refuel"] * goal.fuel + ["save"] * self.save_after  # still to do after arriving
        self._doing, self._arrived = "", ""  # which of them; and what has been reached before
        self.done, self.ok, self.why = False, False, ""
        self.log: list[str] = []
        self.vehicle = self._drove = False
        self._began, self._restarts, self._held = now, 0, False
        self._set = goal.kind == "marker"  # there should be a destination
        self._called = self._rode = False  # a cab was begun with; it has brought the character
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
        self._stuck = self._sits = 0
        self._sent = False

    def _end(self, ok: bool, why: str, now: float) -> str:
        """Stand first, then it is over."""
        if self._doing:
            ok, why, self._doing = True, f"{self._arrived}; {'' if ok else _NOT[self._doing]}{why}", ""
        self.ok, self.why = ok, why
        self._go(self._halt, now)
        return "brake" if self._drove else "wait"

    def end(self, why: str, now: float) -> None:
        """Somebody else ends it: brake, let go, and over. What runs by itself (a map, a save) ends first."""
        if not self.done and self._step not in (self._halt, self._map, self._cab, self._work, self._save, self._refuel):
            self._after.clear()
            self._end(False, why, now)

    @property
    def limit(self) -> float:
        """How long the step that is running may take."""
        return {self._work: {"workout": WORK_S, "meditate": CALM_S}.get(self.goal.kind, SCAN_S), self._map: MAP_S, self._cab: CAB_S,
                self._save: SAVE_S, self._refuel: FUEL_S}.get(self._step, TOTAL_S)

    @property
    def looking(self) -> bool:
        return self._step == self._look

    def late(self, now: float) -> str:
        """Why the map, the cab, the workout or the scan has to end now, or ""."""
        return "" if now - self._t <= self.limit else f"it was not finished after {self.limit / 60:.0f} minutes"

    # -- every round
    def update(self, s: Seen, now: float) -> str:
        if self.done:
            return ""
        if self._step != self._halt:
            if s.police:
                return self._end(False, "the police are after the character", now)
            if s.held:  # the reflexes shake them off, see agent_tasks.py
                self._held = True
                return ""
            if self._held:
                return self._end(False, "somebody grabbed the character", now)
            if now - self._began > TOTAL_S:
                return self._end(False, f"it was not finished after {TOTAL_S / 60:.0f} minutes", now)
            if s.again and self._step in (self._quiet, self._save, self._refuel):  # the pause menu may be open: do not begin with Options again
                return self._end(False, "it was interrupted", now)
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
        if self.ok and self._after:
            if s.police or s.trouble:
                self.why += "".join(f"; {_NOT[w]}there was trouble" for w in self._after)
                self._after.clear()
            else:
                self._doing, self._arrived = self._after.pop(0), self.why
                self._sent = False
                self._go(self._quiet if self._doing == "save" else self._refuel, now)
                self._calm_t = now
                return "wait"
        self.done = True
        return "wait"

    # -- refuelling, see refuel.py
    def _refuel(self, s: Seen, now: float) -> str:
        if s.ended is not None and self._sent:
            return self._end(*s.ended, now)
        if not self._sent:
            self._sent = True
            return "fuel"
        return self._end(False, "it was interrupted", now)

    # -- saving, see savegame.py
    def _quiet(self, s: Seen, now: float) -> str:
        """Never in a hurry: what is saved then may be worse than the old save."""
        if s.trouble:
            return self._end(False, "there was trouble a short time ago (police, a fight, \"Wasted\" or \"Busted\")", now)
        if s.busy or s.braking or s.on_the_map or not s.minimap:
            self._calm_t = now
        if now - self._t > NOT_CALM_S:
            return self._end(False, "the minimap is not on the screen", now)
        if now - self._calm_t < CALM_BEFORE_S:
            return "wait"
        self._go(self._save, now)
        self._sent = False
        return "wait"

    def _save(self, s: Seen, now: float) -> str:
        if s.ended is not None and self._sent:
            return self._end(*s.ended, now)
        if not self._sent:
            self._sent = True
            return "save"
        return self._end(False, "it was interrupted", now)

    # -- 1. where is the character?
    def _look(self, s: Seen, now: float) -> str:
        if self.goal.kind in ("workout", "meditate"):  # the heart beside the Triangle prompt says more than any look round
            return self._begin(now)
        if s.blind:
            return self._end(False, "the car recognition does not work here (the log file says why), so it is not clear "
                                    "whether the character is on foot or in a vehicle", now)
        if s.on_the_map and self.goal.find and not self.dry_run:  # still open after an interruption, or the user has opened it
            self.vehicle, self._set = False, False
            self._go(self._map, now)
            return ""
        self._sits = self._sits + 1 if s.passenger or s.phone and self._called and not self._rode else 0
        if self._sits >= 3 and not self.dry_run:  # after an interruption, or the player has taken one
            if not self._set:
                return self._end(False, "the character sits in a cab: wait until it is over", now)
            self.vehicle = False
            self._go(self._cab, now)
            return ""
        if s.busy:  # the game's autodrive camera hides the minimap; it is being left
            self._t = now
        if s.looked is not None and s.minimap:
            self._looks = [(t, k) for t, k in self._looks if now - t <= 2 * LOOKS_S] + [(now, s.looked)]
        self._way |= s.route or s.pin
        self._on_map |= s.on_map or s.near
        told = [k for _, k in self._looks]
        for k, other in (("foot", "vehicle"), ("vehicle", "foot")):
            if told.count(k) >= max(SURE, MOST * len(told)) and other not in told and self._looks[-1][0] - self._looks[0][0] >= LOOKS_S:
                if self.goal.kind == "place" and self._set and not self._way and now - self._t <= LOOK_S:
                    return "look"  # the new route is not there yet
                self.vehicle = k == "vehicle"
                return self._begin(now)
        if now - self._t > LOOK_S:
            return self._end(False, "the minimap is not on the screen" if not self._looks else
                             "it is not clear whether the character is on foot or in a vehicle", now)
        return "look"

    def _begin(self, now: float) -> str:
        """The step after looking round."""
        if not self.vehicle and (self.goal.kind == "refuel" or self.goal.fuel):
            return self._end(False, "the character does not sit in a vehicle: get into your own one first", now)
        if self.goal.kind == "save" and self.vehicle:
            return self._end(False, "the character sits in a vehicle: stop and get out first", now)
        if self.goal.kind == "scan" and self.vehicle:
            return self._end(False, "the character sits in a vehicle: get out near the place first", now)
        if self._set:
            if self._rode and self.vehicle:
                return self._end(False, "the ride is over, but the character seems to sit in a vehicle", now)
            if self._rode and not self._way:  # the game takes a marker away that was reached
                return self._end(True, "the cab has arrived, and the marker is gone", now)
            if not self._way:
                return self._end(False, "the destination was set, but there is no route and no marker" if self.goal.find else
                                 "there is no route and no marker: set your destination on the map first", now)
            if self._rode and not self._on_map:
                return self._end(False, "the ride is over, but the marker is still too far away to walk", now)
            if self.goal.cab and self.vehicle:
                return self._end(False, "the character sits in a vehicle: get out first, then a cab can come", now)
            ride = not self.vehicle and not self._on_map
            if ride and not self.may_ride:
                return self._end(False, "it is too far to walk: get into your vehicle first. Or write \"take a cab to ...\", or allow "
                                        "cabs in the Controls tab", now)
            what = "take a cab" if ride else f"{'drive' if self.vehicle else 'walk'} to the marker"
        else:
            what = {"place": "look for it in the map's Index", "scan": "scan the place",
                    "workout": "start the exercise", "meditate": "start to meditate",
                    "save": "save the game", "refuel": "refuel"}[self.goal.kind]
        if self.dry_run:
            return self._end(False, f"this is a dry run, else Leonida would now {what}", now)
        self.log.append(f"Now: {what}." + (" It is near enough." if self.goal.cab and self._set and not ride and not self._rode else ""))
        if self.goal.kind == "save":
            self._go(self._quiet, now)
            self._calm_t = now
            return "wait"
        if self.goal.kind == "refuel":
            self._go(self._refuel, now)
            return ""
        self._go((self._cab if ride else self._travel) if self._set else self._map if self.goal.find else self._work, now)
        return ""

    # -- the destination, see mapindex.py
    def _map(self, s: Seen, now: float) -> str:
        if s.ended is not None and self._sent:
            if not s.ended[0]:
                return self._end(False, s.ended[1], now)
            self._set = True
            self._first(now)
            return "look"
        if not self._sent:
            self._sent = True
            return "map"
        return self._restart(now)

    # -- too far to walk, see cab.py
    def _cab(self, s: Seen, now: float) -> str:
        if s.ended is not None and self._sent:
            if not s.ended[0]:
                return self._end(False, f"it is too far to walk, and with the cab {s.ended[1]}", now)
            self._rode = True
            self._first(now)
            return "look"
        if not self._sent:
            self._sent = self._called = True
            return "cab"
        return self._restart(now)  # the cab waits, or it sits in it: cab.py finds out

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
            return {"workout": "work", "meditate": "calm"}.get(self.goal.kind, "scan")
        return self._restart(now)  # it is not running and has not said why: a lost picture or a short pause


_NOT = {"save": "NOT saved: ", "refuel": "NOT refuelled: "}
_FOR_THE_AI = re.compile(r"\. If (?:you see one|the weights are shown),.*|: look how far it is, and use reps.*"
                         r"|, (?:confirm it with A, )?and (?:then )?use reps.*", re.DOTALL)


def plain(why: str) -> str:
    """Without the advice that is meant for the AI."""
    return _FOR_THE_AI.sub("", why)
