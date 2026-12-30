"""Hunting: the whole hunt for one animal, step by step. Not used by the app yet, tried only in a pretended world
(tools/hunt_world.py). It decides what comes next; walking, driving, saving and the shot itself are done by others.

    save, drive to the edge of the area, walk in, look for the animal, one shot, see what became of it,
    large: go to the body, D-pad up when the game asks, so that the giver gets the picture and fetches it,
    small: go to the body, hold Triangle, carry it to the car, drive to the giver, hand it over.

What went wrong cannot be repaired by going on, only by loading the save. So a missed shot, a ruined animal, an attack, death or
the police end the hunt at once: everything is let go, and ``report`` says what happened. No button is pressed without the game's
own sign for it, and "cannot tell" is never taken for yes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from hunting import Animal

LOAD = "Load the save from before the hunt."


@dataclass(frozen=True)
class See:
    """What is known at this moment. None: cannot tell."""

    saved: bool | None = None
    area_m: float | None = None  # to the edge of the area; 0: inside
    soft_ground: bool | None = None  # swamp, mud or water ahead of the car
    in_car: bool | None = None
    animal: bool | None = None  # the right kind is in view
    shot: str = ""  # hunt_shot: "", "waiting", "fired" or "let go"
    lies: bool | None = None  # it is down
    ruined: bool | None = None
    body_m: float | None = None
    asks_photo: bool | None = None  # the game asks for D-pad up
    sent: bool | None = None  # the picture has gone to the giver
    asks_pick_up: bool | None = None
    carries: bool | None = None
    car_m: float | None = None
    asks_stow: str | None = None  # the button the game names for putting it into the car
    stowed: bool | None = None
    giver_m: float | None = None
    asks_deliver: str | None = None  # the button the game names; "" when walking in is enough
    delivered: bool | None = None
    beast_m: float | None = None  # the nearest animal that attacks
    hurt: bool | None = None
    dead: bool | None = None
    police: bool | None = None


@dataclass(frozen=True)
class Do:
    """One order. ``press``/``hold``: a button of the controller."""

    what: str
    press: str = ""
    hold: str = ""
    why: str = ""


class Hunt:
    """``step(now, see)`` as often as there is something new, until ``over``."""

    WALK_FROM = 120.0  # m from the area: from here on foot, so that the car scares nothing
    AT_BODY, AT_CAR, AT_GIVER = 2.5, 3.0, 4.0  # m
    KEEP_OFF = 30.0  # m from an animal that attacks
    TRIES = 4  # how often a shot may be let go
    AGAIN = 4.0  # s until a button is pressed again when the game still asks
    LIMIT = {"save": 90, "drive": 900, "walk": 420, "search": 900, "shoot": 60, "check": 8, "go to the body": 180, "photo": 45,
             "pick up": 30, "to the car": 300, "stow": 30, "drive back": 900, "deliver": 120}  # s
    HOLD_S = 6.0  # Triangle at most so long

    def __init__(self, animal: Animal) -> None:
        self.animal, self.name, self.over, self.good, self.report = animal, "save", False, False, ""
        self.log: list[tuple[float, str]] = []
        self._since: float | None = None
        self._tries = 0
        self._shots = 0
        self._pressed = -99.0
        self._held: float | None = None
        self._steps: dict[str, Callable[[float, See], Do]] = {
            "save": self._save, "drive": self._drive, "walk": self._walk, "search": self._search, "shoot": self._shoot, "check": self._check,
            "go to the body": self._body, "photo": self._photo, "pick up": self._pick_up, "to the car": self._to_car, "stow": self._stow,
            "drive back": self._back, "deliver": self._deliver}
        if animal.large is None:
            self._end("It is not known whether this animal is carried or photographed.", load=False)

    # ------------------------------------------------------------ the frame
    def step(self, now: float, see: See) -> Do:
        if self.over:
            return Do("let go of everything", why=self.report)
        if self._since is None:
            self._since = now
            self.log.append((now, self.name))
        bad = self._gone_wrong(see)
        if bad:
            return self._end(bad)
        if self.name != "save" and now - self._since > self.LIMIT[self.name]:
            return self._end(f"The step \"{self.name}\" took too long.", load=self._shots > 0)
        if self.name in ("walk", "search", "go to the body", "pick up", "photo") and see.beast_m is not None and see.beast_m < self.KEEP_OFF:
            self._held = None
            return Do("back away", why="an animal that attacks is near")
        return self._steps[self.name](now, see)

    def _gone_wrong(self, see: See) -> str:
        if see.dead:
            return "The character died."
        if see.police:
            return "The police are after the character."
        if see.hurt:
            return "Something attacked the character."
        if self._shots and see.ruined:
            return "The animal is ruined."
        return ""

    def _end(self, why: str, load: bool = True) -> Do:
        self.over, self._held = True, None
        load = load and self.name != "save"
        self.report = f"{self.animal.name}: {why}" + (f" {LOAD}" if load else "")
        return Do("let go of everything", why=self.report)

    def _next(self, now: float, name: str, see: See) -> Do:
        self.name, self._since, self._pressed, self._held = name, now, -99.0, None
        self.log.append((now, name))
        return self._steps[name](now, see)

    def _when_asked(self, now: float, button: str | None, wait: str) -> Do:
        """Press what the game asks for, and not again right away."""
        if button and now - self._pressed > self.AGAIN:
            self._pressed = now
            return Do(wait, press=button)
        return Do("wait", why=wait)

    # ------------------------------------------------------------ the steps
    def _save(self, now: float, see: See) -> Do:
        if see.saved:
            return self._next(now, "drive", see)
        if see.saved is False or now - self._since > self.LIMIT["save"]:
            return self._end("The game could not be saved, so there is no hunt.")
        return Do("save")

    def _drive(self, now: float, see: See) -> Do:
        if see.area_m is None:
            return Do("wait", why="the way to the area is not known")
        # Swamp swallows cars, and "cannot tell" is as good as swamp when the area is near.
        if see.area_m <= self.WALK_FROM or see.soft_ground or see.soft_ground is None and see.area_m < 2 * self.WALK_FROM:
            return self._next(now, "walk", see)
        return Do("drive to the area")

    def _walk(self, now: float, see: See) -> Do:
        if see.in_car is None:  # the same button gets in again
            return Do("wait", why="in the car or not?")
        if see.in_car:
            return Do("get out")
        if see.area_m is not None and see.area_m <= 0:
            return self._next(now, "search", see)
        return Do("walk to the area")

    def _search(self, now: float, see: See) -> Do:
        return self._next(now, "shoot", see) if see.animal and see.shot in ("", "waiting") else Do("look for the animal")

    def _shoot(self, now: float, see: See) -> Do:
        if see.shot == "fired":
            self._shots += 1
            return self._next(now, "check", see)
        if see.shot == "let go" or see.animal is False:
            self._tries += 1
            if self._tries >= self.TRIES:
                return self._end("No good shot came, so none was fired.", load=False)
            return self._next(now, "search", see)
        return Do("one shot")

    def _check(self, now: float, see: See) -> Do:
        if see.lies and see.ruined is False:
            return self._next(now, "go to the body", see)
        if see.lies is False and now - self._since > 3.0:
            return self._end("The shot missed.")
        return Do("wait", why="what became of the animal?")

    def _body(self, now: float, see: See) -> Do:
        if see.body_m is not None and see.body_m <= self.AT_BODY:
            return self._next(now, "photo" if self.animal.large else "pick up", see)
        return Do("walk to the body")

    def _photo(self, now: float, see: See) -> Do:
        if see.sent:
            return self._done("The giver has the picture and fetches the animal.")
        return self._when_asked(now, "dpad_up" if see.asks_photo else None, "send the picture")

    def _pick_up(self, now: float, see: See) -> Do:
        if see.carries:
            return self._next(now, "to the car", see)
        if self._held is not None and now - self._held <= self.HOLD_S:  # the sign may go away while the button is held
            return Do("pick it up", hold="triangle")
        if see.asks_pick_up and (self._held is None or now - self._held > self.HOLD_S + 1.0):
            self._held = now
            return Do("pick it up", hold="triangle")
        return Do("wait", why="the game does not offer to pick it up")

    def _to_car(self, now: float, see: See) -> Do:
        if see.carries is False:
            return self._end("The animal was lost on the way to the car.")
        if see.car_m is not None and see.car_m <= self.AT_CAR:
            return self._next(now, "stow", see)
        return Do("carry it to the car")

    def _stow(self, now: float, see: See) -> Do:
        return self._next(now, "drive back", see) if see.stowed else self._when_asked(now, see.asks_stow, "put it into the car")

    def _back(self, now: float, see: See) -> Do:
        if see.giver_m is not None and see.giver_m <= self.AT_GIVER:
            return self._next(now, "deliver", see)
        return Do("drive to the giver")

    def _deliver(self, now: float, see: See) -> Do:
        if see.delivered:
            return self._done("Delivered.")
        return Do("walk in") if see.asks_deliver == "" else self._when_asked(now, see.asks_deliver, "hand it over")

    def _done(self, what: str) -> Do:
        self.over = self.good = True
        self.report = f"{self.animal.name}: {what}"
        return Do("let go of everything", why=self.report)
