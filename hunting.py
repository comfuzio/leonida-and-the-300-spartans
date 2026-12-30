"""GTA VI's hunting missions: which animals each one needs, with what, and what to do with them afterwards. Not used by the app yet.

The facts are in ``assets/gta_vi_hunting.json``, each with its sources and how certain it is. They are not official and nobody
checked them in the game. What is not known says "unknown" there, and here it is ``None``: nothing is guessed. Where the player's
own rules differ from the guides, the player's rules count: a sniper rifle only, one bullet, and what to do with the body.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "assets" / "gta_vi_hunting.json"
SNIPER = "sm69"  # the player's rule: only sniper rifles
UNKNOWN = "unknown"


@lru_cache(maxsize=1)
def facts() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Animal:
    id: str
    name: str
    large: bool | None  # True: a picture goes to the giver, who fetches it; False: carry it; None: not known
    advised: str | None  # the weapon the guides advise; None: they disagree or say nothing
    attacks: bool | None
    where: str | None

    @property
    def gun(self) -> str:
        return SNIPER

    @property
    def guides_disagree(self) -> bool:
        """The guides advise another weapon than the player's rule, or do not agree."""
        return self.advised != SNIPER


@dataclass(frozen=True)
class Wanted:
    animal: Animal
    count: int
    time: str | None


def known(value: str | None) -> str | None:
    return None if value in (None, "", UNKNOWN) else value


@lru_cache(maxsize=1)
def animals() -> dict[str, Animal]:
    return {a["id"]: Animal(a["id"], a["name"], {"large": True, "small": False}.get(a["size"]), known(a["weapon"]),
                            {"attacks": True, "none known": False}.get(a["danger"]), known(a["area"])) for a in facts()["animals"]}


def find(name: str) -> Animal | None:
    """By the name the game shows. The exact kind counts: a grey fox is no golden fox."""
    want = " ".join(name.lower().replace("-", " ").split())
    return next((a for a in animals().values() if " ".join(a.name.lower().replace("-", " ").split()) == want), None)


def mission(number: int) -> dict:
    """0 is the first hunt with the giver, 1 to 15 are his target decks."""
    return next(m for m in facts()["missions"] if m["number"] == number)


def wanted(number: int) -> list[Wanted]:
    return [Wanted(animals()[a["id"]], a["count"], known(a["time"])) for a in mission(number).get("animals", [])]


def areas(number: int) -> list[tuple[str, int]]:
    """The names of the areas, and how many guides name each; the one that most name comes first."""
    count: dict[str, int] = {}
    for claim in mission(number).get("areas", {}).get("claims", []):
        for a in claim["areas"]:
            count[a] = count.get(a, 0) + 1
    return sorted(count.items(), key=lambda c: -c[1])


def warnings(number: int) -> list[str]:
    """What to think of before this hunt."""
    out = []
    for w in wanted(number):
        a = w.animal
        if a.attacks:
            out.append(f"{a.name}: attacks when somebody comes close.")
        elif a.attacks is None:
            out.append(f"{a.name}: whether it hurts the character is not known.")
        if a.large is None:
            out.append(f"{a.name}: whether it is carried or photographed is not known.")
        if a.guides_disagree:
            names = {"w22": "the small W-22 rifle", "mediator": "the Mediator carbine"}
            out.append(f"{a.name}: the guides advise {names.get(a.advised, 'different weapons')}; a sniper rifle may ruin it.")
        if w.time and "night" in w.time:
            out.append(f"{a.name}: {w.time}.")
    return out
