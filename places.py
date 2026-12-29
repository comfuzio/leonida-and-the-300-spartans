"""Places on the GTA VI map: 'the nearest gym to Tequesta', 'Bantam Boxing Gym', 'gas station in Hamlet'.

An offline lookup, so an objective that names a place or a kind of place needs no guide search and no AI
call. The data is a compact copy of the GTA VI Landmarks Data by gtadb.org and contributors (CC BY 4.0,
https://map.gtadb.org), refreshed with ``python tools/update_places.py``. It has shops, services,
buildings and areas; it has no collectibles or missions, which still come from guides.

Coordinates are the game's own: x grows to the east, y to the north, about one metre per unit.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

DATA_FILE = Path(__file__).resolve().parent / "assets" / "gta_vi_places.json"
CREDIT = "GTA VI Landmarks Data (CC BY 4.0) — https://map.gtadb.org"
GAMES = ("GTA VI",)  # guide names of the games this data is for

# kind -> (what a player may call it, words that mark such a place in its name)
KINDS: dict[str, tuple[str, str]] = {
    "gym": (r"gyms?|work ?out|exercise", r"gym"),
    "guns": (r"gun (?:shops?|stores?)|weapons? (?:shops?|stores?)|ammu-?nation|buy (?:a |some )?(?:guns?|weapons?|ammo)",
             r"ammu-nation|gun supply|guns"),
    "gas": (r"gas(?: stations?)?|petrol(?: stations?)?|fuel|refuel", r"gas station|gas mart"),
    "hair": (r"barbers?|barber ?shops?|hair ?(?:cuts?|dressers?|salons?)", r"barbers?|hair|salon"),
    "tattoos": (r"tattoos?(?: (?:shops?|parlou?rs?))?", r"tattoos?"),
    "clothes": (r"cloth(?:es|ing)(?: (?:shops?|stores?))?|outfits?", r"cloth(?:es|ing)"),
    "shoes": (r"shoes?(?: (?:shops?|stores?))?|sneakers?", r"shoes?"),
    "convenience": (r"convenience stores?|corner shops?|24/7|snacks?", r"24/7|convenience"),
    "food": (r"food|eat|restaurants?|diners?|burgers?|pizza|hungry", r"diner|restaurant|pizza|burger"),
    "bar": (r"bars?|pubs?|drinks?", r"bar|pub"),
    "liquor": (r"liquor(?: (?:shops?|stores?))?|alcohol", r"liquor"),
    "bank": (r"banks?|atms?", r"bank"),
    "pawn": (r"pawn ?(?:shops?)?|sell (?:loot|stolen)", r"pawn"),
    "jewels": (r"jewell?(?:ery|ry|er|ers)?(?: (?:shops?|stores?))?", r"jewel\w*"),
    "electronics": (r"electronics?(?: (?:shops?|stores?))?", r"electronics?"),
    "modshop": (r"mod ?shops?|car (?:mods?|tuning)|customi[sz]e (?:my |the |a )?(?:car|vehicle|bike)", r"customs"),
    "paynspray": (r"pay ?'?n'? ?spray|respray|repair (?:my |the |a )?(?:car|vehicle|bike)", r"pay ?'?n'? ?spray"),
    "carwash": (r"car ?wash(?:es)?", r"car ?wash"),
    "garage": (r"garages?|parking", r"garage"),
    "hospital": (r"hospitals?|doctors?", r"(?<!animal )hospital(?! of)|medical center"),
    "police": (r"police(?: stations?| departments?)?|cops? stations?", r"police"),
    "airport": (r"airports?|airfields?", r"airport|airfield"),
    "train": (r"train(?: stations?)?|metro(?: stations?)?", r"train station|metro station"),
    "hotel": (r"hotels?|motels?", r"hotel|motel"),
    "marina": (r"marinas?|harbou?rs?|boat docks?", r"marina|harbou?r"),
    "golf": (r"golf(?: courses?)?", r"golf"),
    "tennis": (r"tennis(?: courts?)?", r"tennis"),
    "stripclub": (r"strip ?clubs?", r"strip ?club"),
    "nightclub": (r"night ?clubs?|clubbing", r"night ?club"),
    "racetrack": (r"race ?tracks?|raceways?", r"race ?track|raceway"),
}
_ALIASES = {"fastfood": "food", "restaurant": "food", "deli": "food", "streetfood": "food", "metro": "train",
            "metromover": "train", "formal": "clothes", "casual": "clothes", "sportswear": "clothes",
            "thrift": "clothes", "bargain": "clothes", "pay'n'spray": "paynspray", "beer": "bar"}
_FILLER = {"the", "and", "for", "with", "from", "into", "near", "nearest", "closest", "shop", "store", "street",
           "building", "vice", "city", "north", "south", "east", "west", "drive", "beach", "house", "park", "tower",
           "center", "centre", "county", "station", "club", "bar", "gym", "hotel", "island", "road", "avenue"}
_COMPASS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")


@dataclass(frozen=True)
class Place:
    name: str  # "Bantam Boxing Gym"
    area: str  # "Hamlet" / "Rockridge, Vice City"
    x: float
    y: float
    kinds: tuple[str, ...] = ()
    is_area: bool = False
    unsure: bool = False  # the contributors have not confirmed it in the finished game

    @property
    def label(self) -> str:
        return f"{self.name}, {self.area}" if self.area else self.name

    def distance(self, other: Place) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


def kinds_of(name: str, tags: list[str]) -> tuple[str, ...]:
    """Kinds from the data's own tags, plus the ones the name gives away (most places have no tags)."""
    found = {_ALIASES.get(t.lstrip("#"), t.lstrip("#")) for t in tags}
    low = name.lower()
    found |= {k for k, (_, in_name) in KINDS.items() if re.search(rf"\b(?:{in_name})\b", low)}
    return tuple(sorted(found & KINDS.keys()))


@lru_cache(maxsize=2)
def load(path: Path = DATA_FILE) -> tuple[Place, ...]:
    """All places, or none when the file is missing or damaged (Leonida then works as without it)."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return tuple(Place(n, a, float(x), float(y), tuple(k), bool(ar), bool(un))
                     for n, a, x, y, k, ar, un in raw["places"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("Place list not available: %r", exc)
        return ()


def _mentions(text: str, name: str) -> bool:
    name = name.lower()  # the plain search first: a pattern for each of 3000 names takes 0.2 s, in the reflex loop
    return name in text and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def _named_areas(text: str, places: tuple[Place, ...]) -> list[Place]:
    """Areas the text names, the most specific (longest name) first."""
    hits = [p for p in places if p.is_area and _mentions(text, p.name)]
    # "Vice City International Airport" also contains "Vice City": keep the longer one only
    return sorted((p for p in hits if not any(p is not q and p.name != q.name and p.name in q.name for q in hits)),
                  key=lambda p: -len(p.name))


def find(request: str, limit: int = 5, places: tuple[Place, ...] | None = None) -> list[Place]:
    """Places that answer ``request``: the ones it names, else the kind it asks for (in or near the area
    it names). Empty when the request is not about a place."""
    places = load() if places is None else places
    text = " ".join(request.lower().replace("’", "'").split())
    if not text or not places:
        return []
    areas = _named_areas(text, places)
    named = [p for p in places if not p.is_area and _distinctive(p.name) and _mentions(text, p.name)]
    if named:
        longest = max(len(p.name) for p in named)
        named = [p for p in named if len(p.name) == longest]
        return _rank(named, areas)[:limit]
    # The kind is looked for outside the area's name: "Rockridge Gas" is not asked for by "go to Rockridge".
    rest = text
    for a in areas:
        rest = re.sub(rf"(?<!\w){re.escape(a.name.lower())}(?!\w)", " ", rest)
    kinds = {k for k, (asked, _) in KINDS.items() if re.search(rf"\b(?:{asked})\b", rest)}
    if kinds:
        return _rank([p for p in places if not p.is_area and kinds & set(p.kinds)], areas)[:limit]
    return areas[:limit]


def _distinctive(name: str) -> bool:
    """False for names such as 'Parking' or 'The Beach' that turn up in ordinary sentences."""
    words = [w for w in re.findall(r"[a-z0-9']+", name.lower()) if len(w) > 2]
    return len(words) >= 2 and any(w not in _FILLER for w in words)


def _rank(found: list[Place], areas: list[Place]) -> list[Place]:
    if not areas:
        return sorted(found, key=lambda p: p.unsure)
    a = areas[0]
    inside = lambda p: a.name.lower() in p.area.lower()  # noqa: E731
    return sorted(found, key=lambda p: (not inside(p), p.unsure, p.distance(a)))


_GO = re.compile(r"^(?:please\s+)?(?:(?:go|drive|ride|walk|run|travel|head|get|take me|bring me|navigate)\s+to"
                 r"|find|visit|(?:the\s+)?(?:nearest|closest)|where(?:'s| is))\b")
_MORE = re.compile(r"\b(?:and|then|all|every|each|collect|steal|win|kill|buy|sell|rob)\b|[,;#\d]")


def destination(request: str, game: str = "GTA VI", places: tuple[Place, ...] | None = None) -> list[Place]:
    """Places for a request that only asks to get somewhere ('go to the nearest gym', or just a place's
    name), so it needs neither a guide nor an AI plan. Empty for anything more than that."""
    if game not in GAMES:
        return []
    text = " ".join(request.lower().replace("’", "'").split()).rstrip(".!?")
    found = find(text, places=places)
    if not found:
        return []
    if text == found[0].name.lower():
        return found
    m = _GO.match(text)
    rest = text.replace(found[0].name.lower(), " ")  # a name may contain "and", a comma or a number
    if m is None or _MORE.search(rest):
        return []
    if found[0].is_area and " to " not in m.group(0) + " ":  # "find X in Tequesta": X is not in the list
        return []
    return found


def direction(frm: Place, to: Place) -> str:
    angle = math.degrees(math.atan2(to.x - frm.x, to.y - frm.y)) % 360
    return _COMPASS[round(angle / 45) % 8]


def place_notes(request: str, game: str = "GTA VI", limit: int = 5,
                places: tuple[Place, ...] | None = None) -> str:
    """The found places as a short text for the AI, or "" when there are none."""
    if game not in GAMES:
        return ""
    places = load() if places is None else places
    found = find(request, limit, places)
    if not found:
        return ""
    lines = []
    areas = [a for a in _named_areas(" ".join(request.lower().replace("’", "'").split()), places) if a not in found]
    if areas and not any(areas[0].name.lower() in p.area.lower() for p in found):
        lines.append(f"(none known in {areas[0].name}; these are the closest to it)")
    elif not areas and len(found) > 1:
        lines.append("(from the whole map, not sorted by distance: the game's map shows which one is nearest)")
    big = [p for p in places if p.is_area]
    for p in found:
        near = min((a for a in big if a.name != p.name), key=p.distance, default=None)
        where = f"about {_round(p.distance(near))} m {direction(near, p)} of the middle of {near.name}" if near else ""
        lines.append(f"- {p.label}" + (f": {where}" if where else "") + (" (not confirmed)" if p.unsure else ""))
    return ("PLACES ON THE MAP (community data, north is up; the game's own map and icons are right if they "
            "disagree):\n" + "\n".join(lines))


def _round(metres: float) -> int:
    return max(50, int(round(metres / 50) * 50))
