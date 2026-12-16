"""E-Arena's "Leonida guides": ordered target lists written for this app (format ``leonida-guide`` v1).

Pure reading and matching, no AI calls:

* ``from_json`` / ``from_html`` turn a ``/leonida.json`` document or a guide page (which embeds the same
  object) into a validated ``StructuredGuide``. Any host serving the format works.
* ``fetch_index`` reads the site's list of guides; ``find_for`` picks the ones for a game and a request.
* ``select_targets`` decides which targets a request covers ("all Letter Scraps", "#5-12", "Sunken Bell").

Everything in a guide is untrusted text from the web: types are checked, lengths and counts capped,
control characters and markup brackets removed, and every field becomes a single line, so a guide can
only describe targets and never adds lines of its own to the telemetry or the prompt.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import httpx2 as httpx

log = logging.getLogger(__name__)

GUIDE_FORMAT = "leonida-guide"
INDEX_FORMAT = "leonida-guide-index"
VERSION = 1
SCRIPT_ID = "leonida-guide"
JSON_SUFFIX = "/leonida.json"
INDEX_URLS = ("https://e-arena.eu/leonida/index.json", "https://e-arena.gr/leonida/index.json")

KINDS = ("collectible", "trophy", "mission", "activity")
MAX_TARGETS = 500  # the site's own limit per guide
MAX_JSON_CHARS = 4_000_000
MAX_INDEX_BYTES = 2_000_000
MAX_INDEX_GUIDES = 2000
INDEX_TTL_S = 600.0  # the site caches for minutes too; a failed lookup is remembered for a shorter time
INDEX_RETRY_S = 60.0


class FormatError(ValueError):
    """Not a Leonida guide this version can read."""


class UnsupportedVersion(FormatError):
    """A Leonida guide in a newer format version."""


@dataclass(frozen=True)
class GuideTarget:
    id: str
    name: str
    kind: str = "collectible"
    location_hint: str = ""
    completion_signal: str = ""
    character: str = ""
    coords: tuple[float, ...] = ()  # (x, y) or (x, y, z) on the game's own map
    image_notes: tuple[str, ...] = ()  # alt texts of the map image and the screenshot
    local_text: str = ""  # Greek name and hint, only used to match Greek requests

    @property
    def coords_text(self) -> str:
        return ", ".join(f"{axis} {value:g}" for axis, value in zip("XYZ", self.coords, strict=False))

    @property
    def where(self) -> str:
        """Location hint plus the map coordinates, for games that show them."""
        extra = f"(map coordinates: {self.coords_text})" if self.coords else ""
        return " ".join(x for x in (self.location_hint, extra) if x)

    @property
    def objective(self) -> str:
        verb = {"collectible": "Collect", "trophy": "Earn the trophy", "mission": "Complete the mission",
                "activity": "Complete the activity"}.get(self.kind, "Do")
        return f"{verb}: {self.name}." + (f" Location: {self.where}" if self.where else "")


@dataclass(frozen=True)
class StructuredGuide:
    url: str
    title: str
    game: str
    targets: tuple[GuideTarget, ...]
    language: str = "en"
    intro: str = ""
    platforms: tuple[str, ...] = ()
    updated: str = ""
    skipped: int = 0  # entries left out because they were invalid, repeated or over the limit

    def uid(self, target: GuideTarget) -> str:
        """Key for remembering progress: stays the same when the guide is edited, reordered or renamed."""
        return f"{self.url}#{target.id}"


@dataclass(frozen=True)
class IndexEntry:
    title: str
    game: str
    url: str
    language: str = "en"
    targets: int = 0


# ------------------------------------------------------------------ untrusted values
def _text(value: object, limit: int) -> str:
    """One clean line of at most ``limit`` characters; anything that is not text becomes ''."""
    if not isinstance(value, str):
        return ""
    value = value[:limit * 4].replace("<", "‹").replace(">", "›")
    # Control, invisible-format (zero width, bidi overrides), surrogate and private characters become spaces.
    value = "".join(" " if unicodedata.category(c)[0] == "C" else c for c in value)
    return " ".join(value.split())[:limit].rstrip()


def _web_url(value: object) -> str:
    """A canonical http(s) address (no query or fragment), or ''."""
    if not isinstance(value, str) or len(value) > 1000:
        return ""
    try:
        parts = urlsplit(value.strip())
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname or parts.username is not None:
            return ""
        host = parts.hostname.lower() + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return ""
    path = quote(unquote(parts.path), safe="/-._~").rstrip("/")
    return urlunsplit((parts.scheme.lower(), host, path, "", ""))


def page_url(url: str) -> str:
    """Address of the guide page for a page or ``/leonida.json`` address."""
    url = _web_url(url)
    return url[:-len(JSON_SUFFIX)] if url.endswith(JSON_SUFFIX) else url


def is_json_url(url: str) -> bool:
    return _web_url(url).endswith(JSON_SUFFIX)


def _coords(value: object) -> tuple[float, ...]:
    if not isinstance(value, dict):
        return ()
    out = []
    for axis in ("x", "y", "z"):
        v = value.get(axis)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) <= 1e7 or not math.isfinite(v):
            break
        out.append(float(v))
    return tuple(out) if len(out) >= 2 else ()


def _target(raw: object) -> GuideTarget | None:
    if not isinstance(raw, dict):
        return None
    tid, name = raw.get("id"), _text(raw.get("name"), 200)
    if not isinstance(tid, str) or not re.fullmatch(r"[\w.-]{1,120}", tid) or not name:
        return None
    kind = raw.get("kind")
    alts = []
    for key, label in (("map_image", "Map image"), ("screenshot", "Screenshot")):
        image = raw.get(key)
        alt = _text(image.get("alt"), 300) if isinstance(image, dict) else ""
        if alt:
            alts.append(f"{label}: {alt}")
    return GuideTarget(id=tid, name=name, kind=kind if kind in KINDS else "other",
                       location_hint=_text(raw.get("location_hint"), 800),
                       completion_signal=_text(raw.get("completion_signal"), 400),
                       character=_text(raw.get("character"), 80), coords=_coords(raw.get("coords")),
                       image_notes=tuple(alts),
                       local_text=(_text(raw.get("name_local"), 200) + " "
                                   + _text(raw.get("location_hint_local"), 800)).strip())


# ------------------------------------------------------------------ reading a guide
def _load(text: str, fmt: str) -> dict:
    if len(text) > MAX_JSON_CHARS:
        raise FormatError("The guide data is too large")
    try:
        data = json.loads(text.lstrip("﻿"))
    except (ValueError, RecursionError) as exc:
        raise FormatError("Not valid JSON") from exc
    if not isinstance(data, dict) or data.get("format") != fmt:
        raise FormatError(f"Not a {fmt} document")
    version = data.get("version")
    if isinstance(version, bool) or version != VERSION:
        raise UnsupportedVersion(f"Unknown {fmt} version {str(version)[:20]!r}")
    return data


def document_format(text: str) -> str:
    """The ``format`` of a JSON document, or '' when it is not one."""
    if not text.lstrip("﻿ \t\r\n").startswith("{") or len(text) > MAX_JSON_CHARS:
        return ""
    try:
        fmt = json.loads(text.lstrip("﻿")).get("format")
    except (ValueError, RecursionError):
        return ""
    return fmt if isinstance(fmt, str) else ""


def from_json(text: str, fetched_url: str = "") -> StructuredGuide:
    """Validated guide from the JSON document. Raises FormatError when it is not one."""
    data = _load(text, GUIDE_FORMAT)
    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list):
        raise FormatError("The guide has no target list")
    targets: dict[str, GuideTarget] = {}
    for raw in raw_targets[:MAX_TARGETS]:
        t = _target(raw)
        if t is not None:
            targets.setdefault(t.id, t)
    if not targets:
        raise FormatError("The guide has no usable targets")
    # The guide may name its own address only on the site it came from: progress is stored under it.
    fetched, claimed = page_url(fetched_url), page_url(data.get("url") if isinstance(data.get("url"), str) else "")
    if fetched and (not claimed or urlsplit(claimed).netloc != urlsplit(fetched).netloc):
        claimed = fetched
    platforms = data.get("platforms")
    return StructuredGuide(
        url=claimed, title=_text(data.get("title"), 200) or "Leonida guide", game=_text(data.get("game"), 120),
        targets=tuple(targets.values()), language="el" if data.get("language") == "el" else "en",
        intro=_text(data.get("intro"), 1500),
        platforms=tuple(p for p in (_text(x, 60) for x in platforms[:20]) if p) if isinstance(platforms, list) else (),
        updated=_text(data.get("updated"), 40), skipped=len(raw_targets) - len(targets))


def from_soup(soup, url: str = "") -> StructuredGuide | None:
    """The guide embedded in a page, or None when the page has none this version can read."""
    script = soup.find("script", id=SCRIPT_ID)
    if script is None:
        return None
    try:
        return from_json(script.string or "", url)
    except FormatError as exc:
        log.info("Leonida guide data on %s not used: %s", url, exc)
        return None


# ------------------------------------------------------------------ matching games
_EDITION_WORDS = {"the", "enhanced", "legacy", "edition", "deluxe", "ultimate", "complete", "goty", "pc", "ps4", "ps5"}
_ROMAN = {"ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10",
          "xi": "11", "xii": "12", "xiii": "13", "xiv": "14", "xv": "15", "xvi": "16"}


def _fold(text: str) -> str:
    """Lower case without accents, so 'ΚΛΕΙΔΙ' matches 'Κλειδί'."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def _game_tokens(name: str) -> tuple[str, ...]:
    s = re.sub(r"\([^)]*\)|[™®©]", " ", name)
    s = re.sub(r"['’]", "", _fold(s)).replace("grand theft auto", "gta")
    s = re.sub(r"(?<=[^\W\d_])(?=\d)", " ", s)  # gta6 -> gta 6
    words = [w for w in re.findall(r"[^\W_]+", s) if w not in _EDITION_WORDS]
    return tuple(_ROMAN.get(w, w) if i else w for i, w in enumerate(words))


def _game_forms(name: str) -> set[str]:
    forms = set()
    # "The Witcher 3: Wild Hunt" is also "The Witcher 3" (only when the part before the colon has a number).
    for part in (name, re.split(r":| [-–] ", name)[0]):
        tokens = _game_tokens(part)
        if tokens and (part == name or any(t.isdigit() for t in tokens)):
            forms.add("".join(tokens))
            if sum(not t.isdigit() for t in tokens) >= 3:  # Red Dead Redemption 2 -> rdr2
                forms.add("".join(t if t.isdigit() else t[0] for t in tokens))
    return forms


def same_game(a: str, b: str) -> bool:
    """'GTA VI' = 'Grand Theft Auto VI' = 'GTA 6', but not 'GTA V'."""
    return bool(_game_forms(a) & _game_forms(b))


# ------------------------------------------------------------------ matching a request
_FILLER = set(_fold("""a an the and or of to in on at for with by from near all every each everything complete completion
    no number numbers get me my i want need please collect find do finish earn unlock guide guides walkthrough following follow
    location locations achievement achievements ign leonida earena arena game gta percent
    ολα ολες ολους τα το τη την τις τους τον ο η οι και στο στη στην στα στις στους του της των για με απο
    βρες μαζεψε οδηγος""").split())
_KIND_WORDS = {_fold(word): kind for word, kind in (
    ("collectible", "collectible"), ("trophy", "trophy"), ("mission", "mission"), ("activity", "activity"),
    ("συλλεκτικα", "collectible"), ("συλλεκτικο", "collectible"), ("τροπαια", "trophy"),
    ("αποστολες", "mission"), ("δραστηριοτητες", "activity"))}
_ALL_WORDS = set(_fold("all every everything ολα ολες ολους").split())


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[^\W\d_]+", re.sub(r"(?<=\w)['’]s\b|['’]", "", _fold(text))) if len(w) > 1}


def _content(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _FILLER}


def _numbers(text: str) -> set[int]:
    """Numbers in a name: 'Letter Scrap 12/50' -> {12}."""
    return {int(n) for n in re.findall(r"\d{1,9}", re.sub(r"(\d)\s*/\s*\d+", r"\1", text))}


def _phrase(text: str) -> str:
    s = re.sub(r"(\d)\s*/\s*\d+", r"\1", _fold(text))
    return " ".join(w for w in re.findall(r"[^\W_]+", s) if w not in ("no", "number"))


def _without_game(request: str, games: tuple[str, ...]) -> str:
    """The request without the game's name, so 'GTA 6 letter scraps' does not ask for number 6."""
    s = re.sub(r"\bgrand theft auto\b", "gta", request, flags=re.I)
    s = re.sub(r"\bgta\s*-?\s*(?:vi|v|iv|iii|[3-6])\b", " ", s, flags=re.I)
    for g in games:
        plain = re.sub(r"\([^)]*\)", "", g).strip()
        if len(plain) > 2:
            s = re.sub(rf"(?<!\w){re.escape(plain)}(?!\w)", " ", s, flags=re.I)
    return s


def select_targets(guide: StructuredGuide, request: str = "", games: tuple[str, ...] = (),
                   strict: bool = False) -> list[GuideTarget] | None:
    """The targets of ``guide`` that ``request`` asks for, in the guide's order.

    * nothing specific ("", "all", "100%") -> every target (None with ``strict``, when the guide was not
      picked by the user and something has to tie it to the request);
    * a target's name -> that target;
    * words from the guide's title or intro -> every target, narrowed by words found only in some names,
      kinds or location hints ("hidden packages", "trophies", "... downtown");
    * numbers ("#12", "5-12", "1, 3 and 7", "first 10") -> those items.

    None means the guide does not clearly cover the request, so the caller should look elsewhere."""
    targets = list(guide.targets)
    request = _without_game(request[:500], (*games, guide.game)).strip()
    request = re.sub(r"\b100\s*(?:%|percent)", " all ", request, flags=re.I)

    exact = [t for t in targets if _phrase(t.name) == _phrase(request)]
    if exact:
        return exact

    first = re.search(r"\bfirst\s+(\d{1,4})\b", request, re.I)
    if first:
        request = request.replace(first.group(0), " ")
    wanted: set[int] = set()
    sure = False  # "#12" and ranges are certainly item numbers; a bare number may be a total
    rest = re.sub(r"(\d)\s*/\s*\d+", r"\1", request)
    for lo, hi in re.findall(r"(\d{1,9})\s*(?:-|–|—|to|through|until|εως|έως|ως)\s*#?(\d{1,9})(?!\d)", rest, re.I):
        lo, hi = int(lo), int(hi)
        if lo <= hi:
            wanted |= {n for t in targets for n in _numbers(t.name) if lo <= n <= hi} or {-1}
            sure = True
    if not sure:
        wanted = _numbers(rest)
        sure = bool(re.search(r"#\s*\d", rest))
    asked_all = bool(set(re.findall(r"[^\W\d_]+", _fold(request))) & _ALL_WORDS)
    if wanted and not sure and (asked_all or wanted <= _numbers(guide.title) | {len(targets)}):
        wanted = set()  # "all 50 letter scraps"

    words = _content(request)
    kinds = {_KIND_WORDS[w] for w in words if w in _KIND_WORDS}
    words -= set(_KIND_WORDS)
    title = _content(_without_game(guide.title, (*games, guide.game)))
    names = {t.id: _content(f"{t.name} {t.local_text}") for t in targets}

    if len(wanted) <= 1 and words:
        named = _named_in(request, targets, words - title)
        if named:
            return named

    if words:
        picked = [t for t in targets if words <= names[t.id]]
        if not picked:
            if words <= title or words <= title | _content(guide.intro):
                picked = targets
            elif words & title or any(words & names[t.id] for t in targets):
                picked = [t for t in targets
                          if words <= title | names[t.id] | _content(f"{t.location_hint} {t.local_text}")]
        if not picked:
            return None
    else:
        if strict and not any(w in _KIND_WORDS and _KIND_WORDS[w] in kinds for w in title):
            return None
        picked = targets
    if kinds and {t.kind for t in picked} - kinds:
        of_kind = [t for t in picked if t.kind in kinds]
        # "the Keykeeper trophy" for a guide of collectibles means the whole guide, not "no trophies here".
        picked = of_kind or (picked if words else [])
    if wanted:
        picked = [t for t in picked if _numbers(t.name) & wanted]
    if first:
        picked = picked[:int(first.group(1))]
    return picked or None


def _named_in(request: str, targets: list[GuideTarget], unexplained: set[str]) -> list[GuideTarget]:
    """Targets whose full name appears in the request ('Collect Letter Scrap #12 following the guide'),
    as long as the names account for every word the guide's title does not."""
    text = f" {_phrase(request)} "
    found = [t for t in targets if _content(t.name) and f" {_phrase(t.name)} " in text]
    longest = [t for t in found if not any(_phrase(t.name) != _phrase(o.name)
                                           and f" {_phrase(t.name)} " in f" {_phrase(o.name)} " for o in found)]
    covered = set().union(*(_content(t.name) for t in longest)) if longest else set()
    return longest if unexplained <= covered else []


# ------------------------------------------------------------------ E-Arena's index
def parse_index(text: str, hosts: tuple[str, ...] = ("e-arena.eu", "e-arena.gr")) -> list[IndexEntry]:
    data = _load(text, INDEX_FORMAT)
    rows = data.get("guides")
    out: dict[str, IndexEntry] = {}
    for raw in rows[:MAX_INDEX_GUIDES] if isinstance(rows, list) else []:
        if not isinstance(raw, dict):
            continue
        url, title, game = page_url(raw.get("url") or ""), _text(raw.get("title"), 200), _text(raw.get("game"), 120)
        host = urlsplit(url).hostname or ""
        if not title or not game or not any(host == h or host.endswith("." + h) for h in hosts):
            continue  # the index may only point at its own site
        count = raw.get("targets")
        out.setdefault(url, IndexEntry(title, game, url, "el" if raw.get("language") == "el" else "en",
                                       count if isinstance(count, int) and not isinstance(count, bool) else 0))
    return list(out.values())


_index_lock = threading.Lock()
_index_cache: tuple[float, list[IndexEntry]] | None = None  # (valid until, entries)


def _download(url: str) -> str:
    with httpx.Client(headers={"User-Agent": "LeonidaAutopilot", "Accept": "application/json"},
                      follow_redirects=True, timeout=8.0) as client:
        return read_capped(client, url, MAX_INDEX_BYTES)[0]


def read_capped(client, url: str, limit: int) -> tuple[str, str]:
    """GET a page without ever holding more than ``limit`` bytes. Returns (text, final address)."""
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        body = bytearray()
        for chunk in resp.iter_bytes():
            body += chunk
            if len(body) > limit:
                raise FormatError("The page is too large")
        try:
            text = bytes(body).decode(resp.encoding or "utf-8", errors="replace")
        except LookupError:  # unknown charset name
            text = bytes(body).decode("utf-8", errors="replace")
        return text, str(resp.url)


def fetch_index() -> list[IndexEntry]:
    """Every guide E-Arena lists. Never raises: no network, an empty list or an unknown version give []."""
    global _index_cache
    with _index_lock:
        now = time.monotonic()
        if _index_cache is not None and now < _index_cache[0]:
            return _index_cache[1]
        entries: list[IndexEntry] = []
        ttl = INDEX_RETRY_S
        for url in INDEX_URLS:  # the .gr list is only asked when .eu does not answer
            try:
                entries, ttl = parse_index(_download(url)), INDEX_TTL_S
                break
            except Exception as exc:  # noqa: BLE001 - this lookup must never get in the way of a search
                log.info("E-Arena guide list %s not used: %s", url, exc)
        _index_cache = (time.monotonic() + ttl, entries)
        return entries


def candidates(entries: list[IndexEntry], games: tuple[str, ...], request: str, limit: int = 3) -> list[IndexEntry]:
    """Guides for the game, most promising title first (English before Greek on a tie)."""
    words = _content(_without_game(request, games))
    mine = [e for e in entries if any(same_game(e.game, g) for g in games if g)]
    return sorted(mine, key=lambda e: (-len(words & _content(e.title)), e.language != "en"))[:limit]


@dataclass
class Match:
    guide: object  # ign_scraper.Guide with ``structured`` set
    targets: list[GuideTarget] = field(default_factory=list)


def find_for(request: str, games: tuple[str, ...], fetch) -> Match | None:
    """Best E-Arena guide for the request, or None. Free: one small list plus at most three pages.
    ``fetch(url)`` returns an ``ign_scraper.Guide``."""
    for entry in candidates(fetch_index(), games, request):
        try:
            guide = fetch(entry.url)
        except Exception as exc:  # noqa: BLE001 - fall back to the normal search
            log.info("E-Arena guide %s not used: %s", entry.url, exc)
            continue
        if guide.structured is None:
            continue
        targets = select_targets(guide.structured, request, games, strict=True)
        if targets:
            return Match(guide, targets)
    return None
