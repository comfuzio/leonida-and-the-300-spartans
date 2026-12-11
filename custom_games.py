"""Your own game profiles: made in the app, saved as small JSON files, shareable.

A game profile file (``*.leonida-game.json``) holds what Leonida needs for a game: window titles,
map button, autodrive sequence, notes for the AI and the HUD calibration (minimap box, player
arrow, route colours). Export one to share it; import someone else's to add their game without
any code change.

Imported files come from other people, so every field is checked and capped: unknown fields are
dropped, numbers are clamped, buttons must exist, file names are derived from a safe key, and a
file can never replace a built-in game.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from calibration import MAX_CUSTOM_COLORS, HudOverrides
from paths import DATA_DIR
from profiles import GAME_PROFILES, PLATFORM_PROFILES, GameProfile
from vision_gps import ROUTE_COLORS

GAMES_DIR = DATA_DIR / "games"
FORMAT = "leonida-game"
FORMAT_VERSION = 1
SUFFIX = ".leonida-game.json"
MAX_FILE_BYTES = 64 * 1024
MAX_NOTES = 800  # notes for the AI end up in its instructions: keep them short
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class ProfileError(ValueError):
    """A game profile file that cannot be used, with a message for the user."""


# ------------------------------------------------------------------ helpers
def make_key(name: str) -> str:
    """'Mafia: Definitive Edition' -> 'mafia_definitive_edition' (safe as a file name)."""
    key = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:40].strip("_")
    return key or "game"


def unique_key(key: str, taken) -> str:
    """``key`` or ``key_2``, ``key_3``... so it clashes with nothing in ``taken``."""
    if key not in taken:
        return key
    return next(f"{key}_{i}" for i in range(2, 1000) if f"{key}_{i}" not in taken)


def _text(v, limit: int, field: str, required: bool = False) -> str:
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise ProfileError(f"'{field}' must be text")
    v = _CTRL.sub("", v).strip()
    if required and not v:
        raise ProfileError(f"'{field}' is empty")
    if len(v) > limit:
        raise ProfileError(f"'{field}' is longer than {limit} characters")
    return v


def _frac(v, field: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProfileError(f"'{field}' must be numbers between 0 and 1")
    return round(max(0.0, min(1.0, float(v))), 4)


def _box(v) -> tuple[float, float, float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ProfileError("'minimap_roi' must be 4 numbers: x0, y0, x1, y1")
    x0, y0, x1, y1 = (_frac(n, "minimap_roi") for n in v)
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        raise ProfileError("'minimap_roi' is empty or reversed")
    return x0, y0, x1, y1


def _hsv(v) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    try:
        lo, hi = v
        lo = tuple(int(n) for n in lo)
        hi = tuple(int(n) for n in hi)
    except (TypeError, ValueError):
        raise ProfileError("a colour range must be [[h, s, v], [h, s, v]]") from None
    if len(lo) != 3 or len(hi) != 3:
        raise ProfileError("a colour range must be [[h, s, v], [h, s, v]]")
    caps = (179, 255, 255)
    lo = tuple(max(0, min(c, n)) for c, n in zip(caps, lo))
    hi = tuple(max(0, min(c, n)) for c, n in zip(caps, hi))
    if any(a > b for a, b in zip(lo, hi)):
        raise ProfileError("a colour range has its low end above its high end")
    return lo, hi  # type: ignore[return-value]


def _extra_colors(v) -> tuple:
    if v is None:
        return ()
    if not isinstance(v, list):
        raise ProfileError("'extra_colors' must be a list")
    out, names = [], set(ROUTE_COLORS)
    for item in v[:MAX_CUSTOM_COLORS]:
        if not isinstance(item, dict):
            raise ProfileError("each extra colour must be an object")
        name = _text(item.get("name"), 30, "extra colour name", required=True).replace("~", "-")
        name = unique_key(name, names)
        names.add(name)
        ranges = item.get("ranges")
        if not isinstance(ranges, list) or not 1 <= len(ranges) <= 2:
            raise ProfileError(f"colour '{name}' needs one or two ranges")
        rgb = item.get("rgb", (255, 255, 255))
        try:
            rgb = tuple(max(0, min(255, int(n))) for n in rgb)[:3]
        except (TypeError, ValueError):
            rgb = (255, 255, 255)
        out.append((name, tuple(_hsv(r) for r in ranges), rgb if len(rgb) == 3 else (255, 255, 255)))
    return tuple(out)


# ------------------------------------------------------------------ convert
def profile_from_dict(d: dict) -> GameProfile:
    """Checks a profile file's contents and builds the game. Raises ProfileError."""
    from controller import BUTTONS
    from profiles import parse_combo

    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ProfileError("This is not a Leonida game profile")
    version = d.get("version", 1)
    if not isinstance(version, int) or version > FORMAT_VERSION:
        raise ProfileError("This profile was made by a newer Leonida: update Leonida first")
    name = _text(d.get("name"), 80, "name", required=True)
    key = make_key(_text(d.get("key"), 60, "key") or name)
    titles = d.get("window_titles") or []
    if not isinstance(titles, list):
        raise ProfileError("'window_titles' must be a list")
    titles = tuple(t for t in (_text(t, 80, "window title") for t in titles[:8]) if t)
    open_map = _text(d.get("open_map"), 20, "open_map", required=True).upper()
    if open_map not in BUTTONS:
        raise ProfileError(f"Unknown map button '{open_map}'")
    has_autodrive = bool(d.get("has_autodrive", False))
    combo = _text(d.get("autodrive_combo"), 120, "autodrive_combo")
    if has_autodrive or combo:
        try:
            parse_combo(combo)
        except ValueError as exc:
            if has_autodrive:
                raise ProfileError(f"Autodrive sequence: {exc}") from None
            combo = ""
    center = d.get("minimap_center", (0.5, 0.5))
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        raise ProfileError("'minimap_center' must be 2 numbers")
    outer = d.get("minimap_outer", 1.0)
    if isinstance(outer, bool) or not isinstance(outer, (int, float)):
        raise ProfileError("'minimap_outer' must be a number")
    colors = d.get("route_colors") or []
    if not isinstance(colors, list):
        raise ProfileError("'route_colors' must be a list")
    platforms = d.get("platforms") or ["pc"]
    if not isinstance(platforms, list):
        raise ProfileError("'platforms' must be a list")
    platforms = tuple(p for p in PLATFORM_PROFILES if p in platforms) or ("pc",)
    extra = _extra_colors(d.get("extra_colors"))
    route = tuple(c for c in ROUTE_COLORS if c in colors)
    if not route and not extra:
        raise ProfileError("The profile has no route colour")
    return GameProfile(
        key=key, name=name, guide_name=_text(d.get("guide_name"), 80, "guide_name"),
        window_titles=titles, open_map=open_map, autodrive_combo=combo or "DPAD_DOWN:1.2, START, B:1.2",
        prompt_context=_text(d.get("prompt_context"), MAX_NOTES, "prompt_context"),
        minimap_roi=_box(d.get("minimap_roi")),
        minimap_center=(_frac(center[0], "minimap_center"), _frac(center[1], "minimap_center")),
        minimap_outer=round(max(0.3, min(2.0, float(outer))), 3),
        route_colors=route, extra_colors=extra,
        has_compass=bool(d.get("has_compass", False)), has_autodrive=has_autodrive,
        calibrated=bool(d.get("calibrated", False)), platforms=platforms, custom=True)


def profile_to_dict(game: GameProfile, roi=None, hud: HudOverrides | None = None) -> dict:
    """A game as a profile file, with your calibration (``roi``, ``hud``) baked in."""
    roi = tuple(roi or game.minimap_roi)
    hud = hud or HudOverrides()
    own = {e[0]: e for e in game.extra_colors}
    chosen = hud.colors if hud.colors is not None else list(game.color_names)
    extra = [own[n] for n in chosen if n in own] + [(c.name, tuple(c.ranges), tuple(c.rgb)) for c in hud.custom]
    center = hud.center if hud.center is not None else game.minimap_center
    return {
        "format": FORMAT, "version": FORMAT_VERSION,
        "key": game.key, "name": game.name, "guide_name": game.guide_name,
        "window_titles": list(game.window_titles), "platforms": list(game.platforms),
        "open_map": game.open_map, "has_autodrive": game.has_autodrive,
        "autodrive_combo": game.autodrive_combo if game.has_autodrive else "",
        "has_compass": game.has_compass, "prompt_context": game.prompt_context,
        "minimap_roi": [round(v, 4) for v in roi], "minimap_center": [round(v, 4) for v in center],
        "minimap_outer": hud.outer if hud.outer is not None else game.minimap_outer,
        "route_colors": [c for c in chosen if c in ROUTE_COLORS],
        "extra_colors": [{"name": n, "ranges": [[list(lo), list(hi)] for lo, hi in rs], "rgb": list(rgb)}
                         for n, rs, rgb in extra],
        "calibrated": game.calibrated or not hud.empty or roi != tuple(game.minimap_roi),
    }


# ------------------------------------------------------------------ files
def read_file(path: Path) -> GameProfile:
    path = Path(path)
    try:
        too_big = path.stat().st_size > MAX_FILE_BYTES
    except OSError as exc:
        raise ProfileError(f"Cannot read the file: {exc}") from None
    if too_big:
        raise ProfileError("The file is too large to be a game profile")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ProfileError(f"Cannot read the file: {exc}") from None
    except ValueError:
        raise ProfileError("The file is not valid JSON") from None
    return profile_from_dict(data)


def import_key(game: GameProfile) -> GameProfile:
    """An imported game never replaces a built-in one: give it its own key if needed."""
    if game.key in GAME_PROFILES:
        return replace(game, key=unique_key(f"{game.key}_custom", GAME_PROFILES))
    return game


def write_file(path: Path, game: GameProfile, roi=None, hud: HudOverrides | None = None) -> Path:
    path = Path(path)
    path.write_text(json.dumps(profile_to_dict(game, roi, hud), indent=2), encoding="utf-8")
    return path


def game_path(key: str, folder: Path | None = None) -> Path:
    return Path(folder or GAMES_DIR) / f"{make_key(key)}{SUFFIX}"


def save_game(game: GameProfile, folder: Path | None = None) -> Path:
    if game.key in GAME_PROFILES:
        raise ProfileError("Built-in games cannot be replaced")
    folder = Path(folder or GAMES_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    return write_file(game_path(game.key, folder), replace(game, custom=True))


def delete_game(key: str, folder: Path | None = None) -> bool:
    path = game_path(key, folder)
    if path.exists():
        path.unlink()
        return True
    return False


def load_games(folder: Path | None = None) -> tuple[dict[str, GameProfile], list[str]]:
    """Every saved game, and a message for each file that could not be used."""
    folder = Path(folder or GAMES_DIR)
    games: dict[str, GameProfile] = {}
    problems: list[str] = []
    if not folder.is_dir():
        return games, problems
    for path in sorted(folder.glob(f"*{SUFFIX}")):
        try:
            # the file name is the key, so save/delete always find the same file
            game = replace(read_file(path), key=make_key(path.name[: -len(SUFFIX)]))
            game = import_key(game)
        except ProfileError as exc:
            problems.append(f"{path.name}: {exc}")
            continue
        games[game.key] = game
    return games, problems
