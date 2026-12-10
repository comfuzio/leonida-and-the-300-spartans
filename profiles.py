"""Independent platform and game profiles.

Platform profiles describe how Leonida receives video and presents controller buttons (console via
Remote Play and a capture card/viewer, or a native PC game window). Game profiles describe what is
specific to the game: its window title, map button, autodrive sequence and what Claude should know
about its HUD. Keeping them apart means a second game only needs a new GameProfile.

Both platforms use only the screen and a virtual controller - no game files, memory reading or
injection - so a legit PC release works the same way as the console.
(Design from comfuzio/leonida-and-the-300-spartans#4, rebuilt on the multi-OS code.)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from capture import DEFAULT_WINDOW_TITLES


@dataclass(frozen=True)
class PlatformProfile:
    key: str
    name: str
    viewer_window_titles: tuple[str, ...]  # windows that show the console's picture (empty: capture the game)
    captures_game_window: bool  # True: the game's own window is the video source
    button_legend: str  # explained to the AI so it can read on-screen prompts
    pad_type: str  # default virtual pad: "ds4" or "xbox"; the user can override it
    note: str


@dataclass(frozen=True)
class GameProfile:
    key: str
    name: str
    window_titles: tuple[str, ...]  # native game window matches (PC platform)
    open_map: str  # button that opens the full map
    autodrive_combo: str  # button sequence that starts the game's autodrive to the waypoint
    prompt_context: str  # what the AI should know about this game's HUD
    guide_name: str = ""  # how guide sites name the game ("GTA VI"); defaults to ``name``

    @property
    def search_name(self) -> str:
        return self.guide_name or self.name


_WIN = sys.platform == "win32"

PLATFORM_PROFILES: dict[str, PlatformProfile] = {
    "playstation": PlatformProfile(
        key="playstation",
        name="PlayStation (capture card + Remote Play)",
        viewer_window_titles=DEFAULT_WINDOW_TITLES,  # per OS: Elgato/PS Remote Play, or chiaki-ng on Linux
        captures_game_window=False,
        button_legend=("Video comes from a capture card or a viewer window. The virtual controller is relayed to "
                       "the console through a Remote Play app. Action buttons use Xbox names: A=Cross, B=Circle, "
                       "X=Square, Y=Triangle, LB=L1, RB=R1, LT=L2, RT=R2, BACK=Touchpad, START=Options. On-screen "
                       "prompts show PlayStation symbols - translate them with this table."),
        # Sony's Remote Play app (Windows) only takes PlayStation pads; chiaki-ng (Linux) takes any SDL pad.
        pad_type="ds4" if _WIN else "xbox",
        note=("Video from the capture card (or a viewer window); input: virtual DualShock 4 -> PS Remote Play."
              if _WIN else
              "Video from the capture card (or the chiaki-ng window); input: virtual Xbox pad -> chiaki-ng."),
    ),
    "pc": PlatformProfile(
        key="pc",
        name="PC (native game window)",
        viewer_window_titles=(),
        captures_game_window=True,
        button_legend=("Video comes from the native game window. Native virtual Xbox controller: A, B, X, Y, LB, "
                       "RB, LT, RT, BACK=View, START=Menu. On-screen prompts show Xbox symbols."),
        pad_type="xbox",
        note="Video from the selected game's window; the game sees a normal Xbox pad.",
    ),
}

GAME_PROFILES: dict[str, GameProfile] = {
    "gta_vi": GameProfile(
        key="gta_vi",
        name="Grand Theft Auto VI",
        guide_name="GTA VI",
        window_titles=("Grand Theft Auto VI", "GTA VI", "GTA6"),
        open_map="BACK",
        autodrive_combo="DPAD_DOWN:1.2, START, B:1.2",
        prompt_context=("Leonida's route and compass tracking are calibrated for this game's HUD: the minimap with "
                        "the GPS route line is at the bottom-left, and the waypoint pin sits on the compass bar at "
                        "the top. The game has a built-in autodrive to the map waypoint."),
    ),
}

DEFAULT_PLATFORM = "playstation"
DEFAULT_GAME = "gta_vi"


def platform_profile(key: str | None) -> PlatformProfile:
    return PLATFORM_PROFILES.get(key or "", PLATFORM_PROFILES[DEFAULT_PLATFORM])


def game_profile(key: str | None) -> GameProfile:
    return GAME_PROFILES.get(key or "", GAME_PROFILES[DEFAULT_GAME])


def window_titles_for(platform_key: str | None, game_key: str | None) -> tuple[str, ...]:
    """Default window-title matches for a platform/game pair: the game's own window on PC, the
    viewer/Remote Play windows (independent of the game) on console."""
    platform = platform_profile(platform_key)
    return game_profile(game_key).window_titles if platform.captures_game_window else platform.viewer_window_titles


def parse_combo(text: str) -> list[tuple[str, float]]:
    """'DPAD_DOWN:1.2, START, B:1.2' -> [('DPAD_DOWN', 1.2), ('START', 0.15), ('B', 1.2)]."""
    from controller import BUTTONS

    steps: list[tuple[str, float]] = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, hold = part.partition(":")
        name = name.strip().upper()
        if name not in BUTTONS:
            raise ValueError(f"Unknown button '{name}' (use: {', '.join(sorted(BUTTONS))})")
        try:
            secs = float(hold) if hold.strip() else 0.15
        except ValueError:
            raise ValueError(f"Bad hold time in '{part}'") from None
        steps.append((name, max(0.05, min(5.0, secs))))
    if not steps:
        raise ValueError("Empty button sequence")
    return steps
