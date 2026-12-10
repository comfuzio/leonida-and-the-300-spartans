"""Independent platform and game profiles.

Platform profiles describe how Leonida receives video and presents controller
buttons. Game profiles describe game-specific window matching and controls. This
keeps console/PC transport choices independent from the game being played.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformProfile:
    key: str
    name: str
    viewer_window_titles: tuple[str, ...]
    captures_game_window: bool
    button_legend: str
    pad_type: str  # "ds4" or "xbox"
    note: str


@dataclass(frozen=True)
class GameProfile:
    key: str
    name: str
    window_titles: tuple[str, ...]
    open_map: str
    autodrive_combo: str
    prompt_context: str


PLATFORM_PROFILES: dict[str, PlatformProfile] = {
    "playstation": PlatformProfile(
        key="playstation",
        name="PlayStation (capture card + Remote Play)",
        viewer_window_titles=("Elgato Studio", "4K Capture Utility", "PS Remote Play", "Asobi"),
        captures_game_window=False,
        button_legend=(
            "Video comes from a viewer or capture card. The virtual controller is relayed to the console "
            "through a Remote Play app. Action buttons use Xbox names: A=Cross, B=Circle, X=Square, "
            "Y=Triangle, LB=L1, RB=R1, LT=L2, RT=R2, BACK=Touchpad, START=Options. On-screen prompts "
            "show PlayStation symbols; translate them with this table."
        ),
        pad_type="ds4",
        note="Video from a viewer window or capture card; input: virtual DualShock 4 through Remote Play.",
    ),
    "pc": PlatformProfile(
        key="pc",
        name="PC (native game window)",
        viewer_window_titles=(),
        captures_game_window=True,
        button_legend=(
            "Video comes from the native game window. The virtual Xbox controller uses A, B, X, Y, "
            "LB, RB, LT, RT, BACK=View and START=Menu. On-screen prompts show Xbox symbols."
        ),
        pad_type="xbox",
        note="Video from the selected game's window; the game sees a normal Xbox controller.",
    ),
}


GAME_PROFILES: dict[str, GameProfile] = {
    "gta_vi": GameProfile(
        key="gta_vi",
        name="Grand Theft Auto VI",
        window_titles=("Grand Theft Auto VI", "GTA VI", "GTA6"),
        open_map="BACK",
        autodrive_combo="DPAD_DOWN:1.2, START, B:1.2",
        prompt_context=(
            "Use the GTA VI profile. It is configured for the game's minimap route, compass waypoint "
            "and built-in autodrive controls."
        ),
    ),
}

DEFAULT_PLATFORM = "playstation"
DEFAULT_GAME = "gta_vi"


def window_titles_for(platform_key: str, game_key: str) -> tuple[str, ...]:
    """Return the default window-title matches for this platform/game pair."""
    platform = PLATFORM_PROFILES.get(platform_key, PLATFORM_PROFILES[DEFAULT_PLATFORM])
    game = GAME_PROFILES.get(game_key, GAME_PROFILES[DEFAULT_GAME])
    return game.window_titles if platform.captures_game_window else platform.viewer_window_titles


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
