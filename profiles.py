"""Platform profiles: how video gets in and what the controller buttons mean.

Both profiles use only the screen and a virtual Xbox controller - no game files,
memory reading or injection - so a legit PC release works the same way as the console.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from capture import DEFAULT_WINDOW_TITLES


@dataclass(frozen=True)
class Profile:
    key: str
    name: str
    window_titles: tuple[str, ...]
    button_legend: str  # explained to Claude so it can read on-screen prompts
    open_map: str  # button that opens the full map
    autodrive_combo: str  # button sequence that starts the game's autodrive to the waypoint
    pad_type: str  # default virtual pad: "ds4" (Sony's Remote Play app needs it) or "xbox"; user can override
    note: str


PROFILES: dict[str, Profile] = {
    "playstation": Profile(
        key="playstation",
        name="PlayStation (capture card + Remote Play)",
        window_titles=DEFAULT_WINDOW_TITLES,
        button_legend=("Virtual controller relayed to the console through a Remote Play app. Action buttons use Xbox names: A=Cross, B=Circle, X=Square, "
                       "Y=Triangle, LB=L1, RB=R1, LT=L2, RT=R2, BACK=Touchpad, START=Options. On-screen "
                       "prompts show PlayStation symbols - translate them with this table."),
        open_map="BACK",
        autodrive_combo="DPAD_DOWN:1.2, START, B:1.2",
        # Sony's Remote Play app (Windows) only takes PlayStation pads; chiaki-ng (Linux) takes any SDL pad.
        pad_type="ds4" if sys.platform == "win32" else "xbox",
        note=("Video from the capture card (or a viewer window); input: virtual DualShock 4 -> PS Remote Play."
              if sys.platform == "win32" else
              "Video from the capture card (or the chiaki-ng window); input: virtual Xbox pad -> chiaki-ng."),
    ),
    "pc": Profile(
        key="pc",
        name="PC (native game window)",
        window_titles=("Grand Theft Auto VI", "GTA VI", "GTA6"),
        button_legend=("Native virtual Xbox controller: A, B, X, Y, LB, RB, LT, RT, BACK=View, START=Menu. "
                       "On-screen prompts show Xbox symbols."),
        open_map="BACK",
        autodrive_combo="DPAD_DOWN:1.2, START, B:1.2",
        pad_type="xbox",
        note="Video from the game window (it may be behind other windows); the game sees a normal Xbox pad.",
    ),
}
DEFAULT_PROFILE = "playstation"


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
