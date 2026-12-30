"""The agent's settings, its limits, and what several of its parts use."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from capture import MAX_FPS
from couple import ACTIONS as COUPLE_ACTIONS
from vision_gps import CompassConfig, MinimapConfig
from workout import ACTIONS as WORKOUT_ACTIONS

MEMORY = "own memory"  # ``served_by`` of a step repeated from the learned ones
ONE_SHOT = {"interact", "open_map"}
NEUTRAL = ONE_SHOT | {"wait", "complete", "autodrive", "wheelie", "scan", *COUPLE_ACTIONS, *WORKOUT_ACTIONS}
LOOK_DEAD = 0.4  # GTA VI barely turns the camera below this (measured: 0.4 for 0.4 s moves the view by 7 px)


def look_stick(v: float) -> float:
    """Camera stick for a wanted turn of -1..1, so that small turns are visible too."""
    return 0.0 if abs(v) < 0.05 else math.copysign(LOOK_DEAD + (1 - LOOK_DEAD) * min(1.0, abs(v)), v)


AIMED = {"map_cursor", "look", "interact", "talk", "open_map", "reps"}  # judged by their result on the next picture
LONG_PRESS = 1.2  # an interact of at least this many seconds holds the button instead of tapping it
# Talking: L2 opens a small list of what to say or do, the button is pressed once the list is there.
TALK_PRESS, TALK_S = 1.0, 2.2
# One gym repetition: triggers down, then up. Faster ones stop counting once the character gets tired.
# Letting go at once is fine with GTA VI's assist setting; without it the weight must be lowered gradually.
REP_DOWN, REP_UP = 1.8, 1.4
MOVING = {"follow_gps", "sprint", "walk", "approach"}  # actions that push the character forward


@dataclass
class AgentConfig:
    objective: str = ""
    window_titles: tuple[str, ...] = ()
    source: str = "window"  # "window" or "card:<device name>"
    game_window: bool = False  # the window is a PC game itself, not a viewer of a console
    open_map_button: str = "BACK"
    autodrive_combo: tuple[tuple[str, float], ...] = (("DPAD_DOWN", 0.7), ("+START", 0.15), ("B", 1.5))
    combo_gap_s: float = 0.6  # pause between buttons of a sequence
    video_crop: tuple[float, float, float, float] | None = None  # None = auto-detect
    fps: float = 24.0  # rounds per second while no new picture comes, and where nothing tells of one
    max_fps: float = MAX_FPS  # pictures per second at most
    planner_interval_s: float = 6.0  # 4-8 s recommended
    min_planner_gap_s: float = 1.5  # floor for event-triggered calls
    # After a press or a push, wait this long before taking the next picture: the stream is late and
    # menus animate, so an earlier picture still shows the screen from before the action.
    settle_s: float = 0.8
    jpeg_quality: int = 75
    auto_unstuck: bool = True
    lost_route_s: float = 1.5  # route gone this long while following -> ask planner (arrived?)
    minimap: MinimapConfig = field(default_factory=MinimapConfig)
    compass: CompassConfig = field(default_factory=CompassConfig)
    stick_dead_zone: float = 0.15  # how much of the left stick's travel the game ignores in a vehicle
    game: str = ""  # guide name of the game ("GTA VI"): which place list fits
    # Fewer AI calls: the interval call is skipped while the route is followed without trouble, a first
    # "stuck" is only answered with a reverse, and an unchanged screen is not asked about again and again.
    save_calls: bool = True
    cruise_check_s: float = 30.0  # even then, look at least this often
    max_cost: float = 0.0  # pause when the run has cost this much, in the AI provider's currency; 0 = no limit
    cab_limit: int = 50  # the most a RydeMe cab may cost, in dollars of the game; 0 = book none (cab.py)
    cab_alone: bool = False  # goals without AI also take one when nobody asked for it, if it is too far to walk
    save_slot: str = ""  # the save that goals without AI may overwrite, by its name in the game's list; "" = none (savegame.py)
    save_after: bool = False  # ... also after arriving somewhere
    still_s: float = 120.0  # goals without AI: stop when nothing changes on the screen for so long; 0 = never (guard.py)
    # Quick reactions without the AI (reflexes.py). The last two are off until real pictures have shown that they are recognised.
    reflex_thrown: bool = True
    reflex_get_up: bool = False
    reflex_over: bool = False
    count_profile: bool = False  # count the criminal profile's pop-ups (profile_popups.py); presses nothing, off until checked as well
    pictures_mb: int = 200  # for the pictures of the morning reports (night.py); 0 = no pictures
    repeat_learned: bool = True  # use and add to what Leonida learned; the player's own notes always count
    platform: str = ""  # menus look different per platform: learned steps are kept apart
    autodrive_available: bool = True  # False for games that cannot drive themselves (GTA V, Cyberpunk 2077)
    autodrive_faster: int = 0  # R2 presses once the game drives: a faster autodrive
    autodrive_bars: bool = False  # the game's autodrive shows black bars: every step of it can be checked
    struggle_button: str = ""  # breaks free when somebody grabs the character; "" = not known for this game
    run_button: str = "A"  # how to run on foot: tapped all the time, or "L3" (clicked once or twice)
    wheelie: bool = False  # Leonida knows how to ride on the back wheel in this game (wheelie.py)
    scan: bool = False  # ... and how to scan a place with the phone (scan.py)
    couple: bool = False  # ... and the partner menu, kisses and holding hands (couple.py)
    workout: bool = False  # ... and to lift until the game's counter is full (workout.py)
    stream_delay_s: float = 0.0  # from the game to this PC and back: steer and brake for where the vehicle is then
    keep_distance: bool = False  # brake for vehicles and people in front (traffic.py)
    autodrive_long: bool = True  # hand long trips to the game's autodrive without asking the AI


@dataclass
class Callbacks:
    frame: Callable[[np.ndarray], None] = lambda f: None
    watched: Callable[[], bool] = lambda: True  # False: nobody can see the window, so no pictures are drawn
    log: Callable[[str], None] = lambda s: None
    stats: Callable[[dict], None] = lambda d: None
    stopped: Callable[[], None] = lambda: None
    queue_changed: Callable[[], None] = lambda: None


USUAL_S, UNUSUAL_S = 2.0, 60.0  # between two goals of a list: so long the game has to be there as usual; the wait for that
TROUBLE_S = 120.0  # so long after police, a fight, "Wasted" or "Busted" nothing is saved
OFFER_S = 1.5  # after L2 is let go, the picture may still show the partner's Square sign
BLACK_S = 1.5  # black for longer than a cut or a door: nothing can be seen, so nothing is pressed
FROZEN_S = 2.0  # driving or walking, and not one new picture: the capture hangs
BUSY_FROZEN_S = 1.0  # the same during a wheelie, a scan, a workout or something with the partner
PROMPT_OLD_S = 0.5  # a prompt that was seen longer ago may be gone
STALE_S = 5.0  # no picture for this long: an answer about the last one is out of date
FAIL_WAIT_S = 60.0  # the longest pause after AI calls that failed one after the other
SHOW_S = 1 / 15  # the window gets a picture and the numbers this often
NOT_HERE_CONFIRMATIONS = 2
# Map moves in a row (opening it, pushing the cursor) without pressing anything or leaving the map.
MAP_WARN = 6  # tell the AI to settle for a place
MAP_LIMIT, MAP_LIMIT_KNOWN = 12, 24  # then give up on the target; more when it is known where it is

_PROVIDER_LABELS = {"claude": "Claude", "openai": "OpenAI", "gemini": "Gemini", "hetzner": "Hetzner",
                    "ollama": "Ollama", "lmstudio": "LM Studio", "custom": "AI"}


def provider_label(brain) -> str:
    """Log label for whoever answers: [Claude], [OpenAI], [Ollama]... (idea from PR #7)."""
    return _PROVIDER_LABELS.get(getattr(brain, "provider", "claude"), "AI")  # consecutive "not_here" reports before a target is given up
