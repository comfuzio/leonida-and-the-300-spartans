"""The game's own autodrive: the button presses that start it, and what the picture says about it.

Learned by hand in GTA VI on a PS5 (December 2026). With a destination set and the vehicle already
moving: hold D-pad down, tap Options while holding it (the cinematic camera comes up, with black bars
at the top and bottom and the prompt "Enable Auto Drive"), let go, then hold Circle with the gas still
on. On a standing vehicle nothing happens. While the game drives, the prompt disappears after a few
seconds; when it has arrived it comes back, and the cinematic camera stays until D-pad down is held.
"""

from __future__ import annotations

import cv2
import numpy as np

GTA_VI_COMBO = "DPAD_DOWN:0.7+START, B:1.5"
OLD_COMBO = "DPAD_DOWN:1.2, START, B:1.2"  # shipped up to 0.6.2-beta.8; never started it
LEAVE_COMBO = (("DPAD_DOWN", 1.0),)  # back to the normal camera

ROLL_GAS = 0.45  # keeps the vehicle moving while the buttons are pressed
CHORD_TAIL_S = 0.25  # the first button is held this much longer than the ones tapped with it
CAMERA_WAIT_S = 1.5  # for the black bars, before the next button
WANT_S = 25.0  # to get the vehicle rolling when the AI asked for autodrive
ROUTE_S = 8.0  # route followed without a break before a long trip is handed to the game
PROMPT_S = 3.0  # prompt on screen this long = the game is not driving ...
SETTLE_S = 10.0  # ... but it is also shown for a few seconds after the start
GONE_S = 1.5  # bars away this long = the normal camera is back
# Bars away this long while the game drives: it has let go of the vehicle, which rolls on, perhaps in a bend.
BRAKE_AFTER_S = 0.25
HANDBRAKE = "RB"
SLOW = 6.0  # MapSpeed below this: no foot brake. It would reverse, even with the handbrake on (tried in the game)
BRAKE_S = 4.0
STILL_S = 60.0  # nothing moves in the picture: more than a red light
CHECK_S = 300.0  # the AI looks at least this often while the game drives
RETRY_S = 30.0
MAX_FAILS = 2


def press_plan(steps, gap: float) -> list[tuple[str, str, float]]:
    """[(button, hold), ...] -> [("hold" | "release", button, pause after it), ...]. A button written with a
    "+" in front is pressed while the one before it stays down."""
    plan: list[tuple[str, str, float]] = []
    i, steps = 0, list(steps)
    while i < len(steps):
        first, hold = steps[i]
        first = first.lstrip("+")
        plan.append(("hold", first, hold))
        i += 1
        together = False
        while i < len(steps) and steps[i][0].startswith("+"):
            name, hold = steps[i]
            plan += [("hold", name[1:], hold), ("release", name[1:], CHORD_TAIL_S)]
            together, i = True, i + 1
        plan.append(("release", first, gap if i < len(steps) else 0.0))
    return plan


def combo_text(steps) -> str:
    return ", ".join(f"{b}:{h:g}" for b, h in steps).replace(", +", "+")


def _part(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    h, w = gray.shape[:2]
    return gray[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def _grey_bars(top: np.ndarray, low: np.ndarray, frame: np.ndarray) -> bool:
    """Black bars in a washed-out picture (HDR shown without being converted) are grey. They are still the same
    even grey, and nothing in the picture is darker: no sky and road look like that. ``top``, ``low``: grey levels."""
    dark, light = np.percentile(np.concatenate([top[::2, ::3].ravel(), low[::2, ::3].ravel()]), (1, 99))
    if light - dark > 12:
        return False
    fh = frame.shape[0]
    middle = cv2.cvtColor(frame[int(0.1 * fh):int(0.9 * fh):8, ::8].copy(), cv2.COLOR_BGR2GRAY)
    return float(np.percentile(middle, 1)) >= dark - 3


def cinematic(frame: np.ndarray) -> bool:
    """Are the cinematic camera's black bars on screen? Recorded: 0-1 with bars, 46 and more without. The
    lower one is read between the minimap and the prompt, which can both be drawn over it."""
    fh = frame.shape[0]
    top = _part(cv2.cvtColor(frame[:int(0.05 * fh)], cv2.COLOR_BGR2GRAY), 0.03, 0.24, 0.97, 0.9)
    low = _part(cv2.cvtColor(frame[int(0.95 * fh):], cv2.COLOR_BGR2GRAY), 0.3, 0.16, 0.7, 0.76)
    light = np.percentile(top, 99)
    if light <= 72:
        light = max(light, np.percentile(low, 99))
    if light > 72 or light > 24 and not _grey_bars(top, low, frame):
        return False
    middle = frame[int(0.1 * fh):int(0.9 * fh):4, ::4]
    return float(middle.std()) > 4.0  # a black loading screen has no bars


def prompt_shown(frame: np.ndarray) -> bool:
    """Is something written in the right part of the lower bar (Enable / Disable Auto Drive)? Only means
    something while ``cinematic``. Recorded: 0.15 of the pixels with the prompt, 0.00 without; the language
    does not matter."""
    fh, fw = frame.shape[:2]
    box = cv2.cvtColor(frame[int(0.945 * fh):int(0.98 * fh), int(0.82 * fw):int(0.995 * fw)], cv2.COLOR_BGR2GRAY)
    return float((box > 150).mean()) > 0.05
