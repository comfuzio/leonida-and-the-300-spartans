"""Watches over Leonida while it works without AI and perhaps nobody is there: when to stop, and how to pause the game.

``Guard`` says why it is time to stop: an arrest, a death, a wanted star, no picture, no controller, or a screen on which
nothing has changed for a long time. ``Park`` then pauses the game. It presses Options once, and only when a live picture
shows the minimap: in a menu, on a black picture or on the screen after a death that button could do something else, such
as closing a menu that is open already. Nothing here ever chooses anything in a menu, so no save is loaded.
"""

from __future__ import annotations

import cv2
import numpy as np

from savegame import KNOWN, Reader, look, over

OVER_EVERY_S, OVER_SURE_S = 0.5, 0.3  # "WASTED" and "BUSTED" are read so often, and twice at least so far apart
PICTURE_S = 8.0  # so long without a picture; cuts and doors are shorter
BLACK_LONG_S = 20.0  # a loading screen may be black for longer
PAD_S = 3.0
STILL_SMALL = 0.01  # share of the picture that may differ although "nothing" changes, such as the clock
NO_LIMIT = 0.0

MAP_S = 0.7  # the minimap has to be there for so long before Options is pressed
CLOSED_S = 1.0  # ... and be gone for so long afterwards
TRY_S, TRIES = 4.0, 2
MENU = (*KNOWN, "SETTINGS", "STATS", "MAP", "BRIEF")
WAIT_S = 90.0  # after a death or an arrest it takes a while until the character is back
WAIT_LOST_S = 15 * 60.0  # the picture or the controller may come back later


def _since(t: float | None, on: bool, now: float) -> float | None:
    return None if not on else now if t is None else t


class Guard:
    def __init__(self, still_s: float = 120.0) -> None:
        self.still_s = still_s  # nothing changes for so long; 0 = do not look
        self.reset()

    def reset(self) -> None:
        """After a pause everything begins anew."""
        self._over_t = self._read_t = float("-inf")
        self._gone_t: float | None = None
        self._black_t: float | None = None
        self._pad_t: float | None = None
        self._small: np.ndarray | None = None
        self._moved_t: float | None = None
        self._small_t = float("-inf")

    def update(self, frame: np.ndarray | None, now: float, wanted: bool = False, blind: str | None = None, no_pad: bool = False) -> str:
        """Every round -> why it has to stop, or "". ``frame``: None when none came."""
        self._gone_t = _since(self._gone_t, frame is None or blind == "still", now)
        self._black_t = _since(self._black_t, blind == "black", now)
        self._pad_t = _since(self._pad_t, no_pad, now)
        if wanted:
            return "the police are after the character"
        if self._gone_t is not None and now - self._gone_t > PICTURE_S:
            return f"no picture came for {PICTURE_S:.0f} seconds"
        if self._black_t is not None and now - self._black_t > BLACK_LONG_S:
            return f"the picture was black for {BLACK_LONG_S:.0f} seconds"
        if self._pad_t is not None and now - self._pad_t > PAD_S:
            return "the virtual controller is gone"
        if frame is None or blind is not None:
            return ""
        if now - self._read_t >= OVER_EVERY_S:
            self._read_t = now
            if over(frame):
                if OVER_SURE_S <= now - self._over_t < 4 * OVER_EVERY_S:
                    return 'the character was arrested or died ("Busted" or "Wasted")'
                self._over_t = now
        return self._still(frame, now)

    def _still(self, frame: np.ndarray, now: float) -> str:
        if self.still_s <= NO_LIMIT or now - self._small_t < 1.0:
            return ""
        self._small_t = now
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._small is None or float((np.abs(small - self._small) > 6).mean()) > STILL_SMALL:
            self._small, self._moved_t = small, now  # compared with the last one that was different, so slow changes count too
        if now - self._moved_t >= self.still_s:
            return f"nothing has changed on the screen for {self.still_s:.0f} seconds"
        return ""


class Park:
    """Pauses the game. ``update`` says whether to press Options now."""

    def __init__(self, now: float, lost: bool = False) -> None:
        self.done, self.ok, self.why = False, False, ""
        self._end = now + (WAIT_LOST_S if lost else WAIT_S)
        self._map_t: float | None = None  # since when the minimap is there
        self._away_t: float | None = None  # ... or not
        self._pressed_t: float | None = None
        self._presses, self._menu, self._look_t, self._read = 0, 0, float("-inf"), Reader()

    def update(self, frame: np.ndarray | None, now: float, fresh: bool, shown: bool, able: bool) -> bool:
        """``shown``: the minimap is there; ``able``: the picture is alive and the controller answers."""
        if self.done:
            return False
        if now >= self._end:
            return self._over(False, "the game could not be paused: " + (
                "the pause menu did not open" if self._presses else "the minimap did not come back, so nothing was pressed"))
        if frame is None or not able:
            self._map_t = self._away_t = None
            return False
        self._map_t = _since(self._map_t, shown, now)
        self._away_t = _since(self._away_t, not shown, now)
        if not shown and now - self._look_t >= 0.4:
            self._look_t = now
            self._menu = self._menu + 1 if look(frame, self._read).has(MENU) else 0
            if self._menu >= 2:
                return self._over(True, "the game is paused")
        if self._pressed_t is not None:
            if self._away_t is not None and now - self._away_t >= CLOSED_S and now - self._pressed_t >= CLOSED_S + 1.0:
                return self._over(True, "Options was pressed and the minimap is gone, so the game should be paused")
            if now - self._pressed_t < TRY_S:
                return False
        if self._map_t is None or now - self._map_t < MAP_S or not fresh:
            return False
        if self._presses >= TRIES:
            return self._over(False, "the game could not be paused: the pause menu did not open")
        self._presses += 1
        self._pressed_t = now
        return True

    def _over(self, ok: bool, why: str) -> bool:
        self.done, self.ok, self.why = True, ok, why
        return False
