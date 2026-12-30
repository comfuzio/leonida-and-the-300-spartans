"""The agent's part that acts on the quick reflexes (reflexes.py): one short move, then the planner. agent.py puts the parts
together."""

from __future__ import annotations

import time

import numpy as np

from criminal_profile import Book
from vision_gps import RouteAhead

BACK_S, BACK_MOST_S = 1.0, 60.0  # after "Wasted": the minimap has to be there for so long; the longest wait for it


class ReflexPart:
    def _watch_reflexes(self, frame: np.ndarray, fresh: bool) -> bool:
        """Every round while Leonida has the controller -> True: nothing may be planned now. ``fresh``: a new picture; the
        same one twice proves nothing."""
        if self.pad.dry_run or self.danger.held:
            self._fell = False
            return False
        now = time.monotonic()
        if self._fell:
            self._fell = False
            self._thrown_off(now)
        if fresh and self.cfg.reflex_get_up and not self._driving():
            button = self.get_up.see(frame, now)
            if button:
                self._let_go()
                self.pad.tap(button, 0.1)
                self.cb.log(f"The character lies on the ground: pressed {button} once to get up.")
                self._foot_event = "the character lay on the ground and the button to get up was pressed once - look again"
        if fresh and self.cfg.reflex_over and self.goal is None and self.over.see(frame, now):  # goals without AI have guard.py
            self._let_go()
            self._ahead, self._route_since = RouteAhead(), None  # the route belongs to the life before
            self.decision = None
            self._lost_t, self._back_t = now, None
            self.cb.log("\"Wasted\" or \"Busted\": everything let go, the route forgotten. No save is loaded.")
        return self._after_over(now)

    def _count_popups(self, frame: np.ndarray, now: float) -> None:
        """The criminal profile's pop-ups, also while the player plays: only counted, nothing is pressed."""
        icon = self._popups.see(frame, now)
        if icon:
            book = Book.load()
            book.saw(icon)
            book.save()
            self.cb.log(f"Criminal profile: \"{icon}\" was shown (counted {book.seen[icon]} times).")

    def _after_over(self, now: float) -> bool:
        """Wait until the game is back, then ask."""
        if self._lost_t is None:
            return False
        self._back_t = (now if self._back_t is None else self._back_t) if self.gps.shown else None
        if (self._back_t is None or now - self._back_t < BACK_S) and now - self._lost_t < BACK_MOST_S:
            return True
        self._lost_t = None
        self._foot_event = ("the character died or was arrested: they are somewhere else now, on foot, and the old route is worth "
                            "nothing. Look where they are and begin anew; do not load a save")
        return False

    def _see_rider(self, boxes: list) -> None:
        """What the car recognition saw in the last picture (agent_moves.py)."""
        if not (self.cfg.reflex_thrown and self._driving()):
            self.thrown.reset()
        elif self._look_frame_t != self._rider_t:
            self._rider_t = self._look_frame_t
            self._fell = self.thrown.see(boxes, self._look_t) or self._fell

    def _thrown_off(self, now: float) -> None:
        self._let_go()
        self.cb.log("Thrown off the bike: gas and steering let go.")
        self._foot_event = "the character was thrown off the bike and lies or stands beside it, on foot - look again"
        if self._rules is not None and not self._rules.done:
            self._rules.end("the character was thrown off the bike", now)

    def _driving(self) -> bool:
        return self.autodriving or self.action in ("follow_gps", "autodrive", "unstuck_reverse")

    def _let_go(self) -> None:
        """Of everything, also of the plan for the moment before."""
        self._cancel_macro()
        self.pad.release_all()
        self._pending = None
        self.autodriving = False
        self._unstuck_until = 0.0
        self.action, self._action_until = "wait", 0.0
        self.steer.reset()
        self.turn_round.reset()
        self._warm_up_stuck()
