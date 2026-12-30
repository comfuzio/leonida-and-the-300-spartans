"""The agent's part that stops everything and pauses the game when something goes wrong during a goal without AI (guard.py).
agent.py puts the parts together."""

from __future__ import annotations

import time

import numpy as np

from guard import Park


class GuardPart:
    def _watch_over(self, frame: np.ndarray | None, blind: str | None, now: float) -> None:
        """Every round of a goal without AI."""
        if self.goal is None or self._park is not None or self._paused.is_set():
            self.guard.reset()
            return
        if self.pad.dry_run:
            return
        why = self.guard.update(frame, now, self.danger.after_them(now), blind, self._no_pad)
        if why:
            self._stop_safely(why, lost=frame is None or blind is not None or self._no_pad)

    def _stop_safely(self, why: str, park: bool = True, lost: bool = False) -> None:
        """Let go of everything, write down why, and pause the game when that is possible."""
        now = time.monotonic()
        self._cancel_macro()
        self.pad.release_all()
        self.guard.reset()
        self.autodriving = False
        self.action, self._action_until = "wait", 0.0
        self._ended, self._stopping = None, False
        self._told.clear()
        over = self._rules is None or self._rules.done
        if self.goals is None:
            self.cb.log(f"STOPPED: {self.goal.text}: {why}. Resume tries it again.")
        else:
            if self._between is not None:  # the goal itself was over already
                self.goals.result(*self._between, **self._for_report())
            elif not over:
                self._keep_picture(False)
                self.goals.result(False, why, stop=True, **self._for_report())
            if not self.goals.finished:
                self.goals.halt(why)
            self._between = None
            self._write_report()
            self.cb.log(f"STOPPED: the list of goals: {why}.")
            self.cb.queue_changed()
        if self.recorder is not None and not self.pad.dry_run and not over:
            self.recorder.add("not_found", self.goal.text, why)
        if self._rules is not None:
            self._rules.done, self._rules.ok, self._rules.why = True, False, why  # Resume begins anew
        if not park or self.pad.dry_run:
            self.set_paused(True)
            return
        self.cb.log("Pausing the game as soon as the picture shows that it can be paused.")
        self._park = Park(now, lost)

    def _park_on(self, frame: np.ndarray | None, fresh: bool, able: bool) -> None:
        park = self._park
        if park is None:
            return
        if park.update(frame, time.monotonic(), fresh, frame is not None and self.gps.shown, able):
            self.pad.tap("START", 0.1)
        if park.done:
            self._park = None
            self.cb.log(("" if park.ok else "WARNING: ") + park.why[0].upper() + park.why[1:] + ".")
            self.set_paused(True)
