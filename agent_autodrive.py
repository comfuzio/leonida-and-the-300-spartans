"""Button sequences, and the game's own autodrive. agent.py puts the parts together."""

from __future__ import annotations

import time

import numpy as np

from autodrive import (
    BRAKE_AFTER_S, BRAKE_S, CAMERA_WAIT_S, GONE_S, HANDBRAKE, LEAVE_COMBO, MAX_FAILS, PROMPT_S, RETRY_S, ROLL_GAS,
    ROUTE_S, SETTLE_S, SLOW, STILL_S, WANT_S, cinematic, combo_text, press_plan, prompt_shown,
)
from vision_gps import destination_on_minimap


class AutodrivePart:
    def _press(self, steps, kind: str) -> None:
        """Start a button sequence; the loop runs it. ``kind``: autodrive | leave | switch."""
        self.pad.release_all()
        self._pending = None  # an answer for the moment before would cut the sequence in half
        self._macro = press_plan(steps, self.cfg.combo_gap_s)
        self._macro_held = []
        self._macro_kind = kind
        self._macro_next_t = time.monotonic()

    def _run_macro(self, reading=None) -> None:
        """Advance the current button sequence: press, wait, release, pause, next."""
        now = time.monotonic()
        if self._macro_kind == "autodrive":  # the vehicle has to keep moving until the game takes over
            on_route = reading is not None and reading.found and not self._bars
            lx = self.steer.update(reading.for_vehicle(), 0.5).steer if on_route else 0.0
            self.pad.set_axes(lx=lx, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=ROLL_GAS)
        else:
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        if now < self._macro_next_t:
            return
        try:
            op, button, wait = self._macro[0]
            if (self._macro_kind == "autodrive" and self._reads_bars and self._cinema and op == "hold"
                    and not self._macro_held and not self._bars):
                # Without the cinematic camera this button does something else: in GTA VI's vehicle menu
                # Circle removes the destination.
                if now - self._macro_next_t > CAMERA_WAIT_S:
                    self._cancel_macro()
                    self.pad.release_all()
                    self._cinema = False
                    self._autodrive_not_started("the cinematic camera did not come up")
                    self.action, self._action_until = "wait", 0.0
                    self._foot_event = ("autodrive did not start: its camera did not come up - a menu may be open "
                                        "now; close it, then drive on with follow_gps")
                return
            self._macro.pop(0)
        except IndexError:  # cancelled from another thread (pause / emergency)
            return
        if op == "hold":
            self.pad.hold(button)
            self._macro_held.append(button)
        else:
            self.pad.release(button)
            if button in self._macro_held:
                self._macro_held.remove(button)
            self._cinema = self._cinema or (self._macro_kind == "autodrive" and self._reads_bars)
        self._macro_next_t = now + wait
        if self._macro:
            return
        kind, self._macro_kind = self._macro_kind, "autodrive"
        self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        if kind == "switch":
            self.cb.log("Character switch sent.")
        elif kind == "autodrive":
            self.autodriving = True
            self._hud_gone_since = self._prompt_since = self._still_since = None
            self._autodrive_sent_t = self._bars_t = now
            self._autodrive_engaged = False
            self.cb.log("Autodrive: sequence sent - the game should be driving now.")

    # ------------------------------------------------------------- autodrive
    @property
    def _reads_bars(self) -> bool:
        """The picture shows how far autodrive is. In a dry run no press reaches the game."""
        return self.cfg.autodrive_bars and not self.pad.dry_run

    def _start_autodrive(self) -> None:
        self._autodrive_want = None
        self._rolling_since = self._route_since = None
        self._leave_tries, self._leave_next_t = 0, 0.0
        self.action = "autodrive"
        self._press(self.cfg.autodrive_combo, "autodrive")
        self.cb.log("Autodrive: sending " + combo_text(self.cfg.autodrive_combo))

    def _autodrive_not_started(self, why: str) -> None:
        now = time.monotonic()
        self.autodriving = False
        self._autodrive_want = None
        self._autodrive_fails += 1
        self._autodrive_next_t = now + RETRY_S
        self._autodrive_failed = self._autodrive_fails >= MAX_FAILS
        self.cb.log(f"Autodrive did not start: {why}. "
                    + ("Leonida drives itself for the rest of this run." if self._autodrive_failed
                       else "Leonida drives on itself and tries again later."))
        self.history.append(f"autodrive: did not start ({why})")
        self.action = "follow_gps"
        self._warm_up_stuck()

    def _autodrive_over(self, event: str) -> None:
        self.autodriving = False
        self._autodrive_next_t = time.monotonic() + RETRY_S / 2
        self._autodrive_event = event
        self.action, self._action_until = "wait", 0.0
        self.cb.log(f"Autodrive: {event}.")

    def _watch_autodrive(self, frame: np.ndarray, reading, compass) -> None:
        """Start the game's autodrive when the vehicle rolls on a long route, and notice when it ends."""
        if not self.cfg.autodrive_available:
            return
        now = time.monotonic()
        self._bars = self._reads_bars and cinematic(frame)
        if self._bars:
            self._bars_t = now
        self._watch_brake(frame, reading, now)
        if self._macro or self._macro_held:
            return
        if self._cinema:
            self._watch_camera(frame, now)
        elif not self.autodriving:
            self._consider_autodrive(frame, reading, compass, now)

    def _watch_brake(self, frame: np.ndarray, reading, now: float) -> None:
        """When the cinematic camera ends on the way, the game lets go of a vehicle that is still rolling."""
        if self._brake_t is None:
            if (self._cinema and self.autodriving and not self._bars and now - self._bars_t > BRAKE_AFTER_S
                    and not self._macro and not self._macro_held):
                self._brake_t, self._foot_brake, self._slowed = now, 0.0, False
                self._map_speed.reset()
                self.steer.reset()
                self.cb.log("Autodrive: the normal camera is back on the way - braking.")
        elif self._bars or self._macro or now - self._brake_t > BRAKE_S or not (
                self.autodriving or self.action == "wait"):
            self._brake_t = None
            self.pad.release(HANDBRAKE)
        elif reading.found or self.gps.shown:  # not in the map or a menu
            speed = self._map_speed.update(now, frame, reading.roi_px, reading.center_px)
            if speed is not None and speed <= SLOW:
                self._slowed = True
            if not self._slowed and (self._foot_brake or speed is not None):
                self._foot_brake = 0.8
                self.pad.release(HANDBRAKE)
            else:
                self._foot_brake = 0.0
                self.pad.hold(HANDBRAKE)

    def _watch_camera(self, frame: np.ndarray, now: float) -> None:
        if now - self._bars_t > GONE_S:  # the normal camera is back
            self._cinema = False
            if self.autodriving:
                self._autodrive_over("the normal camera is back before the game reported the arrival - look why")
            self._foot_event, self._autodrive_event = self._autodrive_event or self._foot_event, None
            return
        if not self._bars:
            return
        if not self.autodriving:  # it stays on after the arrival and hides the compass
            if now < self._leave_next_t:
                return
            if self._leave_tries >= 3:
                self.cb.log(f"The cinematic camera stays on: {self._asks}.")
                self._cinema = False
                self._foot_event = ((self._autodrive_event or "autodrive has ended")
                                    + "; the cinematic camera is still on (holding D-pad down should end it)")
                self._autodrive_event = None
                return
            self._leave_tries, self._leave_next_t = self._leave_tries + 1, now + 4.0
            self._press(LEAVE_COMBO, "leave")
            return
        prompt = prompt_shown(frame)
        self._prompt_since = (self._prompt_since or now) if prompt else None
        since_start = now - self._autodrive_sent_t
        if not prompt and since_start > 1.0 and not self._autodrive_engaged:
            self._autodrive_engaged, self._autodrive_fails = True, 0
            self.cb.log("Autodrive: the game is driving.")
            self._faster_t = now + 0.5
        if self._prompt_since is not None and since_start > SETTLE_S and now - self._prompt_since > PROMPT_S:
            if self._autodrive_engaged:
                self._told.add("arrived")
                self._autodrive_over("the game has stopped driving, probably because the destination is reached")
            else:
                self._autodrive_not_started("the game did not take over the vehicle")
            return
        moves = self.stuck.last_diff >= self.stuck.threshold
        self._still_since = None if moves else (self._still_since or now)
        if self._still_since is not None and now - self._still_since > STILL_S:
            self._still_since = None
            self._foot_event = "autodrive is on, but the vehicle has not moved for a minute"

    def _consider_autodrive(self, frame: np.ndarray, reading, compass, now: float) -> None:
        if self.action != "follow_gps" or self.pad.dry_run or self.danger.wanted:
            self._rolling_since = self._route_since = None
            return
        want = self._autodrive_want
        if want is not None and now - want > WANT_S:
            self._autodrive_not_started("the vehicle did not get rolling on a visible route")
            return
        rolls = (self.stuck.moving and self.pad.state.rt > 0.2 and self.pad.state.lt < 0.05
                 and not self.turn_round.active and now >= self._unstuck_until)
        self._rolling_since = (self._rolling_since or now) if rolls else None
        # Yellow routes belong to missions: chases, escorts and shoot-outs are not for the game to drive.
        if reading.found and reading.color != "yellow":
            self._route_since, self._route_t = self._route_since or now, now
        elif now - self._route_t > 0.7:
            self._route_since = None
        if self._rolling_since is None or now - self._rolling_since < 1.0:
            return
        # The buttons take about three seconds, without looking ahead.
        calm = reading.found and abs(reading.for_vehicle().error) < 0.3 and reading.turn_at > 0.8
        if want is not None:
            if calm or (now - want > WANT_S / 2 and (reading.found or compass.found)):
                self._start_autodrive()
            return
        if (self.cfg.autodrive_long and calm and not self._autodrive_failed and now >= self._autodrive_next_t
                and self._route_since is not None and now - self._route_since > ROUTE_S
                and not (self.decision is not None and self.decision.hazards_seen)
                and not destination_on_minimap(frame, reading)):
            self.cb.log("Long trip: handing over to the game's autodrive.")
            self._start_autodrive()
