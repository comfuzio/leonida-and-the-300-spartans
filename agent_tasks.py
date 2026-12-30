"""Trouble with people, and what has the pad for a while: wheelie, scan, and the small state machines. agent.py puts the parts together."""

from __future__ import annotations

import time

import numpy as np

from agent_base import OFFER_S, PROMPT_OLD_S
from cab import Cab
from defence import MASH_S
from goals import others, posture
from savegame import Saver
from vision_gps import steering_source


class TasksPart:
    # ------------------------------------------------------------- trouble with people
    def _menu_gone(self) -> None:
        """Square is only allowed again when the minimap is back for a while: a save menu may still be open."""
        if not self.pad.blocked or isinstance(self.task, Saver) and not self.task.done:
            return
        now = time.monotonic()
        self._map_since = (self._map_since or now) if self.gps.shown else None
        if self._map_since is not None and now - self._map_since > 1.5:
            self.pad.block()

    def _watch_danger(self, frame: np.ndarray) -> None:
        """Somebody grabs the character, or the police are after them: no time to ask the AI first."""
        if not self.cfg.struggle_button or self.pad.dry_run:
            return
        in_vehicle = self.action in ("follow_gps", "autodrive", "unstuck_reverse") or self.autodriving
        now = time.monotonic()
        event = self.danger.update(now, frame, in_vehicle or self.action == "fight", offer=now < self._offer_t)
        if event in ("held", "police"):
            self._trouble_t = now
        if event == "held":
            self.cb.log(f"Somebody is grabbing the character - pressing {self.cfg.struggle_button} to break free.")
            self._cancel_macro()
            self.pad.release_all()
            self._pending = None  # an answer for the moment before
            self.autodriving = False
            self._unstuck_until = 0.0
            self.action, self._action_until = "wait", 0.0
            self.steer.reset()
            self.turn_round.reset()
        elif event == "free":
            self.pad.release_all()
            self._warm_up_stuck()
            self._foot_event = ("somebody grabbed the character and has let go or been shaken off - you may be on foot "
                                "now: get away")
        elif event == "police":
            self.cb.log("The police are after the character.")
            self._foot_event = "the police are after you (wanted level) - get out of their sight"
            if self.action == "fight":  # never against them
                self.pad.release_all()
                self.action, self._action_until = "wait", 0.0
        elif event == "calm":
            self.cb.log("The police are no longer after the character.")
            self._foot_event = "the police bar is gone - check that the stars are gone too, then go on"

    def _break_free(self) -> None:
        self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        now = time.monotonic()
        if now - self._came_t > PROMPT_OLD_S:
            return  # is the prompt still there? Without it, this button is a punch
        if now - self._mash_t >= MASH_S:
            self._mash_t = now
            self.pad.tap(self.cfg.struggle_button, 0.05)

    # ------------------------------------------------------------- on the back wheel
    def _ride_on(self, frame: np.ndarray) -> None:
        """One step of the wheelie; when it is over, the AI looks at what came of it."""
        ride = self.ride
        if ride is None:  # the emergency key was pressed just now
            return

        def destination() -> float | None:
            pin = self.compass.analyze(frame)
            return pin.error if pin.found else None

        p = ride.update(frame, time.monotonic(), destination)
        self.pad.set_axes(lx=p.lx, ly=p.ly, rx=0.0, ry=0.0, rt=p.gas, lt=p.brake)
        if self.ride is not ride:  # let go of everything again
            self.pad.release_all()
        elif ride.done:
            self.ride = None
            self.steer.reset()
            self._warm_up_stuck()
            self.action, self._action_until = "wait", 0.0
            self.cb.log(f"Wheelie over after about {ride.seconds:.0f} s: {ride.why}.")
            self._foot_event = (f"the wheelie is over after about {ride.seconds:.0f} s ({ride.why}). The character may lie "
                                "beside the bike. Check in the game whether it counted before you report anything")

    # ------------------------------------------------------------- the phone's scan camera
    def _scan_on(self, frame: np.ndarray) -> None:
        """One step of scanning a place; when it is over, the AI goes on."""
        self._watch_danger(frame)  # somebody grabbing the character ends the scan
        scan = self.scan
        if scan is None:  # stopped just now
            return
        p = scan.update(frame, time.monotonic())
        self.pad.set_axes(lx=0.0, ly=p.ly, rx=p.rx, ry=p.ry, lt=0.0, rt=0.0)
        if p.press:
            self.pad.tap(p.press, p.hold)
        while scan.log:
            self.cb.log(scan.log.pop(0))
        if self.scan is not scan:
            self.pad.release_all()
        elif scan.done:
            self.scan, self._ended = None, (scan.ok, scan.why)
            self.look.reset()
            self._warm_up_stuck()
            self.action, self._action_until = "wait", 0.0
            self.cb.log(f"Scan {'done' if scan.ok else 'failed'}: {scan.why}.")
            self._foot_event = f"the scan {'worked' if scan.ok else 'did not work'}: {scan.why}"

    # ------------------------------------------------------------- what couple.py and workout.py do
    def _drop_task(self) -> None:
        """The picture is gone: whatever was held has been let go, and nothing goes on from here."""
        task = self.task  # another thread may take it away
        if task is not None:
            self.cb.log(f"{task.name}: stopped, the picture is gone.")
            self._foot_event = f"{self.action} was stopped because the picture was gone - look again"
            self.task = None
            self.action, self._action_until = "wait", 0.0

    def _stop_blind(self, name: str) -> None:
        """No new picture during a wheelie, a scan, a workout or something with the partner."""
        what = "wheelie" if self.ride else "scan" if self.scan else self.action
        self.cb.log(f"WARNING: No new picture from '{name}' - {what} stopped, controls released.")
        self._cancel_macro()
        self.pad.release_all()
        self.steer.reset()
        self.look.reset()
        self._warm_up_stuck()
        self.action, self._action_until = "wait", 0.0
        self._foot_event = f"{what} was stopped because the picture stood still - look again"

    def _task_on(self, frame: np.ndarray, fresh: bool, reading, compass) -> None:
        """One step of it; when it is over, everything is let go and the AI goes on."""
        task = self.task
        if task is None:  # stopped just now
            return
        now = time.monotonic()
        if isinstance(task, Cab):
            if self.goal is not None:  # both count at once when the player changes them
                task.limit = self.cfg.cab_limit if self.goal.cab or self.cfg.cab_alone else 0
            boxes = self._look_around(frame, reading, now) if task.looks else None
            if boxes is not None:
                task.see(boxes, posture(boxes))
            p = task.update(frame, now, fresh, reading if self.gps.shown else None)
        else:
            p = task.update(frame, now, fresh)
        if getattr(task, "offer", False):
            self._offer_t = now + OFFER_S
        self._watch_danger(frame)  # somebody grabbing the character ends it
        if self.danger.wanted and self.task is task:
            self._cancel_macro()
        if self.task is not task:
            self.pad.release_all()
            return
        rx = 0.4 * self.look.update(steering_source(reading, compass, prefer_compass=True), 0.5).steer if p.follow else p.rx
        self.pad.set_axes(lx=p.lx, ly=p.ly, rx=rx, ry=p.ry, lt=p.lt, rt=p.rt)
        if p.keep != self._task_key:
            if self._task_key:
                self.pad.release(self._task_key)
            if p.keep:
                self.pad.hold(p.keep)
            self._task_key = p.keep
        if p.press:
            self.pad.tap(p.press, p.hold)
        while task.log:
            self.cb.log(task.log.pop(0))
        if self.task is not task:  # stopped from another thread meanwhile
            self.pad.release_all()
        elif task.done:
            self.task, self._ended = None, (task.ok, task.why)
            for name, v in getattr(task, "numbers", {}).items():
                self._numbers[name] = self._numbers.get(name, 0) + v
            self.pad.release_all()
            self.look.reset()
            self._warm_up_stuck()
            what, self.action, self._action_until = self.action, "wait", 0.0
            self.cb.log(f"{task.name}: {what} {'done' if task.ok else 'not done'}: {task.why}.")
            if what == "partner_switch" and task.ok:
                others = [c.name for c in self.behaviour.characters if c.name != self.behaviour.current_character]
                if len(others) == 1 and len(self.behaviour.characters) == 2:
                    self.behaviour.current_character = others[0]
            self._foot_event = f"{what} {'is over' if task.ok else 'stopped'}: {task.why}"
