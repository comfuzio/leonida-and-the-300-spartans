"""The agent's goals without AI: gives the rules in goals.py what they need, and does what they say. agent.py puts the parts together."""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from agent_base import TROUBLE_S, UNUSUAL_S, USUAL_S
from cab import Cab, View
from goal_list import LATE_S
from goals import Rules, Seen, others, posture
from homing import Hunt
from mapindex import Finder, look as map_open
from meditate import Meditate
from minimap_icons import HIGH, destination_ring
from night import NightReport
from refuel import Refuel
from savegame import Saver, over
from traffic import Detector
from vision_gps import CompassReading, destination_close, destination_on_minimap
from workout import Workout

log = logging.getLogger("agent")


class GoalsPart:
    # ------------------------------------------------------------- goals without AI (goals.py)
    def _too_late(self, now: float) -> bool:
        """End a map, a cab ride, a workout or a scan that takes longer than the rules allow."""
        if self._rules is None or self.scan is None and self.task is None:
            return False
        self._goal_t = now
        why = self._rules.late(now)
        if why:
            self._cancel_macro()
            self.pad.release_all()
            self._ended = False, why
        return bool(why)

    def _follow_rules(self, frame: np.ndarray, reading, compass, is_stuck: bool) -> None:
        """What ``_maybe_plan`` is for the AI: decide what comes next, here by fixed rules and in every round."""
        now = time.monotonic()
        again, self._goal_t = now - self._goal_t > 1.0, now
        if self._between is not None:
            self._next_goal(now, again)
            return
        if self.goals is not None and (self._rules is None or self._rules.done) and not self._list_goes_on():
            return
        if self._rules is None or self._rules.done:  # done: Resume tries it again
            self._rules, again = Rules(self.goal, now, self.pad.dry_run, self.cfg.cab_alone, self.cfg.save_after), False
            self._told.clear()
            self._ended, self._stopping = None, False
            self.cb.log(f"Goal without AI: {self.goal.text}.")
        rules = self._rules
        if self.goals is not None and self.goals.time_is_up(late=LATE_S):
            rules.end(f"it is {self.goals.until}", now)
        if (rules.goal.kind == "save" or rules.save_after) and now - self._over_t >= 0.5:
            self._over_t = now
            if over(frame):
                self._trouble_t = now
        if self.danger.held or self.danger.wanted:
            self._trouble_t = now
        driven = bool(self.autodriving or self._macro or self._macro_held or self._cinema or self._autodrive_event)
        if self._stopping and not driven:
            self._stopping = False
            self._brake_t, self._foot_brake, self._slowed = now, 0.0, False
            self._map_speed.reset()
        rules.may_ride = self.goal.cab or self.cfg.cab_alone  # the player may change it meanwhile
        looked = self._look_where(frame, reading, now) if rules.looking else None
        cab = View(frame) if rules.looking and not driven else None
        do = rules.update(Seen(looked=looked, blind="blind" in self._told, minimap=self.gps.shown,
                               on_the_map=(rules.looking and self.goal.find is not None and now - self._came_t < Finder.still_s
                                           and map_open(frame) is not None),
                               route=reading.found, pin=compass.found,
                               **self._destination(frame, reading, now),
                               beside="beside" in self._told, arrived="arrived" in self._told,
                               lost_way="lost way" in self._told, busy=driven,
                               passenger=cab is not None and cab.driver, phone=cab is not None and cab.phone != "",
                               braking=self._stopping or self._brake_t is not None,
                               stuck=is_stuck and self.action in ("follow_gps", "walk") and now >= self._unstuck_until,
                               held=self.danger.held, police=self.danger.wanted, again=again, ended=self._ended,
                               trouble=now - self._trouble_t < TROUBLE_S), now)
        self._told -= {"beside", "lost way"}
        for line in rules.log:
            self.cb.log(line)
        rules.log.clear()
        if do in ("drive", "walk"):
            action = "follow_gps" if do == "drive" else "walk"
            if self.action != action:
                self.action, self.decision, self._action_until = action, None, 0.0
                self._told.discard("arrived")
                self._warm_up_stuck()
            elif is_stuck and do == "drive" and now >= self._unstuck_until:
                self._reverse(now)
        elif do in ("work", "calm", "scan", "map", "cab", "fuel", "save"):
            self.pad.release_all()
            self._ended, self.action = None, do
            if do == "scan":
                self.scan = Hunt(now, self.pad.rumble)
            elif do == "map":
                self._task_key = ""
                self.task = Finder(self.goal.find, now, self.cfg.open_map_button, others(self.goal.find))
            elif do == "fuel":
                self._task_key = ""
                self.task = Refuel(now)
            elif do == "save":
                self._task_key = ""
                self.pad.block("X")  # it deletes a save in that list
                self._map_since = None
                self.task = Saver(self.cfg.save_slot, now)
            elif do == "cab":
                self._task_key = ""
                self.task = Cab(now, self.cfg.cab_limit if rules.may_ride else 0)
            else:
                self._task_key = ""
                self.task = Meditate(now) if do == "calm" else Workout(self.goal.exercise, now)
        elif do in ("wait", "brake", "look"):
            if self.action != "wait":
                self.steer.reset()
            self.action, self._action_until, self.autodriving = "wait", 0.0, False
            self._stopping |= do == "brake"
        if rules.done:
            self._goal_over(rules.ok, rules.why)

    def _look_where(self, frame: np.ndarray, reading, now: float) -> str | None:
        """Ask the car recognition whether the character is on foot or in a vehicle; a new answer, or None."""
        boxes = self._look_around(frame, reading, now)
        return None if boxes is None else posture(boxes)

    def _look_around(self, frame: np.ndarray, reading, now: float) -> list | None:
        """The people and vehicles in the picture, from the car recognition; None: no new answer."""
        done = None
        if self._where is not None and self._where.done():
            done, self._where = self._where, None
        if self._where is None and now - self._where_t >= 0.2:
            self._where_t = now
            self._where = self._look_pool.submit(self._see_boxes, frame.copy(), reading.roi_px if self.gps.shown else None)
        if done is None:
            return None
        try:
            return done.result()
        except Exception as exc:  # noqa: BLE001 - then it is not clear, and the rules stop
            log.warning("The car recognition failed: %r", exc)
            self._told.add("blind")
            return None

    def _see_boxes(self, frame: np.ndarray, hide) -> list:
        if self._eyes is None:
            self._eyes = Detector()
        return self._eyes(frame, hide)

    def _destination(self, frame: np.ndarray, reading, now: float) -> dict[str, bool]:
        if not self.gps.shown:
            self._on_map = self._near = False
        elif now - self._place_t >= 0.2:
            self._place_t = now
            self._on_map, self._near = destination_on_minimap(frame, reading), destination_close(frame, reading)
        ring = self._ring
        return {"on_map": self._on_map or ring is not None and ring.inside,
                "near": self._near or ring is not None and ring.inside and math.hypot(ring.dx, ring.dy) < 0.065 * HIGH}

    def _bearing(self, frame: np.ndarray, reading, compass) -> CompassReading:
        """A place with an icon of its own has a ring instead of the drop. On foot no route leads there, so when the
        compass does not have it, the ring on the minimap says where it is."""
        now = time.monotonic()
        drives = self._rules is not None and self._rules.vehicle and not self._rules.looking
        if not self.gps.shown or drives or self.goal.kind not in ("marker", "place"):
            self._ring = None
        elif now - self._ring_t >= 0.2:
            self._ring_t, self._ring = now, destination_ring(frame, reading)
        if self._ring is None or compass.found:
            return compass
        error = max(-1.0, min(1.0, math.degrees(self._ring.side) / 83))  # as on the bar
        return CompassReading(True, error, None, compass.roi_px, compass.center_x_px, "teal")

    def _goal_over(self, ok: bool, why: str) -> None:
        self.cb.log(f"{'DONE' if ok else 'STOPPED'}: {self.goal.text}: {why}. No AI was asked."
                    + ("" if ok or self.pad.dry_run else " Resume tries it again."))
        if self.recorder is not None and not self.pad.dry_run:
            self.recorder.add("collected" if ok else "not_found", self.goal.text, why)
        self._told.clear()
        if self.goals is not None:
            self._cancel_macro()
            self.pad.release_all()
            self._keep_picture(ok)
            self._between, self._between_t, self._usual_t = (ok, why), time.monotonic(), time.monotonic()
            return
        self.set_paused(True)

    # ------------------------------------------------------------- a list of them (goal_list.py)
    def _list_goes_on(self) -> bool:
        """The goal that is next in the list, after Start and after Resume."""
        goals = self.goals
        if goals.finished:
            self.cb.log("The list of goals is finished. \"Start over\" begins it again.")
            self.set_paused(True)
            return False
        if goals.stopped:  # Resume
            goals.begin()
        goal = self._understand(goals.step.text)
        if goal is None:  # another game was chosen since
            goals.halt(f'"{goals.step.text}" cannot be done without AI in this game')
            self.cb.log(f"STOPPED: the list of goals: {goals.stopped}.")
            self.set_paused(True)
            return False
        self.goal, self.cfg.objective = goal, goals.step.text
        goals.step_begins()
        self._kept, self._numbers = "", {}
        if self.night is None and goals.file is not None:  # a dry run writes no report
            self.night = NightReport(goals, self.cfg.pictures_mb)
        self.cb.log(f"List of goals: {goals.at + 1} of {len(goals.steps)}, round {goals.round + 1} of {goals.rounds}.")
        self.cb.queue_changed()
        return True

    # -- its report (night.py)
    def _keep_picture(self, ok: bool) -> None:
        if self.night is not None and self._seen is not None:
            self._kept = self.night.keep(*self._seen[:1], self.goal, ok, self.goals.step.text, self._seen[1])

    def _for_report(self) -> dict:
        out, self._kept, self._numbers = {"picture": self._kept, "numbers": self._numbers}, "", {}
        return out

    def _write_report(self) -> None:
        if self.night is not None:
            self.night.write()

    def _next_goal(self, now: float, again: bool) -> None:
        """After a goal: wait until the game is on the screen as usual, write down how it went, and begin the next."""
        self.action, self._action_until, self.autodriving = "wait", 0.0, False
        if again:
            self._between_t = now  # a pause does not count
        if again or not self.gps.shown or self.danger.held or self.danger.wanted:
            self._usual_t = now
        usual = now - self._usual_t >= USUAL_S
        if not usual and now - self._between_t < UNUSUAL_S and not self.pad.dry_run:
            return
        (ok, why), self._between = self._between, None
        lost = not usual and not self.pad.dry_run
        goes_on = self.goals.result(ok, why, stop=lost, **self._for_report())
        if lost and not self.goals.stopped:
            self.goals.halt("the minimap did not come back")
        self._write_report()
        self.cb.queue_changed()
        if lost or not goes_on:
            self.cb.log(f"The list of goals ends here: {self.goals.stopped}.")
            self.set_paused(True)
