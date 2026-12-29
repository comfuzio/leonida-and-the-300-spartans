"""The agent's slow loop: when the AI is asked, what it is told, and what its answer starts. agent.py puts the parts together."""

from __future__ import annotations

import time
from concurrent.futures import Future

import numpy as np

from agent_base import (
    AIMED, FAIL_WAIT_S, LONG_PRESS, MAP_LIMIT, MAP_LIMIT_KNOWN, MAP_WARN, MEMORY, MOVING, NOT_HERE_CONFIRMATIONS,
    ONE_SHOT, TALK_S, provider_label,
)
from autodrive import CHECK_S, LEAVE_COMBO
from behaviours import CARE_FOR_NEED
from capture import encode_jpeg
from claude_brain import BrainResult, Decision
from couple import ACTIONS as COUPLE_ACTIONS, Couple
from homing import Hunt
from ign_scraper import Guide, relevant_excerpt
from learned import fingerprint, same_screen
from places import place_notes
from vision_gps import TurnAround
from wheelie import Wheelie
from workout import ACTIONS as WORKOUT_ACTIONS, Workout


class PlanPart:
    def _reference(self, guide: Guide | None, objective: str) -> str:
        """What the AI gets to read for an objective: the guide's part about it, and the places it names."""
        return "\n\n".join(t for t in (self._own_notes(objective), relevant_excerpt(guide, objective),
                                       place_notes(objective, self.cfg.game)) if t)

    def _own_notes(self, objective: str) -> str:
        if self.learned is None:
            return ""
        name = self.target.name if self.target is not None and self._care is None else ""  # says more than the text
        return self.learned.notes_for(self.cfg.game, f"{name} {objective}", mine_only=not self.cfg.repeat_learned)

    def _write_down(self, goal: str, status: str) -> None:
        """Keep how a goal went, in the AI's own words, for the next time."""
        if self.learned is None or not self.cfg.repeat_learned or self.pad.dry_run or status not in ("collected", "not_found") or self._helped:
            return
        told = [h.partition(": ")[2] for h in self.history[-4:]]
        if self.learned.write_down(self.cfg.game, goal, " | ".join(dict.fromkeys(t for t in told if t)),
                                   status == "collected"):
            self.cb.log("Wrote a note about this goal for next time.")

    # --------------------------------------------------------------- planner
    def _maybe_plan(self, frame: np.ndarray, reading, compass, is_stuck: bool) -> None:
        now = time.monotonic()
        # "Lost" only when neither the minimap route nor the compass pin is visible (arrived?).
        if reading.found or compass.found or self.turn_round.active or self.action != "follow_gps":
            self._route_lost_since = None
        elif self._route_lost_since is None:
            self._route_lost_since = now
        route_lost = (self._route_lost_since is not None
                      and now - self._route_lost_since > self.cfg.lost_route_s)

        if is_stuck and self.cfg.auto_unstuck and now >= self._unstuck_until and self.action == "follow_gps":
            # Reversing is for vehicles; on foot a stuck character just asks the planner (below).
            self._reverse(now)
            if self.cfg.save_calls and (now - self._auto_reverse_t > 20.0
                                        or 0 < self.turn_round.reverses <= TurnAround.REVERSES):
                is_stuck = False  # a reverse usually does it; the AI is asked when it happens again
                self.saved_calls += 1
            self._auto_reverse_t = now

        # Autodrive hides the minimap; when the route/HUD comes back, autodrive has probably ended.
        hud_back = autodrive_failed = False
        if self.autodriving and not self._reads_bars:  # with black bars: _watch_autodrive
            if not (reading.found or compass.found):
                self._hud_gone_since = self._hud_gone_since or now
                self._autodrive_engaged = True
            elif not self._autodrive_engaged and now - self._autodrive_sent_t > 6.0:
                # The minimap never went away: the sequence did not start autodrive.
                self.autodriving = False
                self._autodrive_failed = autodrive_failed = True
                self.cb.log("Autodrive did NOT engage (minimap still visible 6 s after the sequence). "
                            "Check the Autodrive buttons/timings in the Controls tab.")
            elif self._hud_gone_since is not None and now - self._hud_gone_since > 3.0:
                hud_back, self._hud_gone_since = True, None
                # Not an "interval" call, which is skipped while the game drives: this one must get through.
                self._last_plan_t = max(self._last_plan_t, now - self.cfg.min_planner_gap_s - 0.01)

        if self._pending is not None or now < self._ai_next_t:
            return
        gap = now - self._last_plan_t
        settled = now >= self._action_until + self.cfg.settle_s
        expired = settled and self.action not in ("follow_gps",)
        reason = None
        happened = is_stuck or route_lost or hud_back or autodrive_failed or self._foot_event
        if gap >= self.cfg.planner_interval_s and not happened:
            reason = "interval"
        elif gap >= self.cfg.min_planner_gap_s and (happened or expired):
            reason = ("autodrive sequence sent but autodrive did not engage" if autodrive_failed
                      else self._foot_event if self._foot_event
                      else "stuck" if is_stuck else "route lost / arrived?" if route_lost
                      else "minimap returned - autodrive ended?" if hud_back else "action finished")
        busy = self.autodriving or self._macro or self._macro_held or (
            self.action == "approach" and (self._approach is not None or self._approach_start is not None))
        if self._autodrive_event is not None:
            return  # the normal camera comes back first
        if busy and (reason == "interval" or (reason == "action finished" and self.action != "approach")):
            # While the game drives or the approach runs, check back when it ends.
            reason = "still autodriving?" if self.autodriving and gap >= CHECK_S else None
        if reason == "interval" and not settled and self.action in AIMED:
            reason = None  # a picture taken mid-push shows a position that is already wrong
        if reason is None:
            return
        event = reason not in ("interval", "action finished")
        if not event and (is_stuck or route_lost):  # after a long gap the AI should still read what happened
            event, reason = True, "stuck" if is_stuck else "route lost / arrived?"
        if self.cfg.save_calls and not self.pad.dry_run and not event and self._not_needed(frame, now, gap):
            if now - self._saved_t >= self.cfg.planner_interval_s:
                self._saved_t = now
                self.saved_calls += 1
            return
        self._saved_t = now
        self._last_plan_t = now
        if self._recall(frame):
            self._foot_event = None
            return
        spent = self._spent() - self._cost_from
        if self.cfg.max_cost > 0 and spent >= self.cfg.max_cost:
            self._over_budget = True
            self.cb.log(f"Paused: this run has cost {getattr(self.brain, 'currency', '$')}{spent:.2f} (estimate), the limit "
                        "in the AI tab is reached. Resume allows the same amount again.")
            self.set_paused(True)
            return
        self._foot_event = None

        jpeg = encode_jpeg(frame, self.cfg.jpeg_quality)
        telemetry = (f"- trigger: {reason}\n- gps_route_visible: {reading.found} ({reading.color})\n"
                     f"- gps_steer_error: {reading.error:+.2f} (-1 left .. +1 right)\n"
                     f"- compass_waypoint_visible: {compass.found}; bearing {compass.error:+.2f} "
                     f"(-1 far left .. +1 far right; straight line, ignores roads)\n"
                     f"- stuck: {is_stuck}\n- current_action: {self.action}\n"
                     f"- autodrive_active: {self.autodriving}\n"
                     f"- autodrive_failed_before: {self._autodrive_failed} (if True, do not choose autodrive "
                     f"again; drive with follow_gps)\n"
                     f"- pad: {self._pad_str()}")
        if self.cfg.struggle_button:
            telemetry += f"\n- police: {self.danger.wanted}"
        if self.cfg.wheelie:
            telemetry += "\n- wheelie_available: True"
        if self.cfg.scan:
            telemetry += "\n- scan_available: True"
        if self.cfg.couple:
            telemetry += "\n- partner_available: True"
        if self.cfg.workout:
            telemetry += "\n- workout_available: True"
        if self.pad.dry_run:
            telemetry += ("\n- dry_run: True (no input reaches the game; the screen will not react to your "
                          "actions - that is expected, not a failed press)")
        if self.action == "approach" and self._approach_track is not None:
            t = self._approach_track
            telemetry += (f"\n- approach_target: {'tracked' if t.found else 'not visible'} at x {t.x:.2f}, "
                          f"y {t.y:.2f} of the frame")
        if self.behaviour.current_character:
            telemetry += f"\n- playing_as: {self.behaviour.current_character}"
        if self._care is not None:
            telemetry += (f"\n- detour: {self._care.label} - when the game shows it is done, report "
                          "target_status collected_now; the paused objective resumes after it")
        elif self.target is not None and self.queue is not None:
            idx = self.queue.targets.index(self.target) + 1
            telemetry += (f"\n- target: {idx}/{len(self.queue)} '{self.target.name}' ({self.target.kind})"
                          + (f"\n- target_location: {self.target.location_hint}" if self.target.location_hint else "")
                          + (f"\n- target_done_signal: {self.target.completion_signal}"
                             if self.target.completion_signal else "")
                          + (f"\n- target_character: {self.target.character}" if self.target.character else "")
                          + (f"\n- not_here_reports: {self._not_here}/{NOT_HERE_CONFIRMATIONS}"
                             if self._not_here else ""))
        if self._map_moves >= MAP_WARN:
            telemetry += (f"\n- map_search: {self._map_moves} map moves in a row without a destination. Stop scanning: "
                          "set the destination on the nearest place or area that the guide, notes or places name, "
                          "or report target_status not_here if none of them says where it is")
        self._pending_jpeg = jpeg
        self._pending_frame = frame.copy()
        self._pending = self._pool.submit(self._decide, jpeg, self.cfg.objective, telemetry, list(self.history))

    @property
    def _asks(self) -> str:
        return "asking the AI" if self.goal is None else "looking what to do"

    def _spent(self) -> float:
        """What this run has cost so far, with the guides that were read by the AI."""
        return self.brain.usage.cost_usd + (self.recorder.cost_usd if self.recorder is not None else 0.0)

    def _ai_failed(self) -> None:
        """No network, a wrong key, no credit: ask less and less often instead of every other second."""
        self._ai_fails += 1
        self._ai_next_t = time.monotonic() + min(FAIL_WAIT_S, 2.0 ** min(self._ai_fails, 10))

    def _not_needed(self, frame: np.ndarray, now: float, gap: float) -> bool:
        """Nothing happened since the last answer that the AI would have to look at."""
        if self.danger.wanted:
            return False
        if self.action == "follow_gps":
            return gap < self.cfg.cruise_check_s  # a route that is really gone is an event; a flicker is not
        if self.action == "wait" and now < self._action_until:
            return True  # the AI said how long, for example during a cab ride where every picture is different
        if self.action == "wait" and self._asked_screen is not None and gap < self._wait_gap:
            if now - self._wait_look_t < 0.5:
                return True
            self._wait_look_t = now
            return same_screen(self._asked_screen, fingerprint(frame))
        return False

    def _recall(self, frame: np.ndarray) -> bool:
        """Repeat a step that worked on this very screen before, instead of asking the AI."""
        if self.learned is None or not self.cfg.repeat_learned or self.pad.dry_run:
            return False
        if self._episode is None:
            self._episode = self.learned.begin(f"{self.cfg.game}|{self.cfg.platform}", self.cfg.objective)
        d = self.learned.recall(self._episode, fingerprint(frame))
        if d is None:
            return False
        self.saved_calls += 1
        self._pending_jpeg, self._pending_frame = None, None
        self._pending = Future()
        self._pending.set_result(BrainResult(d, 0.0, 0.0, 0, 0, MEMORY))
        return True

    def _end_episode(self, done: bool) -> None:
        ep, self._episode = self._episode, None
        if ep is None or self.learned is None:
            return
        new = self.learned.finish(ep, done)
        if new:
            self.cb.log(f"Learned {new} step(s) for next time.")

    def _decide(self, jpeg: bytes, objective: str, telemetry: str, history: list[str]) -> BrainResult:
        """Planner worker: load the current target's guide first if it is missing, then ask Claude."""
        t = self.target
        if (t is not None and t.guide is None and t.guide_urls and self.guide_loader is not None
                and id(t) not in self._guide_tried):
            self._guide_tried.add(id(t))  # one attempt per target: fetches can cost Claude calls
            try:
                t.guide = self.guide_loader(t.guide_urls)
            except Exception as exc:  # noqa: BLE001 - run on screen + objective only
                self.cb.log(f"Guide for '{t.name}' could not be loaded: {exc}")
            if t.guide is None:
                self.cb.log(f"No guide for '{t.name}' - working from the screen and the objective.")
            if t is self.target:
                self.guide_excerpt = self._reference(t.guide or self.guide, objective)
                if t.guide is not None:
                    self.cb.log(f"Guide loaded for '{t.name}': {t.guide.title}")
                    if self.recorder is not None:
                        self.recorder.add_guide(t.guide.title, t.guide.url)
            if t.guide is not None and self.queue is not None:
                for other in self.queue.targets:  # same page: do not fetch it again for every target
                    if other.guide is None and other.guide_urls == t.guide_urls:
                        other.guide = t.guide
        excerpt = self.guide_excerpt
        if self._stop.is_set():  # while the guide was loading: nobody needs the answer any more
            return BrainResult(None, 0.0, 0.0, 0, 0, "", "stopped")
        result = self.brain.decide(jpeg, objective, excerpt, telemetry, history)
        if self.footage is not None:
            try:
                self.footage.record(jpeg, objective, excerpt, telemetry, history, result,
                                    target=t.name if t is not None else "")
            except OSError as exc:
                self.cb.log(f"Footage recording stopped: {exc}")
                self.footage = None
        return result

    def _collect_planner(self) -> None:
        if self._blind is not None:
            self._pending = None  # nobody knows what its button would do now
        fut = self._pending
        if fut is None or not fut.done():
            return
        self._pending = None
        jpeg, self._pending_jpeg = self._pending_jpeg, None
        seen, self._pending_frame = self._pending_frame, None
        try:
            res = fut.result()
        except Exception as exc:
            self.cb.log(f"Planner crashed: {exc!r}")
            self._ai_failed()
            return
        cur = getattr(self.brain, "currency", "$")
        cost = f"{cur}{res.call_cost_usd:.4f} ({res.in_tokens} in / {res.out_tokens} out, {res.latency_s:.1f}s)"
        who = provider_label(self.brain)
        if res.decision is None:
            self.cb.log(f"[{who}] no decision - {res.error}  {cost}")
            self._ai_failed()
            return
        self._ai_fails = 0
        d = res.decision
        remembered = res.served_by == MEMORY
        if self._paused.is_set() or self._stop.is_set():
            self.cb.log(f"[{who}] decision '{d.action}' discarded (paused).")
            return
        if self._macro or self._macro_held:
            if self._macro_kind != "autodrive":
                self.cb.log(f"[{who}] decision '{d.action}' discarded (a button sequence is running).")
                return
            if d.action not in ("wait", "autodrive"):  # else the rest of it would be pressed later
                self._cancel_macro()
                self.pad.release_all()
        if not remembered and seen is not None:
            screen = fingerprint(seen)
            again = d.action == "wait" and self._wait_gap > 0 and self._asked_screen is not None \
                and same_screen(self._asked_screen, screen)
            self._wait_gap = 0.0 if d.action != "wait" else min(self.cfg.cruise_check_s, 2 * self._wait_gap) \
                if again else self.cfg.planner_interval_s
            self._asked_screen = screen
            if self._episode is not None:
                self.learned.observe(self._episode, screen, d)
        self.decision = d
        if d.action == "fight":
            why = ("fighting back is switched off" if not self.behaviour.fight_back
                   else "not against the police" if self.danger.wanted
                   else "" if "hostile_npc" in d.hazards_seen else "nobody is attacking")
            if why:
                self.cb.log(f"No fight: {why}. Getting away instead.")
                d.action = "sprint"
            d.hold_seconds = min(d.hold_seconds, 4.0)
        if d.action == "wheelie":
            why = ("not known for this game" if not self.cfg.wheelie else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted
                   else "somebody or something is in the way" if d.hazards_seen else "")
            if why:
                self.cb.log(f"No wheelie: {why}.")
                d.action = "wait"
        if d.action == "scan":
            why = ("not known for this game" if not self.cfg.scan else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted
                   else "somebody is a danger here" if "hostile_npc" in d.hazards_seen else "")
            if why:
                self.cb.log(f"No scan: {why}.")
                d.action = "wait"
        if d.action in COUPLE_ACTIONS:
            why = ("not known for this game" if not self.cfg.couple else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted
                   else "somebody is a danger here" if "hostile_npc" in d.hazards_seen
                   else "something is in the way" if d.action == "partner_hands" and d.hazards_seen else "")
            if why:
                self.cb.log(f"No {d.action}: {why}.")
                d.action = "wait"
        if d.action in WORKOUT_ACTIONS:
            why = ("not known for this game" if not self.cfg.workout else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted else "")
            if why:
                self.cb.log(f"No {d.action}: {why}.")
                d.action = "wait"
        if d.action in MOVING and self.action != d.action:
            self._warm_up_stuck()
        self._approach = self._approach_track = self._approach_start = None
        if d.action == "approach":
            if seen is None:
                d.action = "walk"
            else:  # start from the very frame the AI pointed in; it is matched to the live picture
                self._approach_start = (seen, d.target_x, d.target_y)
        if d.action not in ("autodrive", "wait") and self.autodriving:
            self.autodriving = False
            self.cb.log("Autodrive considered finished.")
        before, self.action = self.action, d.action
        if d.action != "autodrive":
            self._autodrive_want = None
        self._action_start = time.monotonic()
        if d.action == "talk":
            d.hold_seconds, self._said = TALK_S, d.button == "none"
        self._action_until = self._action_start + d.hold_seconds
        self.history.append(f"{d.action}: {d.progress_note}")
        self.history[:] = self.history[-12:]
        served = f" via {res.served_by}" if res.served_by and res.served_by != self.brain.model else ""
        head = "[Own memory] free: this worked here before" if remembered else f"[{who}{served}] {cost}"
        self.cb.log(f"{head}\n  OBSERVE: {d.observation}\n  REASON:  {d.reasoning}\n"
                    f"  ACTION:  {d.action} button={d.button} hold={d.hold_seconds:.1f}s speed={d.speed:.2f}"
                    + (f" stick=({d.stick_x:+.2f},{d.stick_y:+.2f}) zoom={d.zoom:+.2f}" if d.action == "map_cursor" else "")
                    + (f" stick=({d.stick_x:+.2f},{d.stick_y:+.2f})" if d.action in ("look", "walk") else "")
                    + (f" target=({d.target_x:.2f},{d.target_y:.2f})" if d.action == "approach" else "")
                    + "\n"
                    f"  NOTE:    {d.progress_note}"
                    + (f"\n  TARGET:  {d.target_status}" if d.target_status != "working" else ""))
        hit_current = self._record_sightings(d, jpeg)
        if self._care is not None:  # on a detour: its own completion rules, the guide waits
            if d.target_status in ("collected_now", "already_collected") or d.action == "complete":
                self._finish_care("done")
                return
            if d.target_status == "not_here":
                self._care_not_here += 1
                if self._care_not_here >= NOT_HERE_CONFIRMATIONS:
                    self._finish_care("given up (nowhere suitable found)")
                    return
        else:
            for need in d.needs_seen:
                rule = self.behaviour.care.get(CARE_FOR_NEED.get(need, ""))
                if rule is not None and rule.enabled and self._start_care(rule, f"the game shows: {need}", jpeg):
                    return
        if self._care is None and (hit_current or d.target_status == "collected_now" or d.action == "complete"):
            self._finish_target("collected", "", jpeg)
            return
        if self._care is None and d.target_status == "already_collected":
            self._finish_target("already_collected", d.observation[:200], jpeg)
            return
        if self._care is None and d.target_status == "not_here":
            self._not_here += 1
            if self._not_here >= NOT_HERE_CONFIRMATIONS:
                self._finish_target("not_found", d.observation[:200], jpeg)
                return
        else:
            self._not_here = 0
        if not remembered and self._map_search_over(d, jpeg):
            return
        if d.action == "autodrive" and not self.cfg.autodrive_available:
            self.cb.log("This game has no autodrive - following the GPS instead.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and self.danger.wanted:
            self.cb.log("The game's autodrive is too calm for a police chase - driving itself.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and self._autodrive_failed:
            self.cb.log("Autodrive already failed this run - following the GPS instead.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and not self.autodriving and not self._macro:
            if self.pad.dry_run:
                self._start_autodrive()
            else:  # the game only takes over a vehicle that already moves
                self.action = "follow_gps"
                if before != "follow_gps":
                    self._warm_up_stuck()
                if self._autodrive_want is None:
                    self._autodrive_want = time.monotonic()
                    self.cb.log("Autodrive: getting the vehicle rolling first.")
        elif d.action == "wheelie":
            self.pad.release_all()
            self.ride, self._ride_n = Wheelie(time.monotonic()), 0
            self.cb.log("Wheelie: rolling off, then up on the back wheel. No AI calls until it is over.")
        elif d.action == "scan":
            self.pad.release_all()
            self.scan = Hunt(time.monotonic(), self.pad.rumble)
            self.cb.log("Scan: opening the phone's scan camera. No AI calls until it is over.")
        elif d.action in COUPLE_ACTIONS:
            self.pad.release_all()
            self.look.reset()
            self._task_key = ""
            self.task = Couple(d.action, time.monotonic(), d.hold_seconds, (d.stick_x, d.stick_y))
        elif d.action in WORKOUT_ACTIONS or (d.action == "reps" and self.cfg.workout):
            self.pad.release_all()
            self._task_key = ""
            self.task = Workout(d.action, time.monotonic(), d.hold_seconds)
        elif d.action in ONE_SHOT:
            btn = (self.cfg.open_map_button if d.action == "open_map"
                   else (d.button if d.button != "none" else "DPAD_RIGHT"))
            self.pad.release_all()
            held = d.action == "interact" and d.hold_seconds >= LONG_PRESS
            seconds = min(2.0, d.hold_seconds) if held else 0.15
            if self._cinema:
                self._press((*LEAVE_COMBO, (btn, seconds)), "leave")
            else:
                self.pad.tap(btn, seconds)

    def _map_search_over(self, d: Decision, jpeg: bytes | None) -> bool:
        """Count map moves; True when the search went on for too long and the objective was dropped."""
        if d.action not in ("map_cursor", "open_map"):
            if d.action not in ("wait", "look"):  # neither presses anything nor leaves the map
                self._map_moves = 0
            return False
        self._map_moves += 1
        known = (self._care is None and self.target is not None and self.target.location_hint) \
            or place_notes(self.cfg.objective, self.cfg.game)
        if self._map_moves < (MAP_LIMIT_KNOWN if known else MAP_LIMIT):
            return False
        why = f"{self._map_moves} map moves without finding a destination"
        self._map_moves = 0
        self.pad.release_all()
        if self.pad.dry_run:  # says nothing about the target: the map cannot move
            self.cb.log(f"Paused to save AI calls: {why}. In a dry run the map does not react.")
            self.set_paused(True)
        elif self._care is not None:
            self._finish_care(f"given up ({why})")
        else:
            self.cb.log("Tip: add where it is to the objective, or as a note in the AI tab (Notes…).")
            self._finish_target("not_found", why, jpeg)
        return True
