"""The agent's targets, the character's needs, and switching between characters. agent.py puts the parts together."""

from __future__ import annotations

import time

from autodrive import combo_text, press_plan
from behaviours import CareRule
from claude_brain import Decision
from progress import normalize


class TargetsPart:
    # ---------------------------------------------------------------- targets
    def _activate_next(self) -> bool:
        """Move to the next pending target (skipping recorded ones). False when none is left."""
        if self.queue is None:
            return False
        target, skipped = self.queue.advance(self.store)
        for t in skipped:
            self.cb.log(f"Skipping '{t.name}': already collected ({t.note}).")
            if self.recorder is not None:
                self.recorder.add("already_collected", t.name, t.note)
        self.target = target
        self._episode, self._wait_gap, self._helped = None, 0.0, False
        self._map_moves = 0
        self._not_here = 0
        self.cb.queue_changed()
        if target is None:
            return False
        self.cfg.objective = target.objective
        self.guide_excerpt = self._reference(target.guide or self.guide, target.objective)
        if target.guide is not None and self.recorder is not None:
            self.recorder.add_guide(target.guide.title, target.guide.url)
        self.history.clear()
        self.action = "wait"
        self._action_until = 0.0
        self.autodriving = False
        self._autodrive_failed = False
        self._cancel_macro()
        self.pad.release_all()
        done, total = sum(t.finished for t in self.queue.targets), len(self.queue)
        self.cb.log(f"TARGET {done + 1}/{total}: {target.name}\n  {target.objective}")
        self._ensure_character(target.character)
        return True

    # ------------------------------------------------------- care and characters
    def _check_care_timers(self) -> None:
        """Timed detours (``every_min`` > 0): start one when its interval has passed."""
        if self._care is not None or self._paused.is_set() or self.goal is not None:  # a detour needs the AI
            return
        now = time.monotonic()
        for rule in self.behaviour.enabled_care():
            if rule.every_min > 0 and now - self._care_last.get(rule.key, self._care_clock) >= rule.every_min * 60:
                self._start_care(rule, f"every {rule.every_min:g} min", None)
                return

    def _start_care(self, rule: CareRule, reason: str, jpeg: bytes | None) -> bool:
        """Pause the current objective for a detour (sleep / eat / gym); it resumes afterwards."""
        if self._care is not None:
            return False
        last = self._care_last.get(rule.key)
        if last is not None and time.monotonic() - last < self.behaviour.care_cooldown_min * 60:
            return False
        self._care = rule
        self._care_not_here = 0
        self._care_saved = (self.cfg.objective, self.guide_excerpt, list(self.history), self._episode)
        self._episode = None
        paused = self.target.name if self.target is not None else self.cfg.objective
        self.cfg.objective = rule.objective
        self.guide_excerpt = self._own_notes(rule.objective)
        self._helped = False
        self.history.clear()
        self._reset_motion()
        self.cb.log(f"DETOUR: {rule.label} ({reason}) - pausing '{paused}'")
        if self.recorder is not None:
            self.recorder.add("care", rule.label, reason, jpeg)
        return True

    def _finish_care(self, outcome: str) -> None:
        rule, self._care = self._care, None
        if rule is None:
            return
        self._care_last[rule.key] = time.monotonic()
        self._end_episode(outcome == "done")
        if outcome == "done":
            self._write_down(rule.objective, "collected")
        self._helped = True  # the detour is in between: too little is known about the rest
        if self._care_saved is not None:
            self.cfg.objective, self.guide_excerpt, self.history, self._episode = self._care_saved
            self._care_saved = None
        self._reset_motion()
        self.cb.log(f"Detour '{rule.label}' {outcome} - resuming: {self.cfg.objective}")

    def _reset_motion(self) -> None:
        self._map_moves = 0
        self._wait_gap = 0.0
        self.action = "wait"
        self._action_until = 0.0
        self.autodriving = False
        self._autodrive_want = self._autodrive_event = None
        self._cancel_macro()
        self.pad.release_all()

    def _ensure_character(self, name: str) -> None:
        """Switch to the character a guide step needs, with the sequence set in the Behaviour tab."""
        b = self.behaviour
        if not name or not b.auto_switch or name.strip().lower() == b.current_character.strip().lower():
            return
        ch = b.character(name)
        if ch is None or not ch.switch_combo:
            self.cb.log(f"This step needs {name}, but no switch sequence is set for them - switch yourself "
                        "or add it in the Behaviour tab.")
            return
        from profiles import parse_combo
        try:
            steps = parse_combo(ch.switch_combo)
        except ValueError as exc:
            self.cb.log(f"Switch sequence for {ch.name} is invalid: {exc}")
            return
        self._reset_motion()
        self._macro = press_plan(steps, self.cfg.combo_gap_s)
        self._macro_kind = "switch"
        self._macro_next_t = time.monotonic()
        self.cb.log(f"Switching character: {b.current_character or '?'} -> {ch.name} ("
                    + combo_text(steps) + ")")
        b.current_character = ch.name
        if self.recorder is not None:
            self.recorder.add("switch", ch.name, f"for '{self.target.name}'" if self.target else "")

    def _finish_target(self, status: str, note: str, jpeg: bytes | None) -> None:
        """Close the current target (or the single objective) and move on / pause."""
        self._end_episode(status == "collected")
        name = self.target.name if self.target is not None else self.cfg.objective
        self._write_down(name, status)
        kind = self.target.kind if self.target is not None else "collectible"
        if self.store is not None:
            how = {"collected": "agent", "already_collected": "already"}.get(status, "agent")
            self.store.mark(name, status=status, how=how, kind=kind, note=note,
                            uid=self.target.uid if self.target is not None else "")
        self._seen_toasts.add(normalize(name))
        if self.recorder is not None:
            self.recorder.add(status, name, note, jpeg)
        label = {"collected": "COLLECTED", "already_collected": "ALREADY COLLECTED - moving on",
                 "not_found": "NOT FOUND - giving up on it"}.get(status, status)
        self.cb.log(f"{label}: {name}" + (f" ({note})" if note else ""))
        if self.queue is None:
            self.cb.log("Objective finished - pausing agent.")
            self.set_paused(True)
            return
        self.queue.finish_active(status, note)
        if not self._activate_next():
            self.cb.log("All targets in the queue are finished - pausing agent.")
            self.set_paused(True)

    def _record_sightings(self, d: Decision, jpeg: bytes | None) -> bool:
        """Log pickups/trophies read from on-screen toasts. Returns True if the current target was
        among the pickups."""
        current = normalize(self.target.name) if self.target is not None else None
        hit_current = False
        for name in d.pickups_seen:
            key = normalize(name)
            if not key or key in self._seen_toasts:
                continue  # the same toast stays on screen for several frames
            if current is not None and key == current:
                hit_current = True
                continue
            self._seen_toasts.add(key)
            is_new = True
            queued = self.queue.match_pending(name) if self.queue is not None else None
            if self.store is not None:
                _, is_new = self.store.mark(name, "collected", how="incidental", uid=queued.uid if queued else "")
            if queued is not None:
                queued.status, queued.note = "collected", "picked up on the way"
                self.cb.queue_changed()
            if is_new:
                self.cb.log(f"Picked up on the way: {name}" + (" (it was queued - will skip it)" if queued else ""))
                if self.recorder is not None:
                    self.recorder.add("incidental", name, "noticed while doing something else", jpeg)
        for name in d.trophies_seen:
            key = "trophy " + normalize(name)
            if not normalize(name) or key in self._seen_toasts:
                continue
            self._seen_toasts.add(key)
            is_new = True
            if self.store is not None:
                _, is_new = self.store.mark(name, "unlocked", how="agent", kind="trophy")
            if is_new:
                self.cb.log(f"TROPHY / ACHIEVEMENT: {name}")
                if self.recorder is not None:
                    self.recorder.add("trophy", name, "", jpeg)
        return hit_current
