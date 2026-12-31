"""Leonida Autopilot - desktop monitor & control GUI (PySide6).

Run:  .venv\\Scripts\\python app.py
Credentials: pick the AI provider and paste its key in the AI tab (stored in the OS keyring);
ANTHROPIC_API_KEY or an `ant auth login` profile also work.
Global F12 = emergency release of every virtual controller input.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
import time

lazy import anthropic  # slow to load, and only needed with an AI
import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QIcon, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

import criminal_profile
import secrets_store
import ui
from agent import Agent, AgentConfig, Callbacks
from capture import CARD_PREFIX, BlackWatch, GlobalHotkey, make_capture
from ai_providers import PROVIDERS, price_known
from claude_brain import system_rules
from profiles import parse_combo
from controller import Controller, PadState
from copilot import Copilot, PlayerWatch
from crashlog import SessionLog
from goal_list import GoalList
from goals import EXAMPLES, Goal, NoAI, understand
from ign_scraper import Guide
from version import __version__
from footage import FootageRecorder
from missions import MissionQueue
from notes_dialog import NotesDialog
from progress import ProgressStore
from reports import SessionRecorder
from vision_gps import CompassTracker, GpsTracker, draw_overlay
from setup_check import Facts, first_start, note_first_start
from setup_dialog import SetupDialog
from window_ai import AiPart
from window_build import BuildPart
from window_games import GamesPart
from window_goals import GoalListPart
from window_guides import GuidesPart
from window_lab import LabPart
from window_pad import PadPart
from window_updates import UpdatesPart

log = logging.getLogger("leonida")
from paths import LOG_DIR  # noqa: E402 - per-OS data folder


class Bridge(QObject):
    """Thread -> GUI signals (Qt queues cross-thread emits onto the GUI thread)."""

    frame = Signal(QImage)
    log = Signal(str)
    stats = Signal(dict)
    stopped = Signal()
    guide_done = Signal(object, str)
    key_test = Signal(bool, str)
    hotkey = Signal()
    plan_done = Signal(object)
    plan_needs_ai = Signal(str)  # no Leonida guide covers the request: search and plan as usual
    guide_queue = Signal(object)  # PlanResult made from a Leonida guide
    notice = Signal(str, str)  # title, text
    models_done = Signal(list, str)
    lab_progress = Signal(str)
    lab_done = Signal(object, str)
    update_checked = Signal(object, str, bool)  # release or None, error, manual
    vision_checked = Signal(bool, str, object, str)  # ok, message, models, model checked
    update_staged = Signal(object, str, str)  # release, staged folder, error
    plan_progress = Signal(str)
    queue_changed = Signal()


PREVIEW_FPS = 20  # pictures per second while the agent does not run


class QtLogHandler(logging.Handler):
    def __init__(self, bridge: Bridge) -> None:
        super().__init__(logging.WARNING)
        self.bridge = bridge

    def emit(self, record: logging.LogRecord) -> None:
        self.bridge.log.emit(f"{record.levelname}: {record.getMessage()}")


def _k(n: int) -> str:
    return f"{n / 1_000_000:.1f}M" if n >= 1_000_000 else f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class MainWindow(BuildPart, GoalListPart, AiPart, GuidesPart, UpdatesPart, LabPart, GamesPart, PadPart, QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Leonida Autopilot")
        screen = QApplication.primaryScreen().availableGeometry()  # smaller than the display when Windows enlarges everything
        self.resize(min(1560, screen.width()), min(920, screen.height() - 32))  # 32: the title bar
        self.settings = QSettings("Leonida", "Autopilot")
        note_first_start(self.settings)
        self.bridge = Bridge()
        self.controller: Controller | None = None  # created at START, per the dry-run box
        self.player_watch: PlayerWatch | None = None  # notices the player's own controller during goals without AI
        self.copilot: Copilot | None = None  # the player's own controller, passed through the virtual pad
        self.agent: Agent | None = None
        self.guide: Guide | None = None
        self.store = ProgressStore()
        self.queue = MissionQueue.from_json(self.settings.value("queue", "") or "{}")
        self.recorder: SessionRecorder | None = None
        self._fetch_client: anthropic.Anthropic | None = None
        self.footage: FootageRecorder | None = None
        self._last_report = None
        self._last_preview = 0.0
        self._reflexes_t = 0.0
        self._test_n = 0  # another number: what is left of a controller test must not be pressed any more
        self._watched = True  # the window is on the screen; the agent's thread reads it
        self._state = "idle"

        self._preview_cap: WindowCapture | None = None
        self._preview_logged = None
        self._compass = CompassTracker()
        self._logpath = None
        self._open_logfile()
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._preview_tick)

        self._build_ui()
        self._name()
        self._wire()
        ui.style_title_bar(self)
        self._set_state("preview")
        self._start_preview()
        logging.getLogger().addHandler(QtLogHandler(self.bridge))
        if self.copilot_box.isChecked():
            self._start_copilot()

        self.hotkey = GlobalHotkey(self.bridge.hotkey.emit)
        if not self.hotkey.start():
            self._log("WARNING: could not install the global F12 hotkey - F12 works while Leonida has focus; "
                      "otherwise use the on-screen button.")
        # In-app F12 on every platform (the global hook covers other windows where the OS allows it).
        QShortcut(QKeySequence(Qt.Key.Key_F12), self, activated=self.on_emergency,
                  context=Qt.ShortcutContext.ApplicationShortcut)
        self._log("Dry run is ON by default: the agent watches and plans but sends no controller input.")
        prov = self._prov()
        if (prov != "custom" and not PROVIDERS[prov].local and secrets_store.load_key(prov) is None
                and not secrets_store.env_key_present(prov)):
            self.tabs.setCurrentWidget(self.claude_tab)
            self._log(f"WARNING: No {PROVIDERS[prov].name} key yet - paste it in the AI tab "
                      "(Claude is the default; OpenAI, Gemini, Hetzner or any OpenAI-compatible server also work).")

    def first_start(self) -> None:
        """Somebody who has never used Leonida sees the setup check once."""
        if first_start(self.settings):
            QTimer.singleShot(1500, self.on_check_setup)  # by then the picture is there, if there is one

    def on_check_setup(self) -> None:
        if self.agent is not None and self.agent.running:
            QMessageBox.information(self, "Check my setup", "Stop the agent first.")
            return
        if self._setup is None:
            self._setup = SetupDialog(self, self._setup_facts, self._to_controller_test)
            ui.style_title_bar(self._setup)
        self._setup.show()
        self._setup.raise_()
        self._setup.check()

    def _setup_facts(self) -> Facts:
        """What this window knows about the setup; setup_check looks up the rest."""
        cap = self._preview_cap
        frame = cap.grab() if cap is not None else None
        tracker = GpsTracker(self._vision()[0])
        if frame is not None:
            tracker.analyze(frame)
        prov = self._prov()
        return Facts(pad_type=self._pad_type(), pc_game=self._profile().captures_game_window,
                     card=self._source().startswith(CARD_PREFIX), titles=self._titles(), frame=frame,
                     capture_error=getattr(cap, "error", None) or "", minimap=tracker.shown,
                     own_pad_plugged=self.controller is not None and not self.controller.dry_run,
                     copilot=self.copilot is not None,
                     copilot_pads=tuple(p.name for p in self.copilot.pads) if self.copilot is not None else (),
                     provider=prov, provider_name=PROVIDERS[prov].name, local_ai=PROVIDERS[prov].local,
                     base_url=self.base_url.text().strip())

    def _to_controller_test(self) -> None:
        self.tabs.setCurrentIndex(self.tabs.indexOf(self.test_press_btn.parentWidget()))
        self.test_btn_pick.setCurrentText("START")
        self.test_press_btn.setFocus()
        self._log("Controller test: turn your own controller off, untick Dry run (below the tabs), then press \"Press once\" "
                  "next to Test input. The game's pause menu should open.")

    def _update_mode_pill(self) -> None:
        if self.dry_run.isChecked():
            self.mode_pill.set("dry run", "warn")
        else:
            self.mode_pill.set("live input", "danger")

    def _set_state(self, state: str) -> None:
        self._state = state
        kind = {"preview": "info", "running": "run", "paused": "warn", "e-stop": "danger"}.get(state, "")
        self.state_pill.set(state, kind)
    # --------------------------------------------------------------- actions
    @Slot(str)
    def _log(self, text: str) -> None:
        self.log_view.add(text)
        if self._logfile is not None:
            try:
                self._logfile.write(text)
            except OSError:
                self._logfile = None

    def on_clear_log(self) -> None:
        """Clear the on-screen log only; the session log file keeps the full history."""
        self.log_view.clear()
        if self._logfile is not None:
            try:
                self._logfile.write("--- on-screen log cleared ---")
            except OSError:
                self._logfile = None

    def _open_logfile(self) -> None:
        """Session log (same text as the on-screen log; never contains the API key)."""
        self._logfile = None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"session-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._logfile = SessionLog(path)
            self._logpath = path
        except OSError as exc:
            log.warning("Could not create log file: %s", exc)

    @Slot(str, str)
    def _on_notice(self, title: str, text: str) -> None:
        self._busy(False)
        self.guide_status.setText("No guide loaded" if self.guide is None else self.guide.title)
        QMessageBox.information(self, title, text)

    def _on_tab_changed(self) -> None:
        """While the Lab tab is open (and the agent is idle) the video view shows recorded frames."""
        if self.agent is not None:
            return
        if self.tabs.currentWidget() is self.lab_tab:
            self._preview_timer.stop()
            self._lab_show(self._lab_index())
        elif self._preview_cap is not None and not self._preview_timer.isActive():
            self._preview_timer.start(50)

    def _source(self) -> str:
        return self.source.currentData() or "window"

    def _saved_delay(self, prof) -> int:
        return self.settings.value(f"stream_delay/{prof.key}", prof.stream_delay_ms, type=int)

    def _on_max_fps(self) -> None:
        cap = self._preview_cap
        if self.agent is None and cap is not None and self.max_fps.value() != self._opened_fps:
            self._start_preview()

    def _live_settings(self) -> None:
        """These count at once, also for a run that is going on or paused."""
        if self.agent is not None:
            cfg = self.agent.cfg
            cfg.max_cost, cfg.keep_distance = self.max_cost.value(), self.keep_distance.isChecked()
            cfg.reflex_thrown, cfg.reflex_get_up = self.reflex_thrown.isChecked(), self.reflex_get_up.isChecked()
            cfg.reflex_over = self.reflex_over.isChecked()
            cfg.count_profile = self._counts_popups()
            cfg.cab_limit, cfg.cab_alone = self.cab_limit.value(), self.cab_alone.isChecked()
            cfg.save_slot, cfg.save_after = self.save_slot.text(), self.save_after.isChecked()
            cfg.stream_delay_s = self.stream_delay.value() / 1000

    def _on_source_changed(self, restart: bool = True) -> None:
        card = self._source().startswith(CARD_PREFIX)
        self.windows.setEnabled(not card)
        self.video_area.setEnabled(not card)
        if card:
            self.source_hint.setText("Reads the card directly - close Elgato Studio first (only one app can use "
                                     "the card). No viewer overlay can cover the picture.")
        else:
            if self._profile().captures_game_window:
                self.source_hint.setText("Captures the game window, even behind others. Use borderless or "
                                         "windowed mode.")
            else:
                self.source_hint.setText("Captures a window even when it is behind others (not minimised). Keep the "
                                         "mouse out of Elgato Studio - its overlay covers the minimap.")
        if restart and self.agent is None:
            self._start_preview()

    def _titles(self) -> tuple[str, ...]:
        return tuple(t.strip() for t in self.windows.text().split(",") if t.strip())

    # --------------------------------------------- preview (no Claude, no pad)
    def _start_preview(self) -> None:
        self._stop_preview()
        try:
            crop = self._parse_video_area()
        except ValueError as exc:
            self._log(str(exc))
            return
        self._preview_cap = make_capture(self._source(), self._titles(), crop=crop,
                                         game=self._profile().captures_game_window, fps=self.max_fps.value())
        self._opened_fps = self.max_fps.value()
        self._preview_cap.set_fps(PREVIEW_FPS)
        self._preview_logged = None
        self._preview_black, self._preview_dark = BlackWatch(), False
        self._preview_timer.start(50)

    def _stop_preview(self) -> None:
        self._preview_timer.stop()
        if self._preview_cap is not None:
            self._preview_cap.close()
            self._preview_cap = None

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._watched = not self.isMinimized()

    def _preview_tick(self) -> None:
        if not self._watched:
            return
        if self.tabs.currentWidget() is self.lab_tab:
            return  # the Lab shows recorded frames in the video view
        cap = self._preview_cap
        if cap is None:
            return
        frame = cap.grab()
        if frame is None:
            if self._preview_logged != "missing":
                self._preview_logged = "missing"
                self.capture_pill.set("no capture", "danger")
                if self._source().startswith(CARD_PREFIX):
                    msg = getattr(cap, "error", None) or "Waiting for the capture card…"
                else:
                    msg = (f"No window matching: {', '.join(self._titles())}\n\nOpen it and make sure it is not minimised."
                           if self._titles() else "No window title is set. Write one in the Capture tab, for example PS Remote Play.")
                self.video.set_message(msg)
            elif self._source().startswith(CARD_PREFIX) and getattr(cap, "error", None):
                self.video.set_message(cap.error)
            return
        if cap.crop is not None and self._preview_logged != (cap.source_name, cap.crop):
            self._preview_logged = (cap.source_name, cap.crop)
            area = ", ".join(f"{v:.3f}" for v in cap.crop)
            how = ("detected" if cap.crop_detected else "whole game window" if getattr(cap, "game", False)
               else "not detected - using full window")
            self.capture_pill.set(cap.source_name, "ok")
            self._log(f"Preview: '{cap.source_name}' via {cap.backend}; video area {area} ({how})")
        self._last_raw_frame = frame
        dark = self._preview_black.black(frame, time.monotonic())
        if dark != self._preview_dark:
            self._preview_dark = dark
            self.capture_pill.set("black picture" if dark else cap.source_name, "warn" if dark else "ok")
            if dark:
                self._log(f"'{cap.source_name}' has given a black picture for a while. Is the game shown there? "
                          "Otherwise choose another source in the Capture tab.")
        minimap_cfg, compass_cfg = self._vision()
        reading = GpsTracker(minimap_cfg).analyze(frame)
        compass = CompassTracker(compass_cfg).analyze(frame)
        self._show_gps(reading.found, reading.error, compass.found, compass.error)
        self.t_action.set("Preview", "press Start to run the agent", ui.INFO)
        self.pad_view.set_state(PadState(), False)
        self._emit_frame(draw_overlay(frame, reading, compass if compass_cfg.enabled else None))

    @staticmethod
    def _side(err: float) -> str:
        return f"{'left' if err < 0 else 'right'} {abs(err):.2f}" if abs(err) > 0.05 else "ahead"

    def _show_gps(self, route: bool, route_err: float, compass: bool, compass_err: float) -> None:
        if route:
            sub = f"route {self._side(route_err)}" + (f" · pin {self._side(compass_err)}" if compass else "")
            self.t_gps.set("Route", sub, ui.ACCENT)
        elif compass:
            self.t_gps.set("Compass", f"pin {self._side(compass_err)} · no route line", ui.INFO)
        else:
            self.t_gps.set("No target", "set a waypoint on the map", ui.MUTED)

    def _simple_goal(self) -> Goal | None:
        """The goal when fixed rules can reach it, without the AI. A queue always needs the AI."""
        if any(not t.finished for t in self.queue.targets):
            return None
        return understand(self.objective.text(), self._game())

    def _show_no_ai(self, _text: str = "") -> None:
        self.no_ai.setVisible(self._simple_goal() is not None)

    def on_start(self, goals: GoalList | None = None) -> None:
        """``goals``: the list from the tab "Goals" instead of the objective or the queue."""
        if self.agent and self.agent.running:  # resume from pause / e-stop
            self.agent.set_paused(False)
            self._set_state("running")
            self._log("Resumed.")
            return
        use_queue = goals is None and any(not t.finished for t in self.queue.targets)
        objective = self.objective.text().strip()
        if use_queue:
            objective = next(t for t in self.queue.targets if not t.finished).objective
        if goals is not None:
            objective = goals.step.text
        if not objective:
            QMessageBox.warning(self, "Objective", "Enter an objective first.")
            return
        try:
            roi = self._parse_roi()
            video_area = self._parse_video_area()
        except ValueError as exc:
            QMessageBox.warning(self, "Settings", str(exc))
            return
        if video_area is None and self._preview_cap is not None and self._preview_cap.crop_detected:
            video_area = self._preview_cap.crop  # reuse what the preview detected
        try:
            combo = parse_combo(self.combo.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Autodrive sequence", str(exc))
            self.tabs.setCurrentIndex(self.tabs.indexOf(self.combo.parentWidget()))
            return
        prof = self._profile()
        open_map = self.open_map_btn.currentText()
        game = self._game()
        hud = self._hud(game)
        minimap_cfg, compass_cfg = game.vision(roi, hud)
        cfg = AgentConfig(objective=objective, window_titles=self._titles(), video_crop=video_area,
                          source=self._source(), game_window=prof.captures_game_window,
                          open_map_button=open_map, autodrive_combo=tuple(combo),
                          planner_interval_s=self.interval.value(), minimap=minimap_cfg, compass=compass_cfg,
                          stick_dead_zone=game.stick_dead_zone,
                          autodrive_available=game.has_autodrive, autodrive_bars=game.autodrive_bars,
                          autodrive_faster=game.autodrive_faster,
                          struggle_button=game.struggle_button, wheelie=game.wheelie,
                          run_button=game.run_button, scan=game.scan, couple=game.couple, workout=game.workout,
                          autodrive_long=self.autodrive_long.isChecked(),
                          max_fps=self.max_fps.value(), stream_delay_s=self.stream_delay.value() / 1000,
                          keep_distance=self.keep_distance.isChecked(), game=game.search_name, platform=str(self.platform.currentData()),
                          save_calls=self.save_calls.isChecked(), max_cost=self.max_cost.value(),
                          reflex_thrown=self.reflex_thrown.isChecked(), reflex_get_up=self.reflex_get_up.isChecked(),
                          reflex_over=self.reflex_over.isChecked(), count_profile=self._counts_popups(),
                          cab_limit=self.cab_limit.value(), cab_alone=self.cab_alone.isChecked(),
                          still_s=60.0 * self.gl_still.value(), pictures_mb=self.gl_pictures.value(),
                          save_slot=self.save_slot.text(), save_after=self.save_after.isChecked(),
                          repeat_learned=self.use_learned.isChecked())
        bcfg = self._behaviour()
        for ch in bcfg.characters:
            if ch.switch_combo:
                try:
                    parse_combo(ch.switch_combo)
                except ValueError as exc:
                    QMessageBox.warning(self, "Characters", f"Switch sequence for {ch.name}: {exc}")
                    self.tabs.setCurrentWidget(self.behaviour_tab)
                    return
        self._watch_player(not self.dry_run.isChecked() and (goals is not None or self._simple_goal() is not None))
        if not self.dry_run.isChecked() and not self._pad_ready_or_dry_ok():
            return
        rules = system_rules(prof.button_legend, open_map, self.combo.text().strip(),
                             game_name=game.name, game_context=game.ai_context(),
                             behaviour=bcfg.prompt_section(), couple=game.couple, workout=game.workout)
        prov = self._prov()
        info = PROVIDERS[prov]
        m = info.model(self._model_id())
        goal = self._simple_goal() if goals is None else goals.goal(game)
        if goal is None and m is not None and not m.vision:
            QMessageBox.warning(self, "Model", f"{m.id} is text only: it can plan achievements but cannot see "
                                "the screen. Pick a model with vision in the AI tab to drive.")
            self.tabs.setCurrentWidget(self.claude_tab)
            return
        missing = "" if goals is not None else self._nothing_says_where(next(t for t in self.queue.targets if not t.finished) if use_queue else None,
                                           objective, game.search_name)
        if missing and QMessageBox.question(
                self, "Where is it?", f"{missing}\n\nThe AI would search the map blindly, and every look costs a call. "
                "Load a guide for it (Find guides or Paste guide), or add where it is to the objective.\n\n"
                "Start anyway?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        if goal is None and prov == "claude" and secrets_store.load_key() is None and not secrets_store.env_key_present():
            box = QMessageBox(QMessageBox.Icon.Information, "Claude API key",
                              "No Claude API key is saved yet.\n\nPaste one in the AI tab "
                              f"(Get a key ↗ opens the Anthropic Console).\n\n{EXAMPLES}", parent=self)
            add = box.addButton("Add key", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Continue anyway", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is add:
                self.tabs.setCurrentWidget(self.claude_tab)
                self.key_edit.setFocus()
                return
        brain = NoAI() if goal is not None else self._make_brain(rules)
        if brain is None:
            return
        self._end_test()
        self._save_settings()
        # Hand the open preview capture to the agent: a capture card can only be opened once.
        cap, self._preview_cap = self._preview_cap, None
        self._stop_preview()
        pad = self._ensure_controller()
        if not pad.dry_run:
            self._focus_input_window()
        self.dry_run.setEnabled(False)  # mode is fixed while the agent runs
        cb = Callbacks(frame=self._emit_frame, watched=lambda: self._watched, log=self.bridge.log.emit, stats=self.bridge.stats.emit,
                       stopped=self.bridge.stopped.emit, queue_changed=self.bridge.queue_changed.emit)
        self.store.load()
        self._fetch_client = self._claude_client()
        self.recorder = SessionRecorder(title="List of goals" if goals is not None else
                                        self.queue.title if use_queue and self.queue.title else objective,
                                        model="no AI" if goal is not None else f"{PROVIDERS[prov].name}: {brain.model}", dry_run=pad.dry_run,
                                        currency=getattr(brain, "currency", "$"))
        if self.guide is not None:
            self.recorder.add_guide(self.guide.title, self.guide.url)
        self.footage = None
        if self.record_footage.isChecked() and goal is None:  # it keeps what the AI was asked
            try:
                self.footage = FootageRecorder({
                    "provider": prov, "model": brain.model, "effort": brain.effort, "rules": rules,
                    "objective": self.queue.title if use_queue and self.queue.title else objective,
                    "platform": prof.key, "game": game.key, "pad_type": self._pad_type(), "dry_run": pad.dry_run,
                    "minimap_roi": list(roi), "video_area": list(video_area) if video_area else None,
                    "hud": json.loads(hud.to_json())})
                self._log(f"Recording footage for the Lab -> {self.footage.folder}")
            except OSError as exc:
                self._log(f"Could not start recording footage: {exc}")
        self.agent = Agent(cfg, pad, brain, self.guide, cb, capture=cap,
                           queue=self.queue if use_queue else None, store=self.store, recorder=self.recorder,
                           learned=self.learned,
                           guide_loader=self._load_guides, footage=self.footage, behaviour=bcfg,
                           copilot=self.copilot or self.player_watch, goal=goal, goals=goals, understand=lambda text: understand(text, game))
        self._live_behaviour = bcfg
        on = [r.label.lower() for r in bcfg.enabled_care()] + (["polite"] if bcfg.polite else []) + (
            ["de-escalate"] if bcfg.defuse else [])
        if on:
            self._log("Behaviour: " + ", ".join(on))
        if self.guide is None and not use_queue and goal is None:
            self._log("No guide loaded - Claude will rely on the screen and objective only.")
            if "guide" in objective.lower():
                self._log("WARNING: the objective mentions a guide, but none is loaded, so the AI does not know "
                          "where the item is and can only search the map blindly. Load one first: Mission tab "
                          "-> Find guides, or paste its address under Guide and press Fetch.")
        what = f"the list of {len(goals.steps)} goals" if goals is not None else f"queue '{self.queue.title or 'targets'}' ({len(self.queue)} targets)" if use_queue else f"'{objective}'"
        self._log(f"START: {what} without AI, by fixed rules" if goal is not None else
                  f"START: {what} with {brain.model} (effort {brain.effort})")
        if goal is None and cfg.max_cost > 0 and not info.local and not price_known(prov, brain.model):
            self._log(f"WARNING: The price of {brain.model} is not known, so \"Spend at most\" cannot stop this run. Look at "
                      "the costs on the provider's page.")
        self._refresh_queue()
        self.agent.start()
        if self.agent is None:  # nothing left to do: start() already reported stopped
            return
        self._set_state("running")
        self.start_btn.setText("Resume")
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)

    def on_pause(self) -> None:
        if not self.agent:
            return
        self.agent.set_paused(True)
        self._set_state("paused")
        self._log("Paused - controller released. Press Resume to continue.")

    def on_stop(self) -> None:
        if self.agent:
            self.agent.stop()
        self._release()

    @Slot()
    def on_emergency(self) -> None:
        self._end_test()
        self._release()
        if self.agent:
            self.agent.emergency()
            self._set_state("e-stop")
        self._log("EMERGENCY RELEASE - all axes, triggers and buttons zeroed. Agent halted (Resume to continue).")

    @Slot()
    def on_agent_stopped(self) -> None:
        self._watch_player(False)
        if self.unplug_after_run.isChecked():
            self._unplug_pad()
        else:
            self._release()
            if self.controller is not None and not self.controller.dry_run:
                self._log("The virtual controller stays connected (no buttons held). Press Unplug controller "
                          "under Controls when you want to play with your own controller.")
        self._goals_stopped()
        self.agent = None
        live = getattr(self, "_live_behaviour", None)
        if live is not None and live.current_character:  # switches made during the run
            self.bh_current.setCurrentText(live.current_character)
            self._live_behaviour = None
        self._show_learned()
        if self.recorder is not None:
            try:
                self._last_report = self.recorder.write(self.store)
                c = self.recorder.counts()
                self._log(f"Session report: {c.get('collected', 0)} collected, {c.get('already_collected', 0)} "
                          f"already had, {c.get('incidental', 0)} picked up on the way, {c.get('trophy', 0)} "
                          f"trophies -> {self._last_report}")
            except OSError as exc:
                self._log(f"Could not write the session report: {exc}")
            self.recorder = None
        if self.footage is not None:
            self._log(f"Footage: {self.footage.count} frames ({self.footage.bytes_written / 1e6:.1f} MB) saved - "
                      "open the Lab tab to label them or replay them against other models.")
            self.footage = None
            self._refresh_recordings()
        self._refresh_queue()
        self._show_goals()
        self._save_settings()
        self.dry_run.setEnabled(True)
        self.start_btn.setText("Start")
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self._set_state("preview")
        self._start_preview()

    # ---------------------------------------------------------------- frames
    def _emit_frame(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        if now - self._last_preview < 1 / 30:  # cap preview at 30 fps
            return
        self._last_preview = now
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.bridge.frame.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())

    def _learned_count(self) -> int:
        return self.learned.count() if self.learned is not None else 0

    def on_notes(self) -> None:
        game = self._game()
        if self.learned is not None:
            NotesDialog(self.learned, game.search_name, game.name, self).exec()
            self._show_learned()

    def _show_learned(self) -> None:
        n = self._learned_count()
        self.forget_btn.setEnabled(n > 0)
        self.forget_btn.setToolTip(f"Delete the {n} learned step(s) and note(s) from this PC" if n else "Nothing learned yet")

    def on_forget_learned(self) -> None:
        n = self._learned_count()
        if n and QMessageBox.question(self, "Learned steps", f"Forget all {n} learned step(s) and note(s)? Your own notes stay. Leonida will ask the "
                                      "AI for them again.") == QMessageBox.StandardButton.Yes:
            self.learned.clear()
        self._show_learned()

    @Slot(QImage)
    def on_frame(self, img: QImage) -> None:
        self.video.set_image(img)

    @Slot(dict)
    def on_stats(self, s: dict) -> None:
        if s.get("reflexes") and self._logfile is not None and time.monotonic() - self._reflexes_t > 10.0:
            self._reflexes_t = time.monotonic()
            try:
                self._logfile.write(s["reflexes"])  # only in the file: nobody could read the window's log otherwise
            except OSError:
                self._logfile = None
        action = s["action"]
        color = {"follow_gps": ui.ACCENT, "sprint": ui.ACCENT, "walk": ui.ACCENT, "approach": ui.ACCENT, "wait": ui.MUTED, "complete": ui.SUCCESS,
                 "PAUSED": ui.WARN, "E-STOP": ui.DANGER}.get(action.split(" ")[0], ui.VIOLET)
        delay = "" if s.get("delay") is None else f" · pad after {s['delay'] * 1000:.0f} ms"
        self.t_action.set(action.replace("_", " "), f"{s['fps']:.0f} fps · motion {s['stuck_diff']:.1f}{delay}", color)
        self._show_gps(s["gps"], s["err"], s["compass"], s["compass_err"])
        if s["planner_busy"]:
            self.t_claude.set(f"{s['calls']} calls", "thinking…", ui.INFO)
        else:
            self.t_claude.set(f"{s['calls']} calls", f"{_k(s['in'])} in · {_k(s['out'])} out"
                              + (f" · {s['saved']} saved" if s.get("saved") else ""))
        self.t_cost.set(f"{s.get('currency', '$')}{s['cost']:.3f}", f"{_k(s['cache_read'])} cached")
        live = self.controller is not None and not self.controller.dry_run
        self.pad_view.set_state(s["pad"], live)
        self.capture_pill.set("capturing", "ok")

    # ------------------------------------------------------------- shutdown
    def _save_settings(self) -> None:
        self.settings.setValue("pad_unplug_after_run", self.unplug_after_run.isChecked())
        self.settings.setValue("copilot", self.copilot_box.isChecked())
        self.settings.setValue("copilot_pad", self.copilot_pick.currentText())
        self.settings.setValue("copilot_idle", self.copilot_idle.value())
        for k, v in (("objective", self.objective.text()), ("url", self.url.text()),
                     ("windows", self.windows.text()), ("provider", self._prov()),
                     (f"model/{self._prov()}", self._model_id()), (f"base_url/{self._prov()}", self.base_url.text().strip()),
                     ("effort", self.effort.currentText()), ("interval", self.interval.value()),
                     ("save_calls", self.save_calls.isChecked()), ("max_cost", self.max_cost.value()), ("use_learned", self.use_learned.isChecked()),
                     (f"roi/{self._game().key}", self.roi.text()),
                     ("video_area", self.video_area.text()), ("platform", self.platform.currentData()), ("game", self.game.currentData()),
                     ("source", self._source()), ("open_map", self.open_map_btn.currentText()), ("pad_type", self._pad_type()),
                     ("autodrive_combo", self.combo.text()), ("autodrive_long", self.autodrive_long.isChecked()),
                     ("max_fps", self.max_fps.value()), (f"stream_delay/{self._delay_for}", self.stream_delay.value()), ("keep_distance", self.keep_distance.isChecked()), ("achievement", self.achievement.text()),
                     ("reflex_thrown", self.reflex_thrown.isChecked()), ("reflex_get_up", self.reflex_get_up.isChecked()),
                     ("reflex_over", self.reflex_over.isChecked()),
                     ("cab_limit", self.cab_limit.value()), ("cab_alone", self.cab_alone.isChecked()),
                     ("save_slot", self.save_slot.text()), ("save_after", self.save_after.isChecked()),
                     ("queue", self.queue.to_json()), ("record_footage", self.record_footage.isChecked()), ("behaviour", self._behaviour().to_json())):
            self.settings.setValue(k, v)

    def closeEvent(self, event) -> None:
        try:
            self._save_settings()
            self._stop_preview()
            if self.agent:
                self.agent.stop()
            self._stop_copilot()
            self._watch_player(False)
            self.hotkey.stop()
        finally:
            if self.controller is not None:
                self.controller.close()
            if self.learned is not None:
                self.learned.close()
                self.learned = None
            if self._logfile is not None:
                self._logfile.close()
                self._logfile = None
        super().closeEvent(event)


def self_test() -> dict[str, str]:
    """Load every part a build must bundle; no network, no AI calls, no controller input."""
    import importlib
    results: dict[str, str] = {}

    def check(name: str, fn) -> None:
        try:
            out = fn()
            results[name] = "ok" + (f" ({out})" if out else "")
        except Exception as exc:  # noqa: BLE001 - report everything
            results[name] = f"FAIL {exc!r}"[:300]

    plat = ("windows_capture",) if sys.platform == "win32" else ("Xlib.display", "libevdev")
    if sys.platform != "win32":  # pynput only imports with a live X display
        if os.environ.get("DISPLAY"):
            check("pynput (X11 F12 listener)", lambda: importlib.import_module("pynput.keyboard") and "")
        else:
            results["pynput (X11 F12 listener)"] = "ok (not checked: no X display)"
    for mod in ("anthropic", "openai", "google.genai", "httpx2", "pydantic", "cv2", "numpy", "lxml.etree", "bs4",
                "mss", *plat, "cv2_enumerate_cameras", "capture", "lab", "footage", "updater", "copilot"):
        check(mod, lambda m=mod: getattr(importlib.import_module(m), "__version__", ""))

    def sdl() -> str:  # the co-pilot needs the bundled SDL2 library to load
        from copilot import SdlPadReader
        reader = SdlPadReader()
        n = len(reader.pads())
        reader.shutdown()
        return f"SDL2 loaded, {n} controller(s)"
    check("SDL2 (co-pilot)", sdl)

    def place_list() -> str:
        from places import load
        n = len(load())
        if not n:
            raise RuntimeError("assets/gta_vi_places.json is missing or damaged")
        return f"{n} places"
    check("GTA VI place list", place_list)
    check("Criminal profile", lambda: f"{len(criminal_profile.facts()['events'])} things that move it")

    def car_recognition() -> str:
        import numpy as np
        from traffic import Detector
        Detector()(np.zeros((576, 1024, 3), np.uint8))
        return "model loaded"
    check("Car recognition", car_recognition)
    if sys.platform == "win32":
        def vigem() -> str:
            # The build must bundle and load ViGEmClient.dll; whether the ViGEmBus driver is installed
            # is this PC's business (importing vgamepad connects to it), so it is reported, not required.
            import ctypes
            import importlib.util
            spec = importlib.util.find_spec("vgamepad")
            base = Path(next(iter(spec.submodule_search_locations)))
            arch = "x64" if sys.maxsize > 2**32 else "x86"
            ctypes.WinDLL(str(base / "win" / "vigem" / "client" / arch / "ViGEmClient.dll"))
            try:
                importlib.import_module("vgamepad")
                return "driver connected"
            except Exception as exc:  # noqa: BLE001
                return "ViGEmBus driver not installed" if "BUS_NOT_FOUND" in str(exc) else f"driver: {exc}"
        check("vgamepad (ViGEmClient.dll)", vigem)
    else:
        check("vgamepad (uinput backend)", lambda: importlib.import_module("vgamepad") and "")
    check("keyring backend", lambda: type(__import__("keyring").get_keyring()).__name__)
    check("guide parser", lambda: len(__import__("ign_scraper").parse_guide(
        "<article><h2>X</h2><p>" + "text " * 60 + "</p></article>", "https://www.ign.com/x").sections))
    check("tls certificates", lambda: __import__("ssl").create_default_context() and "")
    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import crashlog
    crashlog.install(LOG_DIR)
    testing = "--self-test" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName("Leonida Autopilot")
    app.setWindowIcon(QIcon(str(ui.ASSETS / "leonida.ico")))
    ui.apply_theme(app)
    win = MainWindow()
    win.show()
    if not testing:
        win.first_start()
        QTimer.singleShot(1500, win.warm_up)
    watchdog = crashlog.FreezeWatchdog()  # writes every thread's stack to crash.log if the window hangs
    beat = QTimer()
    beat.timeout.connect(watchdog.beat)
    beat.start(500)
    watchdog.start()
    if testing:
        # Show the window briefly, then report what loaded and exit (used to verify packaged builds).
        def finish() -> None:
            res = self_test()
            res["main window"] = "ok" if win.isVisible() else "FAIL not visible"
            report = LOG_DIR / "self-test.json"
            report.write_text(json.dumps({"version": __version__, "frozen": bool(getattr(sys, "frozen", False)),
                                          "results": res}, indent=2), encoding="utf-8")
            failed = [k for k, v in res.items() if not v.startswith("ok")]
            win.close()
            app.exit(1 if failed else 0)
        QTimer.singleShot(2500, finish)
    try:
        return app.exec()
    finally:
        win._release()


if __name__ == "__main__":
    sys.exit(main())
