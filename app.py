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
import threading
import time

import anthropic
import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout,
    QScrollArea, QSlider,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox, QPushButton, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

import secrets_store
import ui
from autodrive import GTA_VI_COMBO, OLD_COMBO, ROLL_GAS, combo_text, press_plan
from achievement_planner import PlanResult, plan_achievement, plan_from_guide, plan_without_ai
from agent import Agent, AgentConfig, Callbacks
from capture import CARD_PREFIX, KEY_STORE_NAME, MAX_FPS, GlobalHotkey, list_capture_devices, make_capture
from ai_providers import (DEFAULT_PROVIDER, EFFORTS, PROVIDERS, list_models, make_brain, model_label, price_known,
                          verify_key)
from claude_brain import DEFAULT_MODEL, Action, estimate_cost, system_rules
from controller import BUTTONS, pad_choices
from profiles import (DEFAULT_GAME, DEFAULT_PLATFORM, GAME_PROFILES, PLATFORM_PROFILES, all_games, game_profile,
                      parse_combo, set_custom_games,
                      platform_profile, window_titles_for)
from controller import PAD_LABELS, Controller, PadState
from copilot import Copilot
from crashlog import SessionLog
from goals import EXAMPLES, Goal, NoAI, understand
import capture
from guide_finder import GuideHit, fetch_many, find_guides, find_guides_openai, find_leonida_guide
from guide_sources import SOURCES
from ign_scraper import Guide, GuideError, combine_guides, fetch_guide, guide_from_clipboard
import lab as labmod
import updater
from about import AboutDialog
from version import AUTHOR, __version__
from behaviours import BehaviourConfig
from footage import FootageRecorder, Label, Recording, list_recordings, split_list
from hazards import HAZARD_KINDS
from leonida_guides import same_game
from missions import MissionQueue, Target
from ign_scraper import covers, numbered_item
from learned import FAILED, open_steps
from notes_dialog import NotesDialog
from places import place_notes
from progress import ProgressStore
from reports import REPORTS_DIR, SessionRecorder, progress_report
from vision_gps import CompassTracker, GpsTracker, MinimapConfig, draw_overlay
from calibration import HudOverrides
import custom_games
from setup_check import Facts, first_start, note_first_start
from setup_dialog import SetupDialog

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


def _button(text: str, kind: str, height: int = 46) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(kind)
    b.setMinimumHeight(height)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def _form() -> QFormLayout:
    f = QFormLayout()
    f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    f.setHorizontalSpacing(14)
    f.setVerticalSpacing(10)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return f


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Leonida Autopilot")
        self.resize(1560, 920)
        self.settings = QSettings("Leonida", "Autopilot")
        note_first_start(self.settings)
        self.bridge = Bridge()
        self.controller: Controller | None = None  # created at START, per the dry-run box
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

    # ----------------------------------------------------------- controller
    def _release(self) -> None:
        if self.controller is not None:
            self.controller.release_all()

    def _unplug_pad(self) -> None:
        """Unplug the virtual controller so the user's own controller is the only one again. A second pad
        left plugged in makes the console ask "who is playing" (Add player / L1+R1 to join in) and the
        two fight over the game."""
        pad, self.controller = self.controller, None
        if pad is None:
            return
        live = not pad.dry_run
        pad.close()
        if live:
            self._log(f"Unplugged the virtual {PAD_LABELS.get(pad.pad_type, pad.pad_type)} pad - your own "
                      "controller can take over (press its PS button if the console asks who is playing).")

    def _ensure_controller(self) -> Controller:
        want_dry = self.dry_run.isChecked()
        pad_type = self._pad_type()
        if (self.controller is None or self.controller.dry_run != want_dry or self.controller.lost
                or self.controller.pad_type != pad_type):
            if self.controller is not None:
                self.controller.close()
            if self.copilot is not None and not want_dry:
                self.copilot.expect_virtual_pad()  # never read Leonida's own pad back as "the player"
            self.controller = Controller(dry_run=want_dry, pad_type=pad_type)
            if self.controller.dry_run:
                why = "" if want_dry else f" ({self.controller.error})"
                self._log(f"Controller: DRY RUN - no inputs will be sent{why}.")
                if self.controller.hint:
                    self._log("FIX: " + self.controller.hint)
            else:
                self._log(f"Controller: LIVE virtual {PAD_LABELS.get(pad_type, pad_type)} pad connected.")
        return self.controller

    # -------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 14, 20, 20)
        outer.setSpacing(14)

        # Header
        header = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {ui.ACCENT}; font-size: 16pt;")
        title = QLabel("Leonida Autopilot")
        title.setObjectName("appTitle")
        subtitle = QLabel(f"Vision-guided controller agent  ·  v{__version__}  ·  by {AUTHOR}")
        subtitle.setObjectName("appSubtitle")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addWidget(dot)
        header.addSpacing(6)
        header.addLayout(titles)
        header.addStretch(1)
        self.state_pill = ui.Pill("idle")
        self.mode_pill = ui.Pill("dry run", "warn")
        self.capture_pill = ui.Pill("no capture", "")
        for p in (self.capture_pill, self.mode_pill, self.state_pill):
            header.addWidget(p)
            header.addSpacing(6)
        self.about_btn = _button("About", "ghost", 30)
        self.about_btn.setToolTip(f"Made by {AUTHOR} · version, links and updates")
        self.setup_btn = _button("Check my setup", "ghost", 30)
        self.setup_btn.setToolTip("Is everything there that Leonida needs? Looks at the controller program, the picture, "
                                  "the minimap and the AI, and says how to fix what is missing. Presses nothing.")
        header.addSpacing(4)
        header.addWidget(self.setup_btn)
        header.addWidget(self.about_btn)
        outer.addLayout(header)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(14)
        outer.addWidget(split, 1)

        # ---- left: video + stat tiles
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(14)
        self.video = ui.VideoView()
        ll.addWidget(self.video, 1)

        tiles = QGridLayout()
        tiles.setHorizontalSpacing(12)
        self.t_action = ui.StatTile("Action", "-")
        self.t_gps = ui.StatTile("Navigation", "-")
        self.t_claude = ui.StatTile("AI", "0 calls")
        self.t_cost = ui.StatTile("Spend (est.)", "$0.000")
        for i, t in enumerate((self.t_action, self.t_gps, self.t_claude, self.t_cost)):
            tiles.addWidget(t, 0, i)
        pad_card = ui.Card("Virtual controller", margins=12)
        pad_card.body.setSpacing(6)
        self.pad_view = ui.PadView()
        pad_card.body.addWidget(self.pad_view)
        pad_card.setFixedHeight(ui.TILE_HEIGHT)
        tiles.addWidget(pad_card, 0, 4)
        for c in range(4):
            tiles.setColumnStretch(c, 1)
        ll.addLayout(tiles)
        split.addWidget(left)

        # ---- right: settings tabs, controls, log
        right = QWidget()
        right.setMinimumWidth(440)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(14)

        cfg_card = ui.Card(margins=14)
        tabs = self.tabs = QTabWidget()
        cfg_card.body.addWidget(tabs)

        mission = QWidget()
        mf = _form()
        mission.setLayout(mf)
        self.objective = QLineEdit(self.settings.value("objective", ""))  # empty at first: Start costs AI calls
        self.objective.setPlaceholderText("e.g. Go to the nearest gym")
        self.objective.setToolTip("What should the agent achieve?")
        self.no_ai = QLabel("no AI needed")
        self.no_ai.setObjectName("hint")
        self.no_ai.setToolTip("Leonida reaches this goal by fixed rules: no key, no costs. "
                              "When it cannot, it stops and says why.")
        self.no_ai.hide()
        self.objective.textChanged.connect(self._show_no_ai)
        self.url = QLineEdit(self.settings.value("url", ""))
        self.url.setPlaceholderText("https://www.ign.com/wikis/...")
        self.fetch_btn = _button("Fetch", "", 36)
        self.paste_guide_btn = _button("Paste guide", "", 36)
        self.paste_guide_btn.setToolTip("For sites Leonida cannot read (e.g. IGN): open the guide in your own "
                                        "browser, press Ctrl+A then Ctrl+C, then press this. The page address "
                                        "in the box is kept as the guide's source.")
        self.find_btn = _button("Find guides", "", 36)
        self.find_btn.setToolTip("Search " + ", ".join(s.name for s in SOURCES[:8]) + " and more for the "
                                 "objective, and load the best matches. Leonida guides on E-Arena are checked first, for "
                                 "free; otherwise it costs one Claude call + a few web searches.")
        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        url_row.addWidget(self.url, 1)
        url_row.addWidget(self.fetch_btn)
        url_row.addWidget(self.paste_guide_btn)
        # "Find guides" searches by the objective, so it sits on that row (like "Plan it" beside the
        # achievement); four controls on one row clipped every label in the ~470 px panel.
        obj_row = QHBoxLayout()
        obj_row.setSpacing(8)
        obj_row.addWidget(self.objective, 1)
        obj_row.addWidget(self.no_ai)
        obj_row.addWidget(self.find_btn)
        self.guide_status = QLabel("No guide loaded")
        self.guide_status.setObjectName("hint")
        self.guide_status.setWordWrap(True)
        self.achievement = QLineEdit(self.settings.value("achievement", ""))
        self.achievement.setPlaceholderText("Get me this achievement… e.g. a trophy name or 'all Letter Scraps'")
        self.plan_btn = _button("Plan it", "", 36)
        self.plan_btn.setToolTip("Finds guides for it, reads them and fills the queue with one step per "
                                 "item/step. Items in your records are skipped automatically. A Leonida guide from "
                                 "E-Arena fills the queue directly, without an AI call.")
        ach_row = QHBoxLayout()
        ach_row.setSpacing(8)
        ach_row.addWidget(self.achievement, 1)
        ach_row.addWidget(self.plan_btn)
        self.queue_list = QListWidget()
        self.queue_list.setMinimumHeight(96)
        self.queue_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.queue_list.setToolTip("Targets the agent works through in order. ✓ collected · ↷ already had it "
                                   "· ✗ not found · ▶ current")
        self.q_add_btn = _button("+ Add", "", 30)
        self.q_add_btn.setToolTip("Add the Objective above (and the loaded guide) to the queue")
        self.q_have_btn = _button("Have it", "", 30)
        self.q_have_btn.setToolTip("Mark the selected targets as already collected (saved to your records)")
        self.q_reset_btn = _button("Retry", "", 30)
        self.q_reset_btn.setToolTip("Set the selected targets back to pending")
        self.q_remove_btn = _button("Remove", "", 30)
        self.q_clear_btn = _button("Clear", "", 30)
        q_row = QHBoxLayout()
        q_row.setSpacing(6)
        for b in (self.q_add_btn, self.q_have_btn, self.q_reset_btn, self.q_remove_btn, self.q_clear_btn):
            b.setStyleSheet("padding: 4px 6px;")
            q_row.addWidget(b)
        self.queue_status = QLabel()
        self.queue_status.setObjectName("hint")
        self.queue_status.setWordWrap(True)
        mf.addRow("Achievement", ach_row)
        mf.addRow("Objective", obj_row)
        mf.addRow("Guide", url_row)
        mf.addRow("", self.guide_status)
        mf.addRow("Queue", self.queue_list)
        mf.addRow("", q_row)
        mf.addRow("", self.queue_status)
        tabs.addTab(mission, "Mission")

        setup = QWidget()
        sf = _form()
        setup.setLayout(sf)
        self.platform = QComboBox()
        for prof in PLATFORM_PROFILES.values():
            self.platform.addItem(prof.name, prof.key)
        self.platform.setCurrentIndex(max(0, self.platform.findData(self.settings.value("platform", DEFAULT_PLATFORM))))
        games, self._game_problems = custom_games.load_games()
        set_custom_games(games)
        self.game = QComboBox()
        self._add_game_items()
        self.game.setCurrentIndex(max(0, self.game.findData(self.settings.value("game", DEFAULT_GAME))))
        game_btns = QHBoxLayout()
        game_btns.setSpacing(6)
        self.game_buttons = {}
        for key, text, tip, slot in (
                ("add", "Add…", "Add a game of your own: window, controls, notes for the AI", self.on_add_game),
                ("edit", "Edit…", "Change a game you added or imported", self.on_edit_game),
                ("import", "Import…", "Add a game from a .leonida-game.json file someone shared", self.on_import_game),
                ("export", "Export…", "Save this game with your calibration as a file to share", self.on_export_game),
                ("delete", "Delete", "Remove a game you added or imported", self.on_delete_game)):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setStyleSheet("padding: 5px 10px; font-weight: 500;")
            b.clicked.connect(slot)
            self.game_buttons[key] = b
            game_btns.addWidget(b)
        game_btns.addStretch(1)
        self.game.setToolTip("Game-specific window matches, map/autodrive controls and HUD notes for the AI")
        self.source = QComboBox()
        self.source.addItem("Viewer / game window", "window")
        for name in list_capture_devices():
            self.source.addItem(f"Capture device: {name}", CARD_PREFIX + name)
        saved_src = self.settings.value("source", "window")
        self.source.setCurrentIndex(max(0, self.source.findData(saved_src)))
        self.source_hint = QLabel()
        self.source_hint.setObjectName("hint")
        self.source_hint.setWordWrap(True)
        plat, game = self._profile(), self._game()
        self.windows = QLineEdit(self.settings.value("windows", ", ".join(window_titles_for(plat.key, game.key))))
        self.windows.setToolTip("Comma-separated window-title substrings, tried in order")
        self.video_area = QLineEdit(self.settings.value("video_area", "auto"))
        self.video_area.setToolTip("Game video inside the capture window: 'auto' or x0, y0, x1, y1 "
                                   "(fractions). The detected value is shown in the log.")
        self.roi = QLineEdit(self._saved_roi(self._game_from_settings()))
        self.roi.setToolTip("Minimap box as fractions of the video area: x0, y0, x1, y1")
        sf.addRow("Platform", self.platform)
        sf.addRow("Game", self.game)
        sf.addRow("", game_btns)
        self.game_hint = QLabel()
        self.game_hint.setObjectName("hint")
        self.game_hint.setWordWrap(True)
        sf.addRow("", self.game_hint)
        sf.addRow("Video source", self.source)
        sf.addRow("", self.source_hint)
        sf.addRow("Window title", self.windows)
        sf.addRow("Video area", self.video_area)
        roi_row = QHBoxLayout()
        roi_row.setSpacing(8)
        roi_row.addWidget(self.roi, 1)
        self.calibrate_btn = QPushButton("Calibrate…")
        self.calibrate_btn.setToolTip("Drag the minimap box, click the player arrow and the route line on the "
                                      "live picture (or on the Lab frame you are looking at)")
        self.calibrate_btn.clicked.connect(self.on_calibrate)
        roi_row.addWidget(self.calibrate_btn)
        sf.addRow("Minimap box", roi_row)
        tabs.addTab(setup, "Capture")

        controls = QWidget()
        cf = _form()
        controls.setLayout(cf)
        self.open_map_btn = QComboBox()
        self.open_map_btn.addItems(sorted(BUTTONS))
        self.open_map_btn.setCurrentText(self.settings.value("open_map", game.open_map))
        saved_combo = self.settings.value("autodrive_combo", game.autodrive_combo)
        self.combo = QLineEdit(game.autodrive_combo if saved_combo == OLD_COMBO else saved_combo)
        self.combo.setToolTip("Buttons in order, comma-separated; ':seconds' = hold time; '+' = press the next "
                              f"one while holding. Example: {GTA_VI_COMBO}")
        combo_hint = QLabel("Autodrive = the game's own drive-to-destination. Format: BUTTON or BUTTON:hold "
                            "seconds, in order; + = while holding. Xbox names (PlayStation: A=✕ B=○ X=□ Y=△ "
                            "START=Options).")
        combo_hint.setObjectName("hint")
        combo_hint.setWordWrap(True)
        self.autodrive_long = QCheckBox("Let the game drive long trips")
        self.autodrive_long.setToolTip("When the vehicle has followed a route to your own destination for a few "
                                       "seconds and the destination is not on the minimap yet, Leonida switches "
                                       "to the game's autodrive, which keeps to the traffic rules. Not on mission routes.")
        self.autodrive_long.setChecked(self.settings.value("autodrive_long", True, type=bool))
        self.autodrive_long.setEnabled(game.has_autodrive)
        self.pad_kind = QComboBox()
        for label, kind in pad_choices():
            self.pad_kind.addItem(label, kind)
        saved_pad = self.settings.value("pad_type", plat.pad_type)
        self.pad_kind.setCurrentIndex(max(0, self.pad_kind.findData(saved_pad)))
        self.pad_kind.setToolTip("Which virtual controller Leonida plugs in. VIIPER (a separate free program, see the "
                                 "README) emulates a USB controller that looks like real hardware: DualSense for a "
                                 "PlayStation, Xbox 360 for PC games. "
                                 + ("The ViGEmBus ones are for people who already use that driver; it is no longer "
                                    "developed. " if sys.platform == "win32" else
                                    "The uinput ones need no extra program, but cannot feel vibration. ")
                                 + "If Test input does nothing, try another one.")
        cf.addRow("Controller", self.pad_kind)
        cf.addRow("Open map", self.open_map_btn)
        cf.addRow("Autodrive", self.combo)
        cf.addRow("", combo_hint)
        cf.addRow("", self.autodrive_long)
        self.keep_distance = QCheckBox("Keep distance to cars and people in front")
        self.keep_distance.setToolTip("While Leonida steers a vehicle, a small recognition model on this PC looks for "
                                      "cars and people in the way: it takes the gas away, brakes and waits behind "
                                      "them. No AI calls.")
        self.keep_distance.setChecked(self.settings.value("keep_distance", True, type=bool))
        cf.addRow("", self.keep_distance)
        self.cab_limit = QSpinBox()
        self.cab_limit.setRange(0, 5000)
        self.cab_limit.setPrefix("$")
        self.cab_limit.setSpecialValueText("no cab")
        self.cab_limit.setToolTip("GTA VI, goals without AI: Leonida reads the price on the phone and books a RydeMe cab only "
                                  "when it costs no more than this, in the game's money. When it cannot read the price, "
                                  "it books none")
        self.cab_limit.setValue(int(self.settings.value("cab_limit", 50)))
        self.cab_alone = QCheckBox("Take a cab when it is too far to walk")
        self.cab_alone.setToolTip("GTA VI, goals without AI: \"Go to my marker\" and \"Go to the nearest ...\" then take a cab by "
                                  "themselves when the character is on foot. \"Take a cab ...\" always may, within the limit")
        self.cab_alone.setChecked(self.settings.value("cab_alone", False, type=bool))
        cf.addRow("Most a cab may cost", self.cab_limit)
        cf.addRow("", self.cab_alone)
        self.save_slot = QLineEdit(str(self.settings.value("save_slot", "")))
        self.save_slot.setPlaceholderText("for example: Hamlet Nights 35%")
        self.save_slot.setToolTip("GTA VI, goal \"Save my game\": the name of the save that Leonida may overwrite, exactly as the game's "
                                  "list shows it, with the percent. Empty: it never saves. After saving, the game may give the save "
                                  "another name: then write the new one here")
        self.save_after = QCheckBox("Save after arriving")
        self.save_after.setToolTip("GTA VI, goals without AI: when \"Go to ...\" or \"Take a cab ...\" has arrived and it is quiet, "
                                   "Leonida saves over the save above")
        self.save_after.setChecked(self.settings.value("save_after", False, type=bool))
        cf.addRow("Save over", self.save_slot)
        cf.addRow("", self.save_after)
        self.max_fps = QSpinBox()
        self.max_fps.setRange(15, 120)
        self.max_fps.setSuffix(" pictures/s")
        self.max_fps.setToolTip("Leonida reacts to every new picture of the game, up to so many per second. A lower "
                                "limit takes load off a slow PC, but Leonida then steers and brakes later.")
        self.max_fps.setValue(self.settings.value("max_fps", MAX_FPS, type=int))
        cf.addRow("React to", self.max_fps)
        self.stream_delay = QSpinBox()
        self.stream_delay.setRange(0, 400)
        self.stream_delay.setSingleStep(10)
        self.stream_delay.setSuffix(" ms late")
        self.stream_delay.setToolTip("How long the game's picture is on its way to this PC, and a button press back. Leonida "
                                     "steers and brakes for where the car will be by then. Remote Play: about 100. "
                                     "A game on this PC: 0. Too much makes the car turn in too early.")
        self.stream_delay.setValue(self._saved_delay(plat))
        self._delay_for = plat.key  # tuned for each platform on its own
        cf.addRow("Picture is", self.stream_delay)
        # Manual input test: check the console really receives the virtual pad, and tune the
        # autodrive timings, without spending Claude calls. Always asks before sending anything.
        self.test_btn_pick = QComboBox()
        self.test_btn_pick.addItems(sorted(BUTTONS))
        self.test_btn_pick.setCurrentText("START")
        self.test_press_btn = _button("Press once", "", 32)
        self.test_combo_btn = _button("Run autodrive", "", 32)
        self.test_combo_btn.setToolTip("Send the whole Autodrive button sequence above, to check its timing. The "
                                       "game only takes over a moving vehicle, so it rolls forward for a few seconds.")
        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        test_row.addWidget(self.test_btn_pick, 1)
        test_row.addWidget(self.test_press_btn)
        test_row.addWidget(self.test_combo_btn)
        test_hint = QLabel("Sends a REAL input (Dry run must be off). Try START: the game's pause menu "
                           "should open. If nothing happens, the console isn't receiving the pad.")
        test_hint.setObjectName("hint")
        test_hint.setWordWrap(True)
        cf.addRow("Test input", test_row)
        cf.addRow("", test_hint)
        self.unplug_btn = _button("Unplug controller", "", 32)
        self.unplug_btn.setToolTip("Disconnect Leonida's virtual controller so your own controller is the only "
                                   "one again. Leonida plugs it back in at the next Start or Test input.")
        self.unplug_after_run = QCheckBox("Unplug it after every run")
        self.unplug_after_run.setChecked(self.settings.value("pad_unplug_after_run", False, type=bool))
        self.unplug_after_run.setToolTip("Off (default): the virtual controller stays connected between tests and "
                                         "runs - no connect/disconnect sounds, and the console keeps it as the same "
                                         "player. On: it is unplugged when a run or test ends.")
        unplug_row = QHBoxLayout()
        unplug_row.setSpacing(8)
        unplug_row.addWidget(self.unplug_btn)
        unplug_row.addWidget(self.unplug_after_run, 1)
        for b in (self.test_press_btn, self.test_combo_btn, self.unplug_btn):
            b.setStyleSheet("padding: 4px 8px;")  # the default padding clips the labels in this narrow panel
        cf.addRow("Virtual pad", unplug_row)
        self.copilot_box = QCheckBox("Co-pilot: pass my own controller through Leonida's")
        self.copilot_box.setChecked(self.settings.value("copilot", False, type=bool))
        self.copilot_box.setToolTip("Leonida reads your own controller and sends it through its virtual pad, so "
                                    "the console sees one controller. Touch yours to take over; control goes back "
                                    "to the AI after the idle time, or at once when you hold L3+R3.")
        self.copilot_pick = QComboBox()
        self.copilot_pick.setToolTip("Your physical controller (Leonida's own virtual pad is left out)")
        saved_pick = self.settings.value("copilot_pad", "")
        if saved_pick:
            self.copilot_pick.addItem(saved_pick)
        self.copilot_refresh = _button("Refresh", "", 32)
        self.copilot_idle = QDoubleSpinBox()
        self.copilot_idle.setRange(2.0, 60.0)
        self.copilot_idle.setDecimals(0)
        self.copilot_idle.setSuffix(" s idle")
        self.copilot_idle.setValue(float(self.settings.value("copilot_idle", 5.0)))
        self.copilot_idle.setToolTip("Seconds without input on your controller before the AI takes over again")
        cp_row = QHBoxLayout()
        cp_row.setSpacing(8)
        cp_row.addWidget(self.copilot_pick, 1)
        cp_row.addWidget(self.copilot_refresh)
        cp_row.addWidget(self.copilot_idle)
        cp_hint = QLabel("Hide your controller from the Remote Play app (HidHide on Windows, with Leonida allowed) "
                         "so the console only sees Leonida's pad. See the README's Co-pilot section.")
        cp_hint.setObjectName("hint")
        cp_hint.setWordWrap(True)
        cf.addRow("Co-pilot", self.copilot_box)
        cf.addRow("", cp_row)
        cf.addRow("", cp_hint)
        self.copilot_box.toggled.connect(self.on_copilot_toggled)
        self.copilot_refresh.clicked.connect(self._fill_copilot_pads)
        self.copilot_pick.activated.connect(lambda _i: self.copilot is not None and self.copilot.use(
            self.copilot_pick.currentText()))
        self.copilot_idle.valueChanged.connect(lambda v: self.copilot is not None and setattr(
            self.copilot.mixer, "idle_s", float(v)))
        self.test_press_btn.clicked.connect(self._test_press)
        self.test_combo_btn.clicked.connect(self._test_combo)
        self.unplug_btn.clicked.connect(self.on_unplug_clicked)
        tabs.addTab(controls, "Controls")

        # ---- Behaviour: polite interactions, de-escalation, character care, character switching
        beh = QWidget()
        beh.setObjectName("behaviourPage")
        beh.setStyleSheet("#behaviourPage { background: transparent; }")
        bf = _form()
        beh.setLayout(bf)
        bcfg = BehaviourConfig.from_json(self.settings.value("behaviour", ""))
        self.bh_polite = QCheckBox("Greet NPCs politely")
        self.bh_polite.setToolTip("When a pedestrian is close and the game shows a greet / talk prompt, the AI may "
                                  "greet them once with this button, then carry on. It never insults or attacks.")
        self.bh_polite.setChecked(bcfg.polite)
        self.bh_greet = QComboBox()
        self.bh_greet.addItems(sorted(BUTTONS))
        self.bh_greet.setCurrentText(bcfg.greet_button)
        self.bh_greet.setToolTip("The button your game uses to greet / talk to a pedestrian")
        greet_row = QHBoxLayout()
        greet_row.setSpacing(8)
        greet_row.addWidget(self.bh_polite, 1)
        greet_row.addWidget(QLabel("with"))
        greet_row.addWidget(self.bh_greet)
        self.bh_defuse = QCheckBox("De-escalate conflicts (never start a fight)")
        self.bh_defuse.setToolTip("Never start or join a fight or draw a weapon; if an NPC turns hostile or police "
                                  "appear, calmly walk or drive away and resume once it is calm.")
        self.bh_defuse.setChecked(bcfg.defuse)
        self.bh_fight = QCheckBox("Fight back when attacked")
        self.bh_fight.setToolTip("Only while a person attacks and leaving does not help: bare hands, until they give "
                                 "up. Never against the police.")
        self.bh_fight.setChecked(bcfg.fight_back)
        bf.addRow("NPCs", greet_row)
        bf.addRow("", self.bh_defuse)
        bf.addRow("", self.bh_fight)
        self.bh_care: dict[str, tuple[QCheckBox, QLineEdit, QDoubleSpinBox]] = {}
        for key, rule in bcfg.care.items():
            on = QCheckBox(rule.label)
            on.setChecked(rule.enabled)
            text = QLineEdit(rule.objective)
            text.setToolTip("What the AI is asked to do on this detour - edit it to match your game")
            text.setCursorPosition(0)
            every = QDoubleSpinBox()
            every.setRange(0, 600)
            every.setDecimals(0)
            every.setSingleStep(15)
            every.setSuffix(" min")
            every.setSpecialValueText("when shown")
            every.setValue(rule.every_min)
            every.setToolTip("'when shown' = only when the game visibly shows the need (meter, message, "
                             "animation). A number = also every N minutes of play.")
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addWidget(on, 1)
            row.addWidget(every)
            bf.addRow("Care" if key == "sleep" else "", row)
            bf.addRow("", text)
            self.bh_care[key] = (on, text, every)
        self.bh_chars = QLineEdit(BehaviourConfig.format_characters(bcfg.characters))
        self.bh_chars.setPlaceholderText("Name = switch buttons; ...  e.g.  Jason = DPAD_DOWN:0.6, DPAD_LEFT; "
                                         "Lucia = DPAD_DOWN:0.6, DPAD_RIGHT")
        self.bh_chars.setToolTip("Playable characters and the button sequence that switches to each one "
                                 "(same format as Autodrive). Check your game's controls.")
        self.bh_current = QComboBox()
        self.bh_current.setEditable(True)
        self.bh_current.setToolTip("Who you are playing as right now")
        self.bh_switch = QCheckBox("Auto-switch")
        self.bh_switch.setToolTip("Switch automatically when a guide step needs another character")
        self.bh_switch.setChecked(bcfg.auto_switch)
        cur_row = QHBoxLayout()
        cur_row.setSpacing(8)
        cur_row.addWidget(QLabel("Playing as"))
        cur_row.addWidget(self.bh_current, 1)
        cur_row.addWidget(self.bh_switch)
        bf.addRow("Characters", self.bh_chars)
        bf.addRow("", cur_row)
        bh_hint = QLabel("All optional. The AI acts only on what the screen shows; a detour pauses the current "
                         "guide step and resumes it afterwards. 'when shown' = only when the game shows the need.")
        bh_hint.setObjectName("hint")
        bh_hint.setWordWrap(True)
        bf.addRow("", bh_hint)
        self._fill_characters(bcfg.current_character)
        scroll = self.behaviour_tab = QScrollArea()  # taller than the other tabs: scroll instead of growing
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(beh)
        scroll.viewport().setAutoFillBackground(False)
        tabs.addTab(scroll, "Behaviour")

        ai = self.claude_tab = QWidget()
        af = _form()
        ai.setLayout(af)
        self.provider = QComboBox()
        for info in PROVIDERS.values():
            self.provider.addItem(info.name, info.key)
        self.provider.setCurrentIndex(max(0, self.provider.findData(self.settings.value("provider",
                                                                                         DEFAULT_PROVIDER))))
        self.provider.setToolTip("Which AI plays. Claude is the default and the most tested; the others work "
                                 "the same way with your own key for that service.")
        self.model = QComboBox()
        self.model.view().setMinimumWidth(560)  # full "id · tier · price" labels in the list
        self.model.setToolTip("Cheaper models cost less per call but understand the screen less well. "
                              "Refresh lists every model your key can use.")
        self.models_btn = _button("Refresh", "", 36)
        self.models_btn.setToolTip("Ask the provider which models this key can use")
        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_row.addWidget(self.model, 1)
        model_row.addWidget(self.models_btn)
        self.vision_btn = _button("Vision check", "", 36)
        self.vision_btn.setToolTip("Send a small random test image to the local model and check that it sees it "
                                   "and answers in Leonida's JSON format (nothing leaves this computer)")
        model_row.addWidget(self.vision_btn)
        self.base_url = QLineEdit()
        self._url_prov: str | None = None  # provider whose address the Server URL field holds
        self.effort = QComboBox()
        self.effort.addItems(EFFORTS)
        self.effort.setCurrentText(self.settings.value("effort", "low"))
        self.effort.setToolTip("How hard the model thinks per call. low = faster and cheaper.")
        self.interval = QDoubleSpinBox()
        self.interval.setRange(2.0, 30.0)
        self.interval.setSingleStep(0.5)
        self.interval.setDecimals(1)
        self.interval.setSuffix(" s")
        self.interval.setValue(float(self.settings.value("interval", 6.0)))
        self.save_calls = QCheckBox("Ask the AI only when needed")
        self.save_calls.setToolTip("While the route is followed without trouble, or the screen does not change, "
                                   "Leonida goes on by itself and looks every 30 s instead of every few seconds")
        self.save_calls.setChecked(self.settings.value("save_calls", True, type=bool))
        self.max_cost = QDoubleSpinBox()
        self.max_cost.setRange(0.0, 1000.0)
        self.max_cost.setSpecialValueText("no limit")
        self.max_cost.setToolTip("Leonida pauses when one run has cost this much by its own estimate, in the currency of "
                                 "the Spend tile. Resume allows the same amount again; 0 = no limit")
        self.max_cost.setValue(float(self.settings.value("max_cost", 10.0)))
        self.use_learned = QCheckBox("Repeat what worked")
        self.use_learned.setToolTip("Menu and map steps that led to a finished objective are kept on this PC and "
                                    "repeated without the AI when the same screen comes back for the same objective")
        self.use_learned.setChecked(self.settings.value("use_learned", True, type=bool))
        self.forget_btn = _button("Forget", "", 36)
        self.learned = open_steps()
        learned_row = QHBoxLayout()
        learned_row.setSpacing(8)
        learned_row.addWidget(self.use_learned, 1)
        learned_row.addWidget(self.forget_btn)
        self.notes_btn = _button("Notes…", "", 36)
        self.notes_btn.setToolTip("Your own tips for the AI, and what Leonida wrote down about earlier goals")
        self.notes_btn.setEnabled(self.learned is not None)
        self.notes_btn.clicked.connect(self.on_notes)
        self.forget_btn.clicked.connect(self.on_forget_learned)
        self._show_learned()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setClearButtonEnabled(True)
        self._eye = self.key_edit.addAction(self.style().standardIcon(
            self.style().StandardPixmap.SP_FileDialogContentsView), QLineEdit.ActionPosition.TrailingPosition)
        self._eye.setToolTip("Show / hide")
        self.key_save_btn = _button("Save", "", 36)
        self.key_test_btn = _button("Test", "", 36)
        self.key_remove_btn = _button("Remove", "", 36)
        key_row = QHBoxLayout()
        key_row.setSpacing(8)
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.key_save_btn)
        key_btns = QHBoxLayout()
        key_btns.setSpacing(8)
        self.key_status = QLabel()
        self.key_status.setObjectName("hint")
        self.key_status.setWordWrap(True)
        key_btns.addWidget(self.key_status, 1)
        key_btns.addWidget(self.key_test_btn)
        key_btns.addWidget(self.key_remove_btn)
        self.get_key = QLabel()
        self.get_key.setToolTip("Keys are encrypted for your Windows account and never written to the project "
                                "folder, settings or logs.")
        self.get_key.setObjectName("hint")
        self.get_key.setOpenExternalLinks(True)
        self.get_key.setWordWrap(True)
        af.addRow("AI provider", self.provider)
        af.addRow("API key", key_row)
        af.addRow("", key_btns)
        af.addRow("", self.get_key)
        self._key_row, self._key_btns = key_row, key_btns
        af.addRow("Server URL", self.base_url)
        af.addRow("Model", model_row)
        af.addRow("Effort", self.effort)
        af.addRow("Plan every", self.interval)
        af.addRow("Fewer calls", self.save_calls)
        af.addRow("Spend at most", self.max_cost)
        af.addRow("", learned_row)
        af.addRow("Your tips", self.notes_btn)
        self._ai_form = af
        tabs.addTab(ai, "AI")

        lab_w = self.lab_tab = QWidget()
        lf = _form()
        lab_w.setLayout(lf)
        self.lab_rec = QComboBox()
        self.lab_rec.setToolTip("Recordings made with 'Record footage' ticked")
        self.lab_refresh_btn = _button("↻", "", 36)
        self.lab_refresh_btn.setToolTip("Reload the list of recordings")
        self.lab_folder_btn = _button("Folder", "", 36)
        self.lab_folder_btn.setToolTip("Open the recording's folder (share it to help tune Leonida)")
        rec_row = QHBoxLayout()
        rec_row.setSpacing(8)
        rec_row.addWidget(self.lab_rec, 1)
        rec_row.addWidget(self.lab_refresh_btn)
        rec_row.addWidget(self.lab_folder_btn)
        self.lab_slider = QSlider(Qt.Orientation.Horizontal)
        self.lab_slider.setMinimum(0)
        self.lab_next_btn = _button("Next unlabelled", "", 30)
        frame_row = QHBoxLayout()
        frame_row.setSpacing(8)
        frame_row.addWidget(self.lab_slider, 1)
        frame_row.addWidget(self.lab_next_btn)
        self.lab_info = QLabel("No recording yet: tick 'Record footage' below and run a session.")
        self.lab_info.setObjectName("hint")
        self.lab_info.setWordWrap(True)
        self.lab_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lab_actions = QLineEdit()
        self.lab_actions.setPlaceholderText("acceptable actions, e.g. interact, sprint (empty = not scored)")
        self.lab_status = QComboBox()
        self.lab_status.addItem("(not scored)", "")
        for st in ("working", "collected_now", "already_collected", "not_here"):
            self.lab_status.addItem(st, st)
        self.lab_pickups = QLineEdit()
        self.lab_pickups.setPlaceholderText("pickup toasts visible, e.g. Letter Scrap #7 · 'none' · empty = not scored")
        self.lab_trophies = QLineEdit()
        self.lab_trophies.setPlaceholderText("trophy pop-ups · 'none' · empty = not scored")
        self.lab_hazards = QLineEdit()
        self.lab_hazards.setPlaceholderText("vehicle, pedestrian, … · 'none'")
        self.lab_hazards.setToolTip(
            "Label visible hazards that block, cross, or make the immediate planned path uncertain. "
            "Use other for an obstacle outside the listed categories; exclude distant/background actors.")
        self.lab_note = QLineEdit()
        self.lab_note.setPlaceholderText("note (optional)")
        self.lab_copy_btn = _button("Copy AI", "", 32)
        self.lab_copy_btn.setToolTip("Fill the fields from what the recorded model answered, then fix what is wrong")
        self.lab_save_btn = _button("Save", "primary", 32)
        self.lab_save_btn.setToolTip("Save this frame's label and go to the next frame")
        self.lab_status.setToolTip("Correct target status for this frame")
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        act_row.addWidget(self.lab_actions, 3)
        act_row.addWidget(self.lab_status, 2)
        note_row = QHBoxLayout()
        note_row.setSpacing(8)
        note_row.addWidget(self.lab_note, 1)
        note_row.addWidget(self.lab_copy_btn)
        note_row.addWidget(self.lab_save_btn)
        self.lab_labelled_only = QCheckBox("Labelled only")
        self.lab_labelled_only.setToolTip("Replay only the frames you labelled (cheaper)")
        self.lab_replay_btn = _button("Replay", "", 32)
        self.lab_replay_btn.setToolTip("Ask the provider/model chosen in the AI tab about these frames "
                                       "(shows the estimated cost first)")
        self.lab_stop_btn = _button("Stop", "ghost", 32)
        self.lab_stop_btn.setEnabled(False)
        self.lab_report_btn = _button("Report", "", 32)
        self.lab_report_btn.setToolTip("Open the side-by-side comparison of every model run on this recording")
        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        run_row.addWidget(self.lab_labelled_only)
        run_row.addStretch(1)
        for b in (self.lab_replay_btn, self.lab_stop_btn, self.lab_report_btn):
            b.setStyleSheet("padding: 4px 12px;")
            run_row.addWidget(b)
        lf.addRow("Recording", rec_row)
        lf.addRow("Frame", frame_row)
        lf.addRow("", self.lab_info)
        lf.addRow("Action", act_row)
        lf.addRow("Pickups", self.lab_pickups)
        th_row = QHBoxLayout()  # one row keeps the Lab tab as tall as before
        th_row.setSpacing(8)
        th_row.addWidget(self.lab_trophies, 1)
        th_row.addWidget(QLabel("Hazards"))
        th_row.addWidget(self.lab_hazards, 1)
        lf.addRow("Trophies", th_row)
        lf.addRow("Note", note_row)
        lf.addRow("Replay", run_row)
        tabs.addTab(lab_w, "Lab")
        rl.addWidget(cfg_card)

        ctl = ui.Card("Control", margins=14)
        self.dry_run = QCheckBox("Dry run - watch and plan only, send no controller input")
        self.dry_run.setChecked(True)  # every launch starts safe; never restored from settings
        ctl.body.addWidget(self.dry_run)
        self.record_footage = QCheckBox("Record footage for the Lab (about 6 MB per 10 minutes)")
        self.record_footage.setChecked(self.settings.value("record_footage", False, type=bool))
        self.record_footage.setToolTip("Saves each frame the AI looks at, what it was told and what it decided, "
                                       "so you can label it and replay it against other models later.")
        ctl.body.addWidget(self.record_footage)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.start_btn = _button("Start", "primary")
        self.pause_btn = _button("Pause", "secondary")
        self.stop_btn = _button("Stop", "ghost")
        for b in (self.start_btn, self.pause_btn, self.stop_btn):
            row.addWidget(b)
        ctl.body.addLayout(row)
        self.estop_btn = _button("EMERGENCY RELEASE   ·   F12", "danger", 58)
        ctl.body.addWidget(self.estop_btn)
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        rl.addWidget(ctl)

        log_card = ui.Card(margins=14)
        log_head = QHBoxLayout()
        log_title = QLabel("AI BRAIN & LOGIC LOG")
        log_title.setObjectName("cardTitle")
        log_head.addWidget(log_title)
        log_head.addStretch(1)
        log_card.body.addLayout(log_head)
        self.log_view = ui.LogView()
        log_card.body.addWidget(self.log_view, 1)
        self.logs_btn = _button("Open log folder", "", 32)
        self.logs_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_DIR))))
        self.report_btn = _button("Session report", "", 32)
        self.report_btn.setToolTip("Open the report of the last session (finds, skips, trophies, cost)")
        self.progress_btn = _button("Progress report", "", 32)
        self.progress_btn.setToolTip("All-time list of what is recorded as collected / unlocked")
        self.clear_log_btn = _button("Clear log", "", 32)
        self.clear_log_btn.setToolTip("Empty the log on screen (for a fresh retry or a clean screenshot). "
                                      "The log file in the log folder keeps everything.")
        self.clear_log_btn.clicked.connect(self.on_clear_log)
        # "Clear log" acts on the log itself, so it sits in the card header; the three report buttons
        # then fit on one row of the ~470 px panel without clipping.
        self.clear_log_btn.setStyleSheet("padding: 3px 12px;")
        log_head.addWidget(self.clear_log_btn)
        log_btns = QHBoxLayout()
        log_btns.setSpacing(8)
        for b in (self.report_btn, self.progress_btn, self.logs_btn):
            b.setMinimumHeight(36)
            log_btns.addWidget(b, 1)
        log_card.body.addLayout(log_btns)
        rl.addWidget(log_card, 1)

        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1060, 480])

    def _wire(self) -> None:
        self.fetch_btn.clicked.connect(self.on_fetch)
        self.paste_guide_btn.clicked.connect(self.on_paste_guide)
        self.find_btn.clicked.connect(self.on_find_guides)
        self.plan_btn.clicked.connect(self.on_plan)
        self.achievement.returnPressed.connect(self.on_plan)
        self.q_add_btn.clicked.connect(self.on_queue_add)
        self.q_have_btn.clicked.connect(self.on_queue_have)
        self.q_reset_btn.clicked.connect(self.on_queue_reset)
        self.q_remove_btn.clicked.connect(self.on_queue_remove)
        self.q_clear_btn.clicked.connect(self.on_queue_clear)
        self.report_btn.clicked.connect(self.on_open_report)
        self.progress_btn.clicked.connect(self.on_progress_report)
        self.bridge.plan_done.connect(self.on_plan_done)
        self.bridge.plan_needs_ai.connect(self._plan_with_ai)
        self.bridge.guide_queue.connect(self.on_guide_queue)
        self.bridge.notice.connect(self._on_notice)
        self.bridge.plan_progress.connect(self._log)
        self.bridge.queue_changed.connect(self._refresh_queue)
        self.lab_recording: Recording | None = None
        self._lab_stop = threading.Event()
        self.lab_rec.currentIndexChanged.connect(self._on_lab_rec_changed)
        self.lab_refresh_btn.clicked.connect(self._refresh_recordings)
        self.lab_folder_btn.clicked.connect(lambda: self.lab_recording and QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.lab_recording.folder))))
        self.lab_slider.valueChanged.connect(self._lab_show)
        self.lab_next_btn.clicked.connect(self.on_lab_next_unlabelled)
        self.lab_copy_btn.clicked.connect(self.on_lab_copy)
        self.lab_save_btn.clicked.connect(self.on_lab_save)
        self.lab_replay_btn.clicked.connect(self.on_lab_replay)
        self.lab_stop_btn.clicked.connect(lambda: (self._lab_stop.set(), self._log("Lab: stopping after the "
                                                                                     "calls in flight…")))
        self.lab_report_btn.clicked.connect(self.on_lab_report)
        self.bridge.lab_progress.connect(self._log)
        self.bridge.lab_done.connect(self.on_lab_done)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._refresh_recordings()
        self._about: AboutDialog | None = None
        self.about_btn.clicked.connect(self.on_about)
        self._setup: SetupDialog | None = None
        self.setup_btn.clicked.connect(self.on_check_setup)
        self.bridge.update_checked.connect(self.on_update_checked)
        self.bridge.update_staged.connect(self.on_update_staged)
        last = float(self.settings.value("update_last_check", 0) or 0)
        if self.settings.value("update_auto_check", True, type=bool) and time.time() - last > 24 * 3600:
            QTimer.singleShot(4000, lambda: self.check_for_updates(manual=False))
        self._refresh_queue()
        self.key_save_btn.clicked.connect(self.on_key_save)
        self.key_edit.returnPressed.connect(self.on_key_save)
        self.key_test_btn.clicked.connect(self.on_key_test)
        self.key_remove_btn.clicked.connect(self.on_key_remove)
        self._eye.triggered.connect(lambda: self.key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if self.key_edit.echoMode() == QLineEdit.EchoMode.Password
            else QLineEdit.EchoMode.Password))
        self.bridge.key_test.connect(self.on_key_tested)
        self.bridge.models_done.connect(self.on_models_done)
        self.models_btn.clicked.connect(self.on_refresh_models)
        self.vision_btn.clicked.connect(self.on_vision_check)
        self.bridge.vision_checked.connect(self.on_vision_checked)
        self.provider.currentIndexChanged.connect(self._on_provider_changed)
        self.model.currentIndexChanged.connect(
            lambda: self.settings.setValue(f"model/{self._prov()}", self._model_id()))
        self._on_provider_changed()
        for changed in (self.max_cost.valueChanged, self.stream_delay.valueChanged, self.keep_distance.toggled,
                        self.cab_limit.valueChanged, self.cab_alone.toggled, self.save_slot.textChanged,
                        self.save_after.toggled):
            changed.connect(lambda _=None: self._live_settings())
        # A window is opened for so many pictures per second, and Start takes over the preview's.
        self.max_fps.editingFinished.connect(self._on_max_fps)
        self.start_btn.clicked.connect(self.on_start)
        self.pause_btn.clicked.connect(self.on_pause)
        self.stop_btn.clicked.connect(self.on_stop)
        self.estop_btn.clicked.connect(self.on_emergency)
        self.dry_run.toggled.connect(self._update_mode_pill)
        self._update_mode_pill()
        self.platform.currentIndexChanged.connect(self._on_platform_changed)
        self.game.currentIndexChanged.connect(self._on_game_changed)
        self._roi_game = self._game().key
        self._update_game_hint()
        for problem in self._game_problems:
            self._log(f"Skipped a saved game: {problem}")
        self.bh_chars.editingFinished.connect(lambda: self._fill_characters())
        self.source.currentIndexChanged.connect(self._on_source_changed)
        self._on_source_changed(restart=False)
        for field in (self.windows, self.video_area):
            field.editingFinished.connect(lambda: None if self.agent else self._start_preview())
        b = self.bridge
        b.frame.connect(self.on_frame)
        b.log.connect(self._log)
        b.stats.connect(self.on_stats)
        b.stopped.connect(self.on_agent_stopped)
        b.guide_done.connect(self.on_guide_done)
        b.hotkey.connect(self.on_emergency)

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

    # --------------------------------------------------------- AI provider / key
    def _prov(self) -> str:
        return self.provider.currentData() or DEFAULT_PROVIDER

    def _model_id(self) -> str:
        """Model ID from the dropdown (items show id · tier · price; typed text is taken as the id)."""
        if not self.model.isEditable():
            return self.model.currentData() or ""
        text = self.model.currentText().strip()
        idx = self.model.findText(text)
        if idx >= 0 and self.model.itemData(idx):
            return self.model.itemData(idx)
        return text.split()[0] if text else ""

    def _fill_models(self, extra: list[str] | None = None) -> None:
        info = PROVIDERS[self._prov()]
        want = self.settings.value(f"model/{info.key}", "") or (self.settings.value("model", "")
                                                                 if info.key == "claude" else "") \
            or info.default_model
        self.model.blockSignals(True)
        self.model.clear()
        known = {m.id for m in info.models}
        for m in info.models:
            self.model.addItem(model_label(m, info.currency), m.id)
            if not m.vision:
                self.model.setItemData(self.model.count() - 1, "Text only: can plan achievements but cannot "
                                       "see the screen, so it cannot drive", Qt.ItemDataRole.ToolTipRole)
        unknown = "local · free" if info.local else "price unknown"

        def add_plain(mid: str) -> None:  # editable boxes show the item text, so keep it to the id
            if self.model.isEditable():
                self.model.addItem(mid, mid)
                self.model.setItemData(self.model.count() - 1, unknown, Qt.ItemDataRole.ToolTipRole)
            else:
                self.model.addItem(f"{mid}   ·   {unknown}", mid)

        for mid in extra or []:
            if mid not in known:
                add_plain(mid)
        idx = self.model.findData(want)
        if idx < 0 and want and not self.model.isEditable():  # e.g. a model chosen after Refresh earlier
            add_plain(want)
            idx = self.model.count() - 1
        if idx >= 0:
            self.model.setCurrentIndex(idx)
        elif self.model.isEditable():
            self.model.setEditText(want)
        self.model.blockSignals(False)

    def _on_provider_changed(self) -> None:
        info = PROVIDERS[self._prov()]
        # Fixed list (shows "id · tier · price", elided at the end) for known providers; free text for
        # custom servers, whose model names Leonida cannot know.
        self.model.setEditable(info.custom_url)
        if info.custom_url:
            self.model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self.model.lineEdit().setPlaceholderText("model name, or press Refresh")
        self._fill_models()
        self._load_base_url(info)
        self.base_url.setEnabled(info.custom_url)
        self._ai_form.setRowVisible(self.base_url, info.custom_url)
        for row in (self._key_row, self.get_key):  # local models need no key
            self._ai_form.setRowVisible(row, not info.local)
        for b in (self.key_test_btn, self.key_remove_btn):  # the status line stays: it shows check results
            b.setVisible(not info.local)
        self._ai_form.setRowVisible(self.effort, not info.local)
        self.vision_btn.setVisible(info.local)
        link = (f'<a style="color:{ui.ACCENT}; text-decoration:none" href="{info.keys_url}">Get a key ↗</a>  ·  '
                if info.keys_url else "")
        extra = "" if info.can_search else ("<br>Guide search needs a Claude or OpenAI key; with only this "
                                             "provider, paste guide URLs and press Fetch.")
        self.get_key.setText(f"{link}kept in {KEY_STORE_NAME}{extra}")
        self._refresh_key_status()

    def _load_base_url(self, info) -> None:
        """Server URL per provider (Ollama, LM Studio and custom servers each keep their own)."""
        if self._url_prov is not None and PROVIDERS[self._url_prov].custom_url:
            self.settings.setValue(f"base_url/{self._url_prov}", self.base_url.text().strip())
        self._url_prov = info.key
        legacy = self.settings.value("custom_base_url", "") if info.key == "custom" else ""
        self.base_url.setText(self.settings.value(f"base_url/{info.key}", "") or legacy or (info.base_url or ""))
        self.base_url.setPlaceholderText(info.base_url or "http://localhost:8000/v1  (any OpenAI-compatible server)")

    def on_vision_check(self) -> None:
        prov = self._prov()
        url, model = self.base_url.text().strip(), self._model_id()
        self.vision_btn.setEnabled(False)
        self.key_status.setText("Checking: listing models, then sending a random test image…")
        self._log(f"{PROVIDERS[prov].name}: vision check" + (f" of {model}" if model else "") + "…")

        def work() -> None:
            from local_ai import verify_local_vision
            self.bridge.vision_checked.emit(*verify_local_vision(url, model, prov))

        threading.Thread(target=work, name="VisionCheck", daemon=True).start()

    @Slot(bool, str, object, str)
    def on_vision_checked(self, ok: bool, msg: str, models, selected: str) -> None:
        self.vision_btn.setEnabled(True)
        if models:
            self.settings.setValue(f"model/{self._prov()}", selected)
            self._fill_models(list(models))
        self.key_status.setText(("✓ " if ok else "✗ ") + msg)
        self.key_status.setStyleSheet(f"color: {ui.SUCCESS if ok else ui.DANGER};")
        self._log(f"Vision check: {msg}" if ok else f"WARNING: vision check failed - {msg}")

    def _refresh_key_status(self) -> None:
        prov = self._prov()
        info = PROVIDERS[prov]
        stored = secrets_store.load_key(prov)
        hint = f"Paste your {info.name.split(' (')[0]} key" + (f" ({info.key_prefix}…)" if info.key_prefix else "")
        if info.local:
            self.key_status.setText("Runs on this computer: no key, no fees. Start the server, load a vision "
                                    "model, then press Vision check.")
            self.key_status.setStyleSheet(f"color: {ui.MUTED};")
        elif stored:
            self.key_edit.setPlaceholderText(f"Saved {secrets_store.mask(stored)} · paste to replace")
            self.key_status.setText("✓ Key saved")
            self.key_status.setStyleSheet(f"color: {ui.SUCCESS};")
        elif secrets_store.env_key_present(prov):
            self.key_edit.setPlaceholderText(hint)
            self.key_status.setText(f"Using {' / '.join(info.env_vars)} from the environment")
            self.key_status.setStyleSheet(f"color: {ui.INFO};")
        else:
            self.key_edit.setPlaceholderText(hint)
            self.key_status.setText("No key needed for a local server" if prov == "custom"
                                    else "No key yet - paste one above")
            self.key_status.setStyleSheet(f"color: {ui.MUTED if prov == 'custom' else ui.WARN};")
        self.key_remove_btn.setEnabled(bool(stored))

    def on_key_save(self) -> None:
        prov = self._prov()
        key = self.key_edit.text().strip()
        if not key:
            return
        if not secrets_store.looks_like_key(key, prov):
            info = PROVIDERS[prov]
            self.key_status.setText(f"That doesn't look like a {info.name} key"
                                    + (f" (starts with {info.key_prefix})" if info.key_prefix else ""))
            self.key_status.setStyleSheet(f"color: {ui.DANGER};")
            return
        try:
            secrets_store.save_key(key, prov)
        except Exception as exc:
            QMessageBox.critical(self, "API key", f"Could not save to {KEY_STORE_NAME}:\n{exc}")
            return
        self.key_edit.clear()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._refresh_key_status()
        self._log(f"{PROVIDERS[prov].name} key saved ({secrets_store.mask(key)}). Testing it…")
        self.on_key_test()

    def on_key_test(self) -> None:
        prov = self._prov()
        typed = self.key_edit.text().strip()
        key = typed if secrets_store.looks_like_key(typed, prov) else secrets_store.resolve_key(prov)
        url = self.base_url.text().strip() or None
        self.key_test_btn.setEnabled(False)
        self.key_status.setText("Testing…")
        self.key_status.setStyleSheet(f"color: {ui.MUTED};")
        threading.Thread(target=lambda: self.bridge.key_test.emit(*verify_key(prov, key, url)),
                         name="KeyTest", daemon=True).start()

    @Slot(bool, str)
    def on_key_tested(self, ok: bool, msg: str) -> None:
        self.key_test_btn.setEnabled(True)
        self.key_status.setText(("✓ " if ok else "✗ ") + msg)
        self.key_status.setStyleSheet(f"color: {ui.SUCCESS if ok else ui.DANGER};")
        name = PROVIDERS[self._prov()].name
        self._log(f"{name} key test: {msg}" if ok else f"WARNING: {name} key test failed - {msg}")

    def on_key_remove(self) -> None:
        name = PROVIDERS[self._prov()].name
        if QMessageBox.question(self, "Remove API key", f"Remove the saved {name} key from this computer?") \
                != QMessageBox.StandardButton.Yes:
            return
        try:
            secrets_store.delete_key(self._prov())
        except Exception as exc:  # noqa: BLE001 - each vault raises its own errors
            log.warning("The %s key could not be removed from %s: %r. Remove it there by hand.", name, KEY_STORE_NAME, exc)
            self._refresh_key_status()
            return
        self._refresh_key_status()
        self._log(f"{name} key removed from {KEY_STORE_NAME}.")

    def on_refresh_models(self) -> None:
        prov = self._prov()
        key = secrets_store.resolve_key(prov)
        url = self.base_url.text().strip() or None
        self.models_btn.setEnabled(False)

        def work() -> None:
            try:
                self.bridge.models_done.emit(list_models(prov, key, url), "")
            except Exception as exc:  # noqa: BLE001 - each SDK raises its own errors
                self.bridge.models_done.emit([], str(exc).splitlines()[0][:200] if str(exc) else repr(exc))

        threading.Thread(target=work, name="ListModels", daemon=True).start()

    @Slot(list, str)
    def on_models_done(self, ids: list, err: str) -> None:
        self.models_btn.setEnabled(True)
        if err:
            self._log(f"Could not list models: {err}")
            return
        self._fill_models(ids)
        self._log(f"{PROVIDERS[self._prov()].name}: {len(ids)} models available to your key.")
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

    def on_fetch(self) -> None:
        url = self.url.text().strip()
        if not url:
            self._log("Enter a guide URL first.")
            return
        self.fetch_btn.setEnabled(False)
        self.guide_status.setText("Fetching...")
        client = self._claude_client()

        def work() -> None:
            try:
                self.bridge.guide_done.emit(fetch_guide(url, client=client, pricing=estimate_cost), "")
            except GuideError as exc:
                self.bridge.guide_done.emit(None, str(exc))
            except Exception as exc:
                self.bridge.guide_done.emit(None, repr(exc))

        threading.Thread(target=work, name="GuideFetch", daemon=True).start()

    def on_paste_guide(self) -> None:
        """Guide text copied from the user's own browser - for sites that block scripts and AI fetchers."""
        data = QApplication.clipboard().mimeData()
        html = data.html() if data is not None and data.hasHtml() else ""
        text = data.text() if data is not None and data.hasText() else ""
        try:
            guide = guide_from_clipboard(html, text, self.url.text().strip())
        except GuideError as exc:
            self.guide_status.setText(str(exc))
            self._log(f"Paste guide: {exc}")
            return
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(guide.sections)} sections · {guide.char_count:,} chars "
                                  "(pasted)")
        self._log(f"Guide loaded from the clipboard: {guide.title} ({len(guide.sections)} sections, "
                  f"{guide.char_count:,} characters)")

    @Slot(object, str)
    def on_guide_done(self, guide: Guide | None, err: str) -> None:
        self._busy(False)
        if guide is None:
            self.guide_status.setText(f"Fetch failed: {err}")
            self._log(f"Guide fetch failed: {err}")
            return
        if guide.structured is not None:  # the whole guide; Plan it narrows it down
            self.on_guide_queue(plan_from_guide(guide))
            return
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(guide.sections)} sections · {guide.char_count:,} chars")
        self._log(f"Guide loaded: {guide.title} ({len(guide.sections)} sections)")

    @Slot(object)
    def on_guide_queue(self, res: PlanResult) -> None:
        """A Leonida guide from Fetch or Find guides: load it and make its targets the queue."""
        self._busy(False)
        guide = res.guides[0]
        sg = guide.structured
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(sg.targets)} targets · {guide.source}")
        self._log(f"Leonida guide loaded: {guide.title} ({len(sg.targets)} targets, {guide.source})")
        if sg.game and not any(same_game(sg.game, g) for g in self._game_names()):
            self._log(f"NOTE: this guide is for {sg.game}, but the selected game is {self._game().name}.")
        if self.agent is not None:
            self._log("The queue was not changed because the agent is in use. Stop it, then press Fetch again "
                      "to queue this guide.")
        elif self._replace_queue_ok():
            self.on_plan_done(res)
        else:
            self._log("The queue was kept. Press Plan it to use this guide.")

    @Slot(str, str)
    def _on_notice(self, title: str, text: str) -> None:
        self._busy(False)
        self.guide_status.setText("No guide loaded" if self.guide is None else self.guide.title)
        QMessageBox.information(self, title, text)

    def _game_names(self) -> tuple[str, ...]:
        game = self._game()
        return tuple(dict.fromkeys(n for n in (game.name, game.guide_name) if n))

    def _replace_queue_ok(self) -> bool:
        unfinished = [t for t in self.queue.targets if not t.finished]
        return not unfinished or QMessageBox.question(
            self, "Replace queue?", f"The queue still has {len(unfinished)} unfinished target(s).\n\n"
            "Replace it with the new plan?") == QMessageBox.StandardButton.Yes

    # ------------------------------------------- guides search, plans, queue
    def _claude_client(self) -> anthropic.Anthropic | None:
        """Claude client when a Claude key is available (guide search, web_fetch fallback), else None."""
        key = secrets_store.load_key("claude")
        if key is None and not secrets_store.env_key_present("claude"):
            return None
        try:
            return anthropic.Anthropic(api_key=key, max_retries=1, timeout=120.0) if key \
                else anthropic.Anthropic(max_retries=1, timeout=120.0)
        except Exception:  # noqa: BLE001
            return None

    def _searcher(self):
        """Guide search with the selected provider if it can search, else any saved Claude/OpenAI key.
        Returns (callable(query) -> SearchResult, provider name) or (None, "")."""
        order = [self._prov()] + [p for p in ("claude", "openai") if p != self._prov()]
        for prov in order:
            if not PROVIDERS[prov].can_search or not (secrets_store.load_key(prov)
                                                     or secrets_store.env_key_present(prov)):
                continue
            if prov == "claude":
                client = self._claude_client()
                if client is None:
                    continue
                model = self._model_id() if self._prov() == "claude" else DEFAULT_MODEL
                game = self._game().search_name
                return (lambda q: find_guides(client, q, game=game, model=model, pricing=estimate_cost)), "Claude"
            import openai
            client = openai.OpenAI(api_key=secrets_store.resolve_key("openai"), max_retries=1, timeout=120.0)
            game = self._game().search_name
            return (lambda q: find_guides_openai(client, q, game=game)), "OpenAI"
        return None, ""

    def _make_brain(self, rules: str | None = None):
        """Brain for the selected provider/model. Shows a message and returns None on failure."""
        prov = self._prov()
        info = PROVIDERS[prov]
        key = secrets_store.resolve_key(prov)
        # Claude may also use an `ant auth login` profile; a local OpenAI-compatible server may need no key.
        if key is None and prov not in ("claude", "custom") and not info.local:
            QMessageBox.information(self, "API key", f"No {info.name} key is saved yet.\n\nPaste one in the AI tab.\n\n{EXAMPLES}")
            self.tabs.setCurrentWidget(self.claude_tab)
            self.key_edit.setFocus()
            return None
        try:
            return make_brain(prov, self._model_id(), self.effort.currentText(), key, rules,
                              self.base_url.text().strip() or None)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "AI client", f"Could not create the {info.name} client:\n{exc}")
            return None

    def _busy(self, busy: bool) -> None:
        for b in (self.plan_btn, self.find_btn, self.fetch_btn, self.paste_guide_btn):
            b.setEnabled(not busy)

    def on_find_guides(self) -> None:
        objective = self.objective.text().strip()
        if not objective:
            self._log("Enter an objective first, then Find guides.")
            return
        searcher, via = self._searcher()
        fetch_client = self._claude_client()
        games = self._game_names()
        self._busy(True)
        self.guide_status.setText("Looking for a Leonida guide on E-Arena…" if searcher is None
                                  else f"Searching guide sites (E-Arena first, then with {via})…")

        def work() -> None:
            try:
                match = find_leonida_guide(objective, games)  # free, before any paid search
                if match is not None:
                    self.bridge.guide_queue.emit(plan_from_guide(match.guide, match.targets))
                    return
                if searcher is None:
                    self.bridge.notice.emit("Find guides", "Guide search needs a Claude or OpenAI key (saved in "
                                            "the AI tab). Without one, paste a guide URL and press Fetch.")
                    return
                res = searcher(objective)
                for h in res.hits:
                    self.bridge.log.emit(f"  found [{h.site}] {h.title}\n    {h.url}")
                if not res.hits:
                    self.bridge.guide_done.emit(None, res.note)
                    return
                guides, errors = fetch_many(res.hits, limit=2, client=fetch_client, pricing=estimate_cost)
                for e in errors:
                    self.bridge.log.emit(f"  could not read {e}")
                self.bridge.log.emit(f"Guide search via {via}: {res.searches} search(es), est. ${res.cost_usd:.3f}")
                g = combine_guides(guides)
                self.bridge.guide_done.emit(g, "" if g else "found guides but none could be read")
            except Exception as exc:  # noqa: BLE001 - SDK errors differ per provider
                self.bridge.guide_done.emit(None, f"search failed: {exc}")

        threading.Thread(target=work, name="GuideSearch", daemon=True).start()

    def on_plan(self) -> None:
        request = self.achievement.text().strip()
        if not request and (self.guide is None or self.guide.structured is None):
            self._log("Type the achievement / trophy you want first.")
            return
        if self.agent is not None:
            QMessageBox.information(self, "Plan", "Stop the agent before planning a new achievement.")
            return
        if not self._replace_queue_ok():
            return
        guides = [self.guide] if self.guide is not None else []
        games = self._game_names()
        self._busy(True)
        self.queue_status.setText("Planning… (looking for a Leonida guide first)")

        def work() -> None:
            try:
                res = plan_without_ai(request, guides, games, lambda q: find_leonida_guide(q, games))
            except Exception as exc:  # noqa: BLE001 - never block the normal plan
                log.warning("Leonida guide lookup failed: %r", exc)
                res = None
            if res is not None:
                self.bridge.plan_done.emit(res)
            else:
                self.bridge.plan_needs_ai.emit(request)

        threading.Thread(target=work, name="GuideLookup", daemon=True).start()

    @Slot(str)
    def _plan_with_ai(self, request: str) -> None:
        """Second half of Plan it: search the guide sites and let the AI write the steps."""
        self._busy(False)
        self._refresh_queue()
        if self.agent is not None:
            self._log("Planning cancelled: the agent was started meanwhile.")
            return
        searcher, via = self._searcher()
        if searcher is None and self.guide is None:
            QMessageBox.information(self, "Plan it", "Finding guides needs a Claude or OpenAI key. With "
                                    f"{PROVIDERS[self._prov()].name} only: paste a guide URL, press Fetch, "
                                    "then Plan it - the plan is built from that guide.")
            return
        llm = self._make_brain()
        if llm is None:
            return
        guides = [self.guide] if self.guide is not None else []
        game_name = self._game().search_name
        fetch_client = self._claude_client()
        self._busy(True)
        self.queue_status.setText("Planning… (" + (f"searching guides with {via}, " if searcher else "")
                                  + f"building steps with {llm.model})")
        threading.Thread(target=lambda: self.bridge.plan_done.emit(plan_achievement(
            llm, request, searcher=searcher, game=game_name, guides=guides, fetch_client=fetch_client,
            pricing=estimate_cost,
            progress=self.bridge.plan_progress.emit)), name="Planner", daemon=True).start()

    @Slot(object)
    def on_plan_done(self, res: PlanResult) -> None:
        self._busy(False)
        if res.error or res.plan is None:
            self._log(f"Plan failed: {res.error}")
            self.queue_status.setText(f"Plan failed: {res.error}")
            return
        if self.agent is not None:  # started while the plan was being made
            self._log("Plan not used: the agent was started meanwhile. Stop it, then press Plan it again.")
            self._refresh_queue()
            return
        plan = res.plan
        self.queue = res.queue
        self._log(f"PLAN '{plan.achievement}': {plan.summary}"
                  + (f"\n  CAVEATS: {plan.caveats}" if plan.caveats else "")
                  + ("" if plan.autopilot_suitable else "\n  WARNING: parts of this probably need you to play.")
                  + "".join(f"\n  {i}. {t.name}" for i, t in enumerate(self.queue.targets, 1)))
        have = self.queue.recorded(self.store)
        if have:
            self._log(f"  {len(have)} of these are already in your records and will be skipped.")
        if res.guides:
            g = res.guides[0]
            self.guide = combine_guides(res.guides)
            self.url.setText(g.url)
            self.guide_status.setText(
                f"{g.title} · {len(self.queue)} of {len(g.structured.targets)} targets queued · {g.source}"
                if len(res.guides) == 1 and g.structured is not None else
                f"{len(res.guides)} guide(s): " + ", ".join(x.source for x in res.guides))
        if self.queue.targets:
            self.objective.setText(self.queue.targets[0].objective)
        self._refresh_queue()
        self._save_settings()

    def _selected_targets(self) -> list[Target]:
        rows = sorted({i.row() for i in self.queue_list.selectedIndexes()})
        return [self.queue.targets[r] for r in rows if r < len(self.queue.targets)]

    def on_queue_add(self) -> None:
        text = self.objective.text().strip()
        if not text:
            return
        self.queue.add(Target(objective=text, guide_urls=[self.url.text().strip()] if self.url.text().strip() else []))
        if self.guide is not None:
            self.queue.targets[-1].guide = self.guide
        self._refresh_queue()

    def on_queue_have(self) -> None:
        for t in self._selected_targets():
            t.status, t.note = "already_collected", "marked by you"
            self.store.mark(t.name, "already_collected", how="manual", kind=t.kind, uid=t.uid)
        self._refresh_queue()

    def on_queue_reset(self) -> None:
        for t in self._selected_targets():
            t.status, t.note = "pending", ""
            rec = self.store.get(t.name, t.uid)
            if rec is not None and rec.how == "manual":
                self.store.remove(t.name, t.uid)
        self._refresh_queue()

    def on_queue_remove(self) -> None:
        for t in self._selected_targets():
            self.queue.targets.remove(t)
        self._refresh_queue()

    def on_queue_clear(self) -> None:
        if self.queue.targets and QMessageBox.question(self, "Clear queue", "Remove every target from the "
                                                       "queue? (Your collected records are kept.)") \
                == QMessageBox.StandardButton.Yes:
            self.queue = MissionQueue()
            self._refresh_queue()

    @Slot()
    def _refresh_queue(self) -> None:
        self._show_no_ai()
        self.queue_list.clear()
        for t in self.queue.targets:
            self.queue_list.addItem(t.label())
            self.queue_list.item(self.queue_list.count() - 1).setToolTip(t.objective)
        c = self.queue.counts()
        rec = self.store.summary()
        if self.queue.targets:
            text = (f"{len(self.queue)} targets · {c.get('pending', 0) + c.get('active', 0)} to do · "
                    f"{c.get('collected', 0)} collected · {c.get('already_collected', 0)} already had · "
                    f"{c.get('not_found', 0)} not found")
        else:
            text = "Empty: Start runs the single objective above. Plan an achievement or Add objective to queue."
        text += f"\nYour records: {sum(rec.values())} done (" + (", ".join(f"{v} {k}" for k, v in rec.items())
                                                                 or "none yet") + ")"
        self.queue_status.setText(text)
        running = self.agent is not None
        for b in (self.q_add_btn, self.q_have_btn, self.q_reset_btn, self.q_remove_btn, self.q_clear_btn,
                  self.plan_btn):
            b.setEnabled(not running)

    def on_open_report(self) -> None:
        path = self._last_report
        if path is None:
            reports = sorted(REPORTS_DIR.glob("*/report.html")) if REPORTS_DIR.exists() else []
            path = reports[-1] if reports else None
        if path is None:
            self._log("No session report yet - one is written every time the agent stops.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def on_progress_report(self) -> None:
        self.store.load()
        path = progress_report(self.store)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # ------------------------------------------------------------ about / updates
    def on_about(self) -> None:
        dlg = self._about = AboutDialog(self, self.settings.value("update_auto_check", True, type=bool),
                                        updater.install_kind(), self._beta_channel())
        dlg.check_btn.clicked.connect(lambda: self.check_for_updates(manual=True))
        dlg.beta.toggled.connect(lambda on: self.settings.setValue("update_beta", on))
        dlg.exec()
        self.settings.setValue("update_auto_check", dlg.auto.isChecked())
        self.settings.setValue("update_beta", dlg.beta.isChecked())
        self._about = None

    def _beta_channel(self) -> bool:
        """True when the user asked to be offered test builds (GitHub pre-releases) too."""
        return self.settings.value("update_beta", False, type=bool)

    def check_for_updates(self, manual: bool) -> None:
        if self._about is not None:
            self._about.check_btn.setEnabled(False)
            self._about.set_status("Checking GitHub for a newer version…")

        beta = self._beta_channel()

        def work() -> None:
            try:
                self.bridge.update_checked.emit(updater.check_latest(include_beta=beta), "", manual)
            except Exception as exc:  # noqa: BLE001 - network problems must never bother the user
                self.bridge.update_checked.emit(None, str(exc), manual)

        threading.Thread(target=work, name="UpdateCheck", daemon=True).start()

    @Slot(object, str, bool)
    def on_update_checked(self, rel, err: str, manual: bool) -> None:
        dlg = self._about
        if dlg is not None:
            dlg.check_btn.setEnabled(True)
        if err:
            if dlg is not None:
                dlg.set_status(f"Could not check: {err}", ui.WARN)
            if manual:
                self._log(f"Update check failed: {err}")
            return
        self.settings.setValue("update_last_check", time.time())
        if rel is None or not rel.newer:
            text = (f"You have the latest version (v{__version__})." if rel is not None
                    else f"No release has been published yet (you have v{__version__}).")
            if dlg is not None:
                dlg.set_status("✓ " + text, ui.SUCCESS)
            if manual and dlg is None:
                self._log(text)
            return
        link = f'<a style="color:{ui.ACCENT}" href="{rel.url}">release notes</a>'
        what = "Test build" if rel.prerelease else "Version"
        if dlg is not None:
            dlg.set_status(f"{what} {rel.version} is available ({link}).", ui.INFO)
        if not manual and self.settings.value("update_skip", "") == rel.version:
            self._log(f"{what} {rel.version} is available (skipped). Update from About when you want it.")
            return
        self._log(f"UPDATE: {what.lower()} {rel.version} is available (you have {__version__}).")
        self._offer_update(rel, manual)

    def _offer_update(self, rel, manual: bool) -> None:
        notes = rel.notes.strip()
        if len(notes) > 1200:
            notes = notes[:1200].rsplit("\n", 1)[0] + "\n…"
        test = getattr(rel, "prerelease", False)
        box = QMessageBox(QMessageBox.Icon.Information, "Test build available" if test else "Update available",
                          f"Leonida {rel.version}{' (test build)' if test else ''} is available - you have "
                          f"{__version__}.", parent=self)
        warn = ("This is a test build for trying new features early: it may have bugs. Untick \"Include test "
                "builds\" in About to go back to normal releases.\n\n") if test else ""
        box.setInformativeText(warn + (notes or "No release notes.") + "\n\nUpdating closes Leonida, installs the "
                               "new version in a console window and starts it again. Your settings, keys, records "
                               "and footage are kept.")
        update = box.addButton("Update now", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        skip = None if manual else box.addButton("Skip this version", QMessageBox.ButtonRole.DestructiveRole)
        box.exec()
        if box.clickedButton() is update:
            self.start_update(rel)
        elif skip is not None and box.clickedButton() is skip:
            self.settings.setValue("update_skip", rel.version)
            self._log(f"Version {rel.version} skipped - you can still update from About.")

    def start_update(self, rel) -> None:
        if self.agent is not None:
            QMessageBox.information(self, "Update", "Stop the agent before updating.")
            return
        kind = updater.install_kind()
        if kind == "frozen":
            if not rel.build_url():
                QMessageBox.information(self, "Update", f"Release {rel.version} has no download for this PC yet."
                                        f"\n\nRelease page: {rel.url}")
                return
            self._log(f"Downloading Leonida {rel.version}… (Leonida restarts when it is ready)")
            if self._about is not None:
                self._about.set_status(f"Downloading {rel.version}…", ui.INFO)

            def work() -> None:
                try:
                    new_dir = updater.stage_build(rel, log=self.bridge.log.emit)
                    self.bridge.update_staged.emit(rel, str(new_dir), "")
                except Exception as exc:  # noqa: BLE001
                    self.bridge.update_staged.emit(rel, "", str(exc))

            threading.Thread(target=work, name="UpdateDownload", daemon=True).start()
            return
        if kind == "git":
            blocker = updater.git_blocker()
            if blocker:
                QMessageBox.information(self, "Update", f"Leonida can't update this git checkout by itself: "
                                        f"{blocker}.\n\nRelease page: {rel.url}")
                return
        try:
            updater.launch_update(rel)
        except OSError as exc:
            QMessageBox.critical(self, "Update", f"Could not start the updater:\n{exc}")
            return
        self._log(f"Updating to {rel.version} - Leonida will restart.")
        self._save_settings()
        self.close()

    @Slot(object, str, str)
    def on_update_staged(self, rel, new_dir: str, err: str) -> None:
        if err:
            self._log(f"Update failed: {err}")
            QMessageBox.warning(self, "Update", f"The update could not be downloaded:\n{err}\n\nRelease page: {rel.url}")
            return
        if self.agent is not None:
            self._log("Update downloaded but the agent is running - update again from About when it is stopped.")
            return
        try:
            updater.launch_frozen_update(rel, Path(new_dir))
        except OSError as exc:
            QMessageBox.critical(self, "Update", f"Could not start the updater:\n{exc}")
            return
        self._log(f"Installing {rel.version} - Leonida will restart.")
        self._save_settings()
        if self._about is not None:
            self._about.accept()
        self.close()

    # ------------------------------------------------------------- footage lab
    def _refresh_recordings(self) -> None:
        current = self.lab_rec.currentData()
        self.lab_rec.blockSignals(True)
        self.lab_rec.clear()
        for path in list_recordings():
            try:
                rec = Recording.load(path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                log.warning("The recording %s cannot be read and is left out: %r", path, exc)
                continue
            self.lab_rec.addItem(rec.summary(), str(path))
        idx = self.lab_rec.findData(current) if current else -1
        self.lab_rec.setCurrentIndex(idx if idx >= 0 else 0)
        self.lab_rec.blockSignals(False)
        self._on_lab_rec_changed()

    def _on_lab_rec_changed(self) -> None:
        path = self.lab_rec.currentData()
        self.lab_recording = Recording.load(Path(path)) if path else None
        rec = self.lab_recording
        has = rec is not None and bool(rec.samples)
        for w in (self.lab_slider, self.lab_next_btn, self.lab_save_btn, self.lab_copy_btn, self.lab_replay_btn,
                  self.lab_report_btn, self.lab_folder_btn):
            w.setEnabled(has)
        if not has:
            self.lab_info.setText("No recording yet: tick 'Record footage' below and run a session (Dry run is "
                                  "fine). Every frame the AI looks at is saved here.")
            return
        self.lab_slider.blockSignals(True)
        self.lab_slider.setMaximum(len(rec.samples) - 1)
        self.lab_slider.setValue(0)
        self.lab_slider.blockSignals(False)
        self._lab_show(0)

    def _lab_index(self) -> int:
        return self.lab_slider.value()

    def _lab_show(self, i: int) -> None:
        rec = self.lab_recording
        if rec is None or not rec.samples:
            return
        s = rec.samples[max(0, min(i, len(rec.samples) - 1))]
        frame = cv2.imdecode(np.frombuffer(rec.frame_bytes(s), np.uint8), cv2.IMREAD_COLOR)
        self._lab_frame = frame
        if frame is not None and self.tabs.currentWidget() is self.lab_tab:
            # The overlay uses the selected game and the Capture tab's minimap box, so both can be tuned on
            # recorded frames.
            minimap_cfg, compass_cfg = self._vision()
            compass = CompassTracker(compass_cfg).analyze(frame) if compass_cfg.enabled else None
            out = draw_overlay(frame, GpsTracker(minimap_cfg).analyze(frame), compass)
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.video.set_image(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
        d = s.decision or {}
        seen = ", ".join((d.get("pickups_seen") or []) + [f"🏆 {t}" for t in d.get("trophies_seen") or []]
                          + [f"⚠ {h}" for h in d.get("hazards_seen") or []])
        lab = rec.labels.get(s.id)
        self.lab_info.setText(
            f"#{s.id} of {len(rec.samples)} · {s.target or s.objective[:60]} · "
            f"{'labelled' if lab else 'not labelled'} ({len(rec.labels)} labelled)\n"
            + (f"AI said: {d.get('action')} · {d.get('target_status')}" + (f" · saw {seen}" if seen else "")
               + f"\n{d.get('observation', '')}" if d else f"AI error: {s.error}"))
        lab = lab or Label()
        self.lab_actions.setText(", ".join(lab.actions or []))
        self.lab_status.setCurrentIndex(max(0, self.lab_status.findData(lab.target_status or "")))
        self.lab_pickups.setText(self._lab_list_text(lab.pickups))
        self.lab_trophies.setText(self._lab_list_text(lab.trophies))
        self.lab_hazards.setText(self._lab_list_text(lab.hazards))
        self.lab_note.setText(lab.note)

    @staticmethod
    def _lab_list_text(items: list[str] | None) -> str:
        return "" if items is None else ("none" if not items else ", ".join(items))

    @staticmethod
    def _lab_list(text: str) -> list[str] | None:
        t = text.strip()
        if not t:
            return None
        return [] if t.lower() in ("none", "-", "0") else split_list(t)

    def on_lab_copy(self) -> None:
        rec = self.lab_recording
        if rec is None:
            return
        d = rec.samples[self._lab_index()].decision or {}
        self.lab_actions.setText(d.get("action", ""))
        self.lab_status.setCurrentIndex(max(0, self.lab_status.findData(d.get("target_status", ""))))
        self.lab_pickups.setText(self._lab_list_text(d.get("pickups_seen") or []))
        self.lab_trophies.setText(self._lab_list_text(d.get("trophies_seen") or []))
        self.lab_hazards.setText(self._lab_list_text(d.get("hazards_seen") or []) if "hazards_seen" in d else "")

    def on_lab_save(self) -> None:
        rec = self.lab_recording
        if rec is None:
            return
        s = rec.samples[self._lab_index()]
        actions = split_list(self.lab_actions.text())
        allowed = set(get_args(Action))
        bad = [a for a in actions if a not in allowed]
        if bad:
            QMessageBox.warning(self, "Label", f"Unknown action(s): {', '.join(bad)}\n\nUse: {', '.join(sorted(allowed))}")
            return
        hazards = self._lab_list(self.lab_hazards.text())
        bad_hazards = [h for h in (hazards or []) if h not in HAZARD_KINDS]
        if bad_hazards:
            QMessageBox.warning(self, "Label", f"Unknown hazard category(s): {', '.join(bad_hazards)}\n\n"
                                f"Use: {', '.join(HAZARD_KINDS)}")
            return
        rec.set_label(s.id, Label(actions=actions or None, target_status=self.lab_status.currentData() or None,
                                  pickups=self._lab_list(self.lab_pickups.text()),
                                  trophies=self._lab_list(self.lab_trophies.text()),
                                  hazards=hazards,
                                  note=self.lab_note.text().strip()))
        if self._lab_index() < self.lab_slider.maximum():
            self.lab_slider.setValue(self._lab_index() + 1)
        else:
            self._lab_show(self._lab_index())

    def on_lab_next_unlabelled(self) -> None:
        rec = self.lab_recording
        if rec is None:
            return
        n = len(rec.samples)
        for k in range(1, n + 1):
            i = (self._lab_index() + k) % n
            if rec.samples[i].id not in rec.labels:
                self.lab_slider.setValue(i)
                return
        self._log("Lab: every frame of this recording is labelled.")

    def on_lab_replay(self) -> None:
        rec = self.lab_recording
        if rec is None or not rec.samples:
            return
        if self.agent is not None:
            QMessageBox.information(self, "Replay", "Stop the agent before replaying footage.")
            return
        ids = [s.id for s in rec.samples if not self.lab_labelled_only.isChecked() or s.id in rec.labels]
        if not ids:
            QMessageBox.information(self, "Replay", "No labelled frames yet - label some or untick "
                                    "'Only labelled frames'.")
            return
        prov, model = self._prov(), self._model_id()
        info = PROVIDERS[prov]
        est = labmod.estimate_replay(rec, prov, model, ids)
        cost = f"about {info.currency}{est:.3f} (rough estimate)" if est is not None else "unknown (not in the price list)"
        if QMessageBox.question(self, "Replay footage",
                                f"Ask {info.name} / {model} about {len(ids)} recorded frame(s)?\n\n"
                                f"Cost: {cost}, billed to your {info.name} account.") \
                != QMessageBox.StandardButton.Yes:
            return
        brain = self._make_brain(rules=rec.meta.get("rules"))
        if brain is None:
            return
        self._lab_stop = threading.Event()
        self.lab_replay_btn.setEnabled(False)
        self.lab_stop_btn.setEnabled(True)
        self._log(f"Lab: replaying {len(ids)} frames with {info.name} / {model}…")

        def work() -> None:
            try:
                run = labmod.replay(rec, brain, prov, ids, workers=3, stop=self._lab_stop,
                                    progress=lambda i, n, s: self.bridge.lab_progress.emit(f"  [{i}/{n}] {s}"))
                self.bridge.lab_done.emit(run, "")
            except Exception as exc:  # noqa: BLE001
                self.bridge.lab_done.emit(None, repr(exc))

        threading.Thread(target=work, name="LabReplay", daemon=True).start()

    @Slot(object, str)
    def on_lab_done(self, run, err: str) -> None:
        self.lab_replay_btn.setEnabled(True)
        self.lab_stop_btn.setEnabled(False)
        rec = self.lab_recording
        if run is None or rec is None:
            self._log(f"Lab: replay failed - {err}")
            return
        sc = labmod.score(rec, run, labmod.recorded_run(rec))
        self._log("Lab result: " + " · ".join(f"{k} {v}" for k, v in sc.row().items()))
        path = labmod.write_report(rec)
        self._log(f"Lab: comparison report -> {path}")

    def on_lab_report(self) -> None:
        if self.lab_recording is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(labmod.write_report(self.lab_recording))))

    def _on_tab_changed(self) -> None:
        """While the Lab tab is open (and the agent is idle) the video view shows recorded frames."""
        if self.agent is not None:
            return
        if self.tabs.currentWidget() is self.lab_tab:
            self._preview_timer.stop()
            self._lab_show(self._lab_index())
        elif self._preview_cap is not None and not self._preview_timer.isActive():
            self._preview_timer.start(50)

    def _load_guides(self, urls: list[str]) -> Guide | None:
        """Agent's guide loader (planner worker thread): direct fetch, Claude web_fetch if blocked."""
        guides, errors = fetch_many([GuideHit(u, u) for u in urls], limit=2, client=self._fetch_client,
                                    pricing=self._track_cost)
        for e in errors:
            self.bridge.log.emit(f"  could not read {e}")
        return combine_guides(guides)

    def _track_cost(self, model: str, usage) -> float:
        cost = estimate_cost(model, usage)  # Claude web_fetch, billed in USD
        if self.recorder is not None and self.recorder.currency == "$":
            self.recorder.cost_usd += cost
        return cost

    @staticmethod
    def _parse_rect(text: str, name: str) -> tuple[float, float, float, float]:
        try:
            vals = tuple(float(v) for v in text.replace(";", ",").split(","))
        except ValueError:
            vals = ()
        if len(vals) != 4 or not all(0.0 <= v <= 1.0 for v in vals) or vals[0] >= vals[2] or vals[1] >= vals[3]:
            raise ValueError(f"{name} must be 4 fractions: x0, y0, x1, y1 with x0<x1, y0<y1")
        return vals  # type: ignore[return-value]

    def _parse_roi(self) -> tuple[float, float, float, float]:
        return self._parse_rect(self.roi.text(), "Minimap box")

    def _parse_video_area(self) -> tuple[float, float, float, float] | None:
        text = self.video_area.text().strip().lower()
        return None if text in ("", "auto") else self._parse_rect(text, "Video area")

    def _fill_characters(self, current: str | None = None) -> None:
        names = [c.name for c in BehaviourConfig.parse_characters(self.bh_chars.text())]
        keep = current if current is not None else self.bh_current.currentText()
        self.bh_current.blockSignals(True)
        self.bh_current.clear()
        self.bh_current.addItems(names)
        self.bh_current.setCurrentText(keep)
        self.bh_current.blockSignals(False)

    def _behaviour(self) -> BehaviourConfig:
        """The Behaviour tab as a config (also what is saved)."""
        cfg = BehaviourConfig(polite=self.bh_polite.isChecked(), greet_button=self.bh_greet.currentText(),
                              defuse=self.bh_defuse.isChecked(), fight_back=self.bh_fight.isChecked(),
                              characters=BehaviourConfig.parse_characters(self.bh_chars.text()),
                              current_character=self.bh_current.currentText().strip(),
                              auto_switch=self.bh_switch.isChecked())
        for key, (on, text, every) in self.bh_care.items():
            rule = cfg.care[key]
            rule.enabled, rule.every_min = on.isChecked(), every.value()
            rule.objective = text.text().strip() or rule.objective
        return cfg

    def _profile(self):
        """The selected platform profile (how video and input travel)."""
        return platform_profile(self.platform.currentData())

    def _game(self):
        """The selected game profile (window, controls and HUD notes)."""
        return game_profile(self.game.currentData())

    def _game_from_settings(self):
        return game_profile(self.settings.value("game", DEFAULT_GAME))

    def _saved_roi(self, game) -> str:
        """Minimap box for a game: what you tuned for it, else the profile's default."""
        saved = self.settings.value(f"roi/{game.key}", "") or (
            self.settings.value("roi_v2", "") if game.key == DEFAULT_GAME else "")
        return saved or ", ".join(f"{v:g}" for v in game.minimap_roi)

    def _hud(self, game=None) -> HudOverrides:
        """What you calibrated for a game (arrow position, look-ahead, route colours)."""
        game = game or self._game()
        return HudOverrides.from_json(self.settings.value(f"hud/{game.key}", ""))

    def _vision(self):
        """(MinimapConfig, CompassConfig) for the selected game with the Capture tab's minimap box and
        your calibration."""
        try:
            roi = self._parse_roi()
        except ValueError:
            roi = None
        return self._game().vision(roi, self._hud())

    def on_calibrate(self) -> None:
        from calibrate_dialog import CalibrationDialog

        game = self._game()
        on_lab = self.tabs.currentWidget() is self.lab_tab
        frame = getattr(self, "_lab_frame", None) if on_lab else getattr(self, "_last_raw_frame", None)
        source = None if on_lab or self.agent is not None else (lambda: getattr(self, "_last_raw_frame", None))
        if frame is None:
            QMessageBox.information(self, "Calibrate", "No picture yet. Open the game (or the Remote Play / "
                                    "capture window) so the preview shows it, or open a recording in the Lab, "
                                    "then press Calibrate again.")
            return
        try:
            roi = self._parse_roi()
        except ValueError:
            roi = game.minimap_roi
        dlg = CalibrationDialog(game, frame, roi, self._hud(game), frame_source=source, parent=self)
        ui.style_title_bar(dlg)
        if dlg.exec() != CalibrationDialog.DialogCode.Accepted:
            return
        self.roi.setText(", ".join(f"{v:g}" for v in dlg.roi))
        self.settings.setValue(f"roi/{game.key}", self.roi.text())
        self.settings.setValue(f"hud/{game.key}", "" if dlg.hud.empty else dlg.hud.to_json())
        self._update_game_hint()
        self._log(f"Calibration saved for {game.name}: minimap box {self.roi.text()}; colours: "
                  f"{', '.join(n for n in dlg.hud.hsv_ranges(game.route_colors, game.extra_colors) if '~' not in n) or 'none'}")
        if on_lab:
            self._lab_show(self._lab_index())

    def _update_game_hint(self) -> None:
        self._show_no_ai()
        game = self._game()
        notes = []
        if not self._hud(game).empty:
            notes.append("HUD calibrated by you")
        elif not game.calibrated:
            notes.append("HUD values are estimates: press Calibrate… with the game on screen")
        if not game.has_autodrive:
            notes.append("no autodrive")
        if game.custom:
            notes.append("your game")
        self.game_hint.setText(" · ".join(notes))
        self.game_hint.setVisible(bool(notes))
        self.game_buttons["edit"].setEnabled(game.custom)
        self.game_buttons["delete"].setEnabled(game.custom)

    # ------------------------------------------------------------ your games
    def _add_game_items(self) -> None:
        for g in all_games().values():
            self.game.addItem(f"{g.name}  ·  yours" if g.custom else g.name, g.key)

    def _fill_games(self, select: str) -> None:
        """Rebuild the Game list (after adding, importing, editing or deleting) and select a game."""
        self.settings.setValue(f"roi/{self._roi_game}", self.roi.text())  # keep the current box
        self.game.blockSignals(True)
        self.game.clear()
        self._add_game_items()
        self.game.setCurrentIndex(max(0, self.game.findData(select)))
        self.game.blockSignals(False)
        self._roi_game = None  # already saved above
        self._on_game_changed()

    def _reload_games(self) -> None:
        games, problems = custom_games.load_games()
        set_custom_games(games)
        for problem in problems:
            self._log(f"Skipped a saved game: {problem}")

    def on_add_game(self) -> None:
        self._edit_game(None)

    def on_edit_game(self) -> None:
        if self._game().custom:
            self._edit_game(self._game())

    def _edit_game(self, game) -> None:
        from game_editor import GameEditor

        dlg = GameEditor(game, all_games().keys(), parent=self)
        ui.style_title_bar(dlg)
        if dlg.exec() != GameEditor.DialogCode.Accepted or dlg.result_game is None:
            return
        new = dlg.result_game
        try:
            custom_games.save_game(new)
        except (OSError, custom_games.ProfileError) as exc:
            QMessageBox.warning(self, "Game", f"Could not save the game: {exc}")
            return
        self._reload_games()
        self._fill_games(new.key)
        if game is None:
            self._log(f"Added {new.name}. Open the game, then press Calibrate… to set up its minimap.")
            self.windows.setText(", ".join(window_titles_for(self._profile().key, new.key)))
        else:
            self._log(f"Saved changes to {new.name}.")

    def on_export_game(self) -> None:
        game = self._game()
        try:
            roi = self._parse_roi()
        except ValueError:
            roi = game.minimap_roi
        default = str(Path.home() / f"{game.key}{custom_games.SUFFIX}")
        path, _ = QFileDialog.getSaveFileName(self, f"Export {game.name}", default,
                                              "Leonida game (*.leonida-game.json)")
        if not path:
            return
        if not path.endswith(custom_games.SUFFIX):
            path = path.removesuffix(".json") + custom_games.SUFFIX
        try:
            custom_games.write_file(Path(path), game, roi, self._hud(game))
        except OSError as exc:
            QMessageBox.warning(self, "Export", f"Could not write the file: {exc}")
            return
        self._log(f"Exported {game.name} with your calibration -> {path}")

    def on_import_game(self) -> None:
        import html

        path, _ = QFileDialog.getOpenFileName(self, "Import a game", str(Path.home()),
                                              "Leonida game (*.leonida-game.json *.json)")
        if not path:
            return
        try:
            game = custom_games.import_key(custom_games.read_file(Path(path)))
        except custom_games.ProfileError as exc:
            QMessageBox.warning(self, "Import", f"{Path(path).name}: {exc}")
            return
        runs = " and ".join(PLATFORM_PROFILES[p].name for p in game.platforms)
        notes = html.escape(game.prompt_context) or "<i>none</i>"
        box = QMessageBox(QMessageBox.Icon.Question, "Import a game",
                          f"<b>{html.escape(game.name)}</b><br>Runs on: {html.escape(runs)}<br>"
                          f"Window title: {html.escape(', '.join(game.window_titles)) or '-'}<br><br>"
                          f"<b>Notes for the AI</b> (they become part of its instructions, so check them):<br>"
                          f"{notes}", parent=self)
        box.setTextFormat(Qt.TextFormat.RichText)
        replace_btn = keep_btn = None
        if game.key in custom_games.GAME_PROFILES or game.key in all_games():
            replace_btn = box.addButton(f"Replace my {all_games()[game.key].name}",
                                        QMessageBox.ButtonRole.AcceptRole)
            keep_btn = box.addButton("Keep both", QMessageBox.ButtonRole.AcceptRole)
        else:
            replace_btn = box.addButton("Import", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (replace_btn, keep_btn):
            return
        if clicked is keep_btn:
            from dataclasses import replace as dc_replace
            game = dc_replace(game, key=custom_games.unique_key(game.key, all_games()))
        try:
            custom_games.save_game(game)
        except (OSError, custom_games.ProfileError) as exc:
            QMessageBox.warning(self, "Import", f"Could not save the game: {exc}")
            return
        for k in (f"roi/{game.key}", f"hud/{game.key}"):  # the file brings its own calibration
            self.settings.remove(k)
        self._reload_games()
        self._fill_games(game.key)
        self._log(f"Imported {game.name} from {Path(path).name}.")

    def on_delete_game(self) -> None:
        game = self._game()
        if not game.custom:
            return
        if QMessageBox.question(self, "Delete game", f"Delete {game.name} and its calibration from Leonida? "
                                "Export it first if you want to keep a copy.") != QMessageBox.StandardButton.Yes:
            return
        try:
            custom_games.delete_game(game.key)
        except OSError as exc:
            QMessageBox.warning(self, "Delete game", f"Could not delete the file: {exc}")
            return
        self._reload_games()
        self._fill_games(DEFAULT_GAME)
        for k in (f"roi/{game.key}", f"hud/{game.key}"):
            self.settings.remove(k)
        self._log(f"Deleted {game.name}.")

    def _source(self) -> str:
        return self.source.currentData() or "window"

    def _pad_type(self) -> str:
        return self.pad_kind.currentData() or self._profile().pad_type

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
            cfg.cab_limit, cfg.cab_alone = self.cab_limit.value(), self.cab_alone.isChecked()
            cfg.save_slot, cfg.save_after = self.save_slot.text(), self.save_after.isChecked()
            cfg.stream_delay_s = self.stream_delay.value() / 1000

    def _on_platform_changed(self) -> None:
        prof = self._profile()
        self.windows.setText(", ".join(window_titles_for(prof.key, self._game().key)))
        kind = prof.pad_type
        if sys.platform == "win32" and self._pad_type() in ("ds4", "xbox"):
            kind = "xbox" if prof.captures_game_window else "ds4"  # stays with ViGEmBus, as this player chose
        self.pad_kind.setCurrentIndex(max(0, self.pad_kind.findData(kind)))
        self.settings.setValue(f"stream_delay/{self._delay_for}", self.stream_delay.value())
        self._delay_for = prof.key
        self.stream_delay.setValue(self._saved_delay(prof))
        if prof.captures_game_window:
            self.source.setCurrentIndex(0)  # PC: capture the game window itself
        self._log(f"Platform: {prof.name}. {prof.note}")
        self._on_source_changed()

    def _on_game_changed(self) -> None:
        game = self._game()
        prev = getattr(self, "_roi_game", None)
        if prev is not None and prev != game.key:  # keep what you tuned for the previous game
            self.settings.setValue(f"roi/{prev}", self.roi.text())
        self._roi_game = game.key
        self.roi.setText(self._saved_roi(game))
        if self._profile().key not in game.platforms:  # e.g. a PC-only game: capture its own window
            self.platform.setCurrentIndex(max(0, self.platform.findData(game.platforms[0])))
        self.windows.setText(", ".join(window_titles_for(self._profile().key, game.key)))
        self.open_map_btn.setCurrentText(game.open_map)
        self.combo.setText(game.autodrive_combo)
        self.autodrive_long.setEnabled(game.has_autodrive)
        self._update_game_hint()
        self._log(f"Game: {game.name}." + ("" if game.calibrated else " (HUD settings are estimates: press "
                                                                       "Calibrate… in the Capture tab)"))
        self._on_source_changed()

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
                    msg = (f"No window matching: {', '.join(self._titles())}\n\n"
                           "Open it and make sure it is not minimised.")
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

    def _pad_ready_or_dry_ok(self) -> bool:
        """Dry run is off: plug the pad in now. If the driver is missing, say so and let the user choose
        between a dry run and cancelling, instead of silently running with no input reaching the game."""
        pad = self._ensure_controller()
        if not pad.dry_run:
            return True
        box = QMessageBox(QMessageBox.Icon.Warning, "No virtual controller",
                          "Dry run is off, but no controller input can be sent.", parent=self)
        box.setInformativeText((pad.hint or pad.error or "The virtual controller is unavailable.")
                               + "\n\nStart anyway as a dry run (the AI watches and plans, nothing is pressed)?")
        dry = box.addButton("Start as dry run", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is not dry:
            return False
        self.dry_run.setChecked(True)
        return True

    # ------------------------------------------------- manual input test
    def _test_allowed(self, what: str) -> bool:
        if self.agent is not None and self.agent.running:
            QMessageBox.information(self, "Test input", "Stop the agent first.")
            return False
        if self.dry_run.isChecked():
            QMessageBox.information(self, "Test input", "Dry run is on, so nothing would be sent.\n\n"
                                    "Untick Dry run to send a real test input.")
            return False
        target = ("the console via your Remote Play app (keep it open and connected)"
                  if not self._profile().captures_game_window else "the game")
        ok = QMessageBox.question(self, "Send a real input?",
                                  f"This plugs in the virtual controller and sends {what} to {target}.\n\n"
                                  "Make sure nobody else is playing right now.")
        return ok == QMessageBox.StandardButton.Yes

    def _focus_input_window(self) -> int:
        """Bring the window that reads the controller to the front (the Remote Play client, or the PC
        game itself) and return how many ms to wait before sending input."""
        pc = self._profile().captures_game_window
        title = capture.focus_window(self._titles() if pc else capture.INPUT_CLIENT_TITLES, game=pc)
        if title:
            self._log(f"Brought '{title}' to the front so it receives the controller.")
            return 600
        self._log("Could not bring the Remote Play / game window to the front - click it yourself; many "
                  "apps ignore a controller while their window is in the background.")
        return 0

    def _later(self, ms: int, step) -> None:
        """One step of a controller test, unless F12 or Start comes first."""
        number = self._test_n
        QTimer.singleShot(ms, lambda: step() if number == self._test_n else None)

    def _end_test(self) -> None:
        self._test_n += 1
        self._release()
        self.test_combo_btn.setEnabled(True)

    def _test_press(self) -> None:
        name = self.test_btn_pick.currentText()
        if not self._test_allowed(f"one {name} press"):
            return
        pad = self._ensure_controller()
        if pad.dry_run:
            self._log(f"Test input: controller unavailable. {pad.hint or pad.error}")
            return
        delay = self._focus_input_window()

        def press() -> None:
            pad.hold(name)
            QTimer.singleShot(150, pad.release_all)
            QTimer.singleShot(1500, self._unplug_after_test)
            self._log(f"Test input: pressed {name} once ({PAD_LABELS.get(pad.pad_type, pad.pad_type)}).")

        self._later(delay, press)

    def _test_combo(self) -> None:
        try:
            steps = parse_combo(self.combo.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Autodrive sequence", str(exc))
            return
        text = combo_text(steps)
        rolls = self._game().autodrive_bars
        if not self._test_allowed(f"the autodrive sequence ({text})" + (
                ". The vehicle rolls forward for a few seconds: get in one first, with a destination set and the "
                "road ahead clear" if rolls else "")):
            return
        pad = self._ensure_controller()
        if pad.dry_run:
            self._log(f"Test input: controller unavailable. {pad.hint or pad.error}")
            return
        self.test_combo_btn.setEnabled(False)
        delay = self._focus_input_window()
        self._log(f"Test input: sending {text}")
        if rolls:  # a firm press starts the engine, gentle gas keeps it rolling
            self._later(delay, lambda: pad.set_axes(rt=0.7))
            self._later(delay + 500, lambda: pad.set_axes(rt=ROLL_GAS))
            delay += 2500
        for op, name, pause in press_plan(steps, 0.6):  # all on the GUI timer
            self._later(delay, lambda f=pad.hold if op == "hold" else pad.release, n=name: f(n))
            delay += int(pause * 1000)
        self._later(delay, pad.release_all)
        self._later(delay, lambda: (self.test_combo_btn.setEnabled(True),
                                          self._log("Test input: sequence done."),
                                          self._unplug_after_test()))

    def _unplug_after_test(self) -> None:
        if self.unplug_after_run.isChecked() and (self.agent is None or not self.agent.running):
            self._unplug_pad()  # never pull the pad out from under a run

    # ------------------------------------------------------------ co-pilot
    def _start_copilot(self) -> None:
        if self.copilot is not None:
            return
        if self.controller is not None and not self.controller.dry_run:
            self._unplug_pad()  # replugged at the next Start/Test, so co-pilot can tell it from yours
        self.copilot = Copilot(pad_getter=lambda: self.controller, log_fn=self.bridge.log.emit,
                               prefer_name=self.copilot_pick.currentText(), idle_s=self.copilot_idle.value())
        self.copilot.start()
        QTimer.singleShot(1500, self._fill_copilot_pads)

    def _stop_copilot(self) -> None:
        if self.copilot is not None:
            self.copilot.stop()
            self.copilot = None
            self._release()

    def on_copilot_toggled(self, on: bool) -> None:
        if self.agent is not None and self.agent.running:
            self._log("Co-pilot changes take effect at the next Start.")
        if on:
            self._start_copilot()
        else:
            self._stop_copilot()
            self._log("Co-pilot off: your controller is no longer passed through.")

    def _fill_copilot_pads(self) -> None:
        if self.copilot is None:
            return
        current = self.copilot_pick.currentText()
        names = [p.name for p in self.copilot.pads]
        self.copilot_pick.clear()
        self.copilot_pick.addItems(names or ([current] if current else []))
        if current in names:
            self.copilot_pick.setCurrentText(current)
        if not names:
            self._log("Co-pilot: no controller found. Connect yours to the PC (and allow Leonida in HidHide), "
                      "then press Refresh." if not self.copilot.error else self.copilot.error)

    def on_unplug_clicked(self) -> None:
        if self.agent is not None and self.agent.running:
            QMessageBox.information(self, "Unplug controller", "Stop the agent first.")
            return
        if self.controller is None or self.controller.dry_run:
            self._log("No virtual controller is connected.")
            self._unplug_pad()
            return
        self._unplug_pad()

    def _simple_goal(self) -> Goal | None:
        """The goal when fixed rules can reach it, without the AI. A queue always needs the AI."""
        if any(not t.finished for t in self.queue.targets):
            return None
        return understand(self.objective.text(), self._game())

    def _show_no_ai(self, _text: str = "") -> None:
        self.no_ai.setVisible(self._simple_goal() is not None)

    def _nothing_says_where(self, target, objective: str, game: str) -> str:
        """Why the AI would have to look for a numbered item ('Letter Scrap #12') blindly, or "" when the
        objective, the guide, a note or the place list helps."""
        item = numbered_item(objective)
        if item is None or item[1] or place_notes(objective, game):
            return ""
        if target is not None and (target.location_hint or target.guide_urls):
            return ""
        guide = (target.guide if target is not None else None) or self.guide
        if guide is not None and covers(guide, objective):
            return ""
        notes = self.learned.notes_for(game, objective, mine_only=not self.use_learned.isChecked()) \
            if self.learned is not None else ""
        if notes and FAILED not in notes:
            return ""
        return (f"No guide is loaded, so nothing says where {item[0]} is." if guide is None
                else f"The loaded guide, '{guide.title[:80]}', does not mention {item[0]}.")

    def on_start(self) -> None:
        if self.agent and self.agent.running:  # resume from pause / e-stop
            self.agent.set_paused(False)
            self._set_state("running")
            self._log("Resumed.")
            return
        use_queue = any(not t.finished for t in self.queue.targets)
        objective = self.objective.text().strip()
        if use_queue:
            objective = next(t for t in self.queue.targets if not t.finished).objective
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
                          cab_limit=self.cab_limit.value(), cab_alone=self.cab_alone.isChecked(),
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
        if not self.dry_run.isChecked() and not self._pad_ready_or_dry_ok():
            return
        rules = system_rules(prof.button_legend, open_map, self.combo.text().strip(),
                             game_name=game.name, game_context=game.ai_context(),
                             behaviour=bcfg.prompt_section(), couple=game.couple, workout=game.workout)
        prov = self._prov()
        info = PROVIDERS[prov]
        m = info.model(self._model_id())
        goal = self._simple_goal()
        if goal is None and m is not None and not m.vision:
            QMessageBox.warning(self, "Model", f"{m.id} is text only: it can plan achievements but cannot see "
                                "the screen. Pick a model with vision in the AI tab to drive.")
            self.tabs.setCurrentWidget(self.claude_tab)
            return
        missing = self._nothing_says_where(next(t for t in self.queue.targets if not t.finished) if use_queue else None,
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
        self.recorder = SessionRecorder(title=self.queue.title if use_queue and self.queue.title else objective,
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
                           copilot=self.copilot, goal=goal)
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
        what = f"queue '{self.queue.title or 'targets'}' ({len(self.queue)} targets)" if use_queue else f"'{objective}'"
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
        if self.unplug_after_run.isChecked():
            self._unplug_pad()
        else:
            self._release()
            if self.controller is not None and not self.controller.dry_run:
                self._log("The virtual controller stays connected (no buttons held). Press Unplug controller "
                          "under Controls when you want to play with your own controller.")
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
    ui.apply_theme(app)
    win = MainWindow()
    win.show()
    if not testing:
        win.first_start()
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
