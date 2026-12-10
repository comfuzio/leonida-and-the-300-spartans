"""Leonida Autopilot - desktop monitor & control GUI (PySide6).

Run:  .venv\\Scripts\\python app.py
Credentials: paste your API key in the Claude tab (stored in Windows Credential Manager);
ANTHROPIC_API_KEY or an `ant auth login` profile also work.
Global F12 = emergency release of every virtual controller input.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
import threading
import time

import anthropic
import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QImage
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox, QPushButton, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

import secrets_store
import ui
from achievement_planner import PlanResult, plan_achievement
from agent import Agent, AgentConfig, Callbacks
from capture import CARD_PREFIX, GlobalHotkey, list_capture_devices, make_capture
from claude_brain import (DEFAULT_MODEL, EFFORTS, MODELS, ClaudeBrain, estimate_cost, system_rules,
                          verify_credentials)
from controller import BUTTONS
from profiles import DEFAULT_PROFILE, PROFILES, parse_combo
from controller import Controller, PadState
from guide_finder import GuideHit, fetch_many, find_guides
from guide_sources import SOURCES
from ign_scraper import Guide, GuideError, combine_guides, fetch_guide
from missions import MissionQueue, Target
from progress import ProgressStore
from reports import REPORTS_DIR, SessionRecorder, progress_report
from vision_gps import CompassTracker, GpsTracker, MinimapConfig, draw_overlay

log = logging.getLogger("leonida")
LOG_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Leonida" / "logs"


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
    plan_progress = Signal(str)
    queue_changed = Signal()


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
        self.bridge = Bridge()
        self.controller: Controller | None = None  # created at START, per the dry-run box
        self.agent: Agent | None = None
        self.guide: Guide | None = None
        self.store = ProgressStore()
        self.queue = MissionQueue.from_json(self.settings.value("queue", "") or "{}")
        self.recorder: SessionRecorder | None = None
        self._fetch_client: anthropic.Anthropic | None = None
        self._last_report = None
        self._last_preview = 0.0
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

        self.hotkey = GlobalHotkey(self.bridge.hotkey.emit)
        if not self.hotkey.start():
            self._log("WARNING: could not install the global F12 keyboard hook - use the on-screen button.")
        self._log("Dry run is ON by default: the agent watches and plans but sends no controller input.")
        if secrets_store.load_key() is None and not secrets_store.env_key_present():
            self.tabs.setCurrentWidget(self.claude_tab)
            self._log("WARNING: No Claude API key yet - paste it in the Claude tab.")

    # ----------------------------------------------------------- controller
    def _release(self) -> None:
        if self.controller is not None:
            self.controller.release_all()

    def _ensure_controller(self) -> Controller:
        want_dry = self.dry_run.isChecked()
        pad_type = self._pad_type()
        if (self.controller is None or self.controller.dry_run != want_dry
                or self.controller.pad_type != pad_type):
            if self.controller is not None:
                self.controller.close()
            self.controller = Controller(dry_run=want_dry, pad_type=pad_type)
            if self.controller.dry_run:
                why = "" if want_dry else f" ({self.controller.error})"
                self._log(f"Controller: DRY RUN - no inputs will be sent{why}.")
            else:
                kind = "DualShock 4" if pad_type == "ds4" else "Xbox 360"
                self._log(f"Controller: LIVE virtual {kind} pad connected via ViGEmBus.")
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
        subtitle = QLabel("Vision-guided controller agent")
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
        self.t_claude = ui.StatTile("Claude", "0 calls")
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
        self.objective = QLineEdit(self.settings.value("objective", "Collect Letter Scrap #12 following the IGN guide"))
        self.objective.setPlaceholderText("What should the agent achieve?")
        self.url = QLineEdit(self.settings.value("url", ""))
        self.url.setPlaceholderText("https://www.ign.com/wikis/...")
        self.fetch_btn = _button("Fetch", "", 36)
        self.find_btn = _button("Find guides", "", 36)
        self.find_btn.setToolTip("Search " + ", ".join(s.name for s in SOURCES[:8]) + " and more for the "
                                 "objective, and load the best matches (one Claude call + a few web searches).")
        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        url_row.addWidget(self.url, 1)
        url_row.addWidget(self.fetch_btn)
        url_row.addWidget(self.find_btn)
        self.guide_status = QLabel("No guide loaded")
        self.guide_status.setObjectName("hint")
        self.guide_status.setWordWrap(True)
        self.achievement = QLineEdit(self.settings.value("achievement", ""))
        self.achievement.setPlaceholderText("Get me this achievement… e.g. a trophy name or 'all Letter Scraps'")
        self.plan_btn = _button("Plan it", "", 36)
        self.plan_btn.setToolTip("Finds guides for it, reads them and fills the queue with one step per "
                                 "item/step. Items in your records are skipped automatically.")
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
        mf.addRow("Objective", self.objective)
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
        for prof in PROFILES.values():
            self.platform.addItem(prof.name, prof.key)
        self.platform.setCurrentIndex(max(0, self.platform.findData(self.settings.value("platform", DEFAULT_PROFILE))))
        self.source = QComboBox()
        self.source.addItem("Viewer / game window", "window")
        for name in list_capture_devices():
            self.source.addItem(f"Capture device: {name}", CARD_PREFIX + name)
        saved_src = self.settings.value("source", "window")
        self.source.setCurrentIndex(max(0, self.source.findData(saved_src)))
        self.source_hint = QLabel()
        self.source_hint.setObjectName("hint")
        self.source_hint.setWordWrap(True)
        prof = self._profile()
        self.windows = QLineEdit(self.settings.value("windows", ", ".join(prof.window_titles)))
        self.windows.setToolTip("Comma-separated window-title substrings, tried in order")
        self.video_area = QLineEdit(self.settings.value("video_area", "auto"))
        self.video_area.setToolTip("Game video inside the capture window: 'auto' or x0, y0, x1, y1 "
                                   "(fractions). The detected value is shown in the log.")
        self.roi = QLineEdit(self.settings.value("roi_v2", ", ".join(str(v) for v in MinimapConfig().roi)))
        self.roi.setToolTip("Minimap box as fractions of the video area: x0, y0, x1, y1")
        sf.addRow("Platform", self.platform)
        sf.addRow("Video source", self.source)
        sf.addRow("", self.source_hint)
        sf.addRow("Window title", self.windows)
        sf.addRow("Video area", self.video_area)
        sf.addRow("Minimap box", self.roi)
        tabs.addTab(setup, "Capture")

        controls = QWidget()
        cf = _form()
        controls.setLayout(cf)
        self.open_map_btn = QComboBox()
        self.open_map_btn.addItems(sorted(BUTTONS))
        self.open_map_btn.setCurrentText(self.settings.value("open_map", prof.open_map))
        self.combo = QLineEdit(self.settings.value("autodrive_combo", prof.autodrive_combo))
        self.combo.setToolTip("Buttons in order, comma-separated; ':seconds' = hold time. "
                              "Example: DPAD_DOWN:1.2, START, B:1.2")
        combo_hint = QLabel("Autodrive = the game's own drive-to-destination. Format: BUTTON or BUTTON:hold "
                            "seconds, in order. Xbox names (PlayStation: A=✕ B=○ X=□ Y=△ START=Options).")
        combo_hint.setObjectName("hint")
        combo_hint.setWordWrap(True)
        self.pad_kind = QComboBox()
        self.pad_kind.addItem("DualShock 4  ·  Sony PS Remote Play", "ds4")
        self.pad_kind.addItem("Xbox 360  ·  Asobi / chiaki-ng / Steam / PC game", "xbox")
        saved_pad = self.settings.value("pad_type", prof.pad_type)
        self.pad_kind.setCurrentIndex(max(0, self.pad_kind.findData(saved_pad)))
        self.pad_kind.setToolTip("Which virtual controller Leonida plugs in. Sony's Remote Play app only "
                                 "accepts PlayStation controllers; Asobi (via Steam) and chiaki-ng accept "
                                 "Xbox ones too. If Test input does nothing, try the other one.")
        cf.addRow("Controller", self.pad_kind)
        cf.addRow("Open map", self.open_map_btn)
        cf.addRow("Autodrive", self.combo)
        cf.addRow("", combo_hint)
        # Manual input test: check the console really receives the virtual pad, and tune the
        # autodrive timings, without spending Claude calls. Always asks before sending anything.
        self.test_btn_pick = QComboBox()
        self.test_btn_pick.addItems(sorted(BUTTONS))
        self.test_btn_pick.setCurrentText("START")
        self.test_press_btn = _button("Press once", "", 32)
        self.test_combo_btn = _button("Run autodrive sequence", "", 32)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_btn_pick, 1)
        test_row.addWidget(self.test_press_btn)
        test_row.addWidget(self.test_combo_btn)
        test_hint = QLabel("Sends a REAL input (Dry run must be off). Try START: the game's pause menu "
                           "should open. If nothing happens, the console isn't receiving the pad.")
        test_hint.setObjectName("hint")
        test_hint.setWordWrap(True)
        cf.addRow("Test input", test_row)
        cf.addRow("", test_hint)
        self.test_press_btn.clicked.connect(self._test_press)
        self.test_combo_btn.clicked.connect(self._test_combo)
        tabs.addTab(controls, "Controls")

        ai = self.claude_tab = QWidget()
        af = _form()
        ai.setLayout(af)
        self.model = QComboBox()
        self.model.addItems(MODELS)
        self.model.setEditable(True)
        self.model.setCurrentText(self.settings.value("model", DEFAULT_MODEL))
        self.effort = QComboBox()
        self.effort.addItems(EFFORTS)
        self.effort.setCurrentText(self.settings.value("effort", "low"))
        self.interval = QDoubleSpinBox()
        self.interval.setRange(2.0, 30.0)
        self.interval.setSingleStep(0.5)
        self.interval.setDecimals(1)
        self.interval.setSuffix(" s")
        self.interval.setValue(float(self.settings.value("interval", 6.0)))
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("Paste your API key (sk-ant-…)")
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
        get_key = QLabel(f'<a style="color:{ui.ACCENT}; text-decoration:none" href="{secrets_store.KEYS_URL}">'
                         "Get an API key ↗</a>  ·  kept in Windows Credential Manager")
        get_key.setToolTip("The key is encrypted for your Windows account and never written to the project "
                           "folder, settings or logs.")
        get_key.setObjectName("hint")
        get_key.setOpenExternalLinks(True)
        af.addRow("API key", key_row)
        af.addRow("", key_btns)
        af.addRow("", get_key)
        af.addRow("Model", self.model)
        af.addRow("Effort", self.effort)
        af.addRow("Plan every", self.interval)
        tabs.addTab(ai, "Claude")
        rl.addWidget(cfg_card)

        ctl = ui.Card("Control", margins=14)
        self.dry_run = QCheckBox("Dry run - watch and plan only, send no controller input")
        self.dry_run.setChecked(True)  # every launch starts safe; never restored from settings
        ctl.body.addWidget(self.dry_run)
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

        log_card = ui.Card("AI brain & logic log", margins=14)
        self.log_view = ui.LogView()
        log_card.body.addWidget(self.log_view, 1)
        self.logs_btn = _button("Open log folder", "", 32)
        self.logs_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_DIR))))
        self.report_btn = _button("Session report", "", 32)
        self.report_btn.setToolTip("Open the report of the last session (finds, skips, trophies, cost)")
        self.progress_btn = _button("Progress report", "", 32)
        self.progress_btn.setToolTip("All-time list of what is recorded as collected / unlocked")
        log_btns = QHBoxLayout()
        log_btns.addStretch(1)
        for b in (self.report_btn, self.progress_btn, self.logs_btn):
            log_btns.addWidget(b)
        log_card.body.addLayout(log_btns)
        rl.addWidget(log_card, 1)

        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1060, 480])

    def _wire(self) -> None:
        self.fetch_btn.clicked.connect(self.on_fetch)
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
        self.bridge.plan_progress.connect(self._log)
        self.bridge.queue_changed.connect(self._refresh_queue)
        self._refresh_queue()
        self.key_save_btn.clicked.connect(self.on_key_save)
        self.key_edit.returnPressed.connect(self.on_key_save)
        self.key_test_btn.clicked.connect(self.on_key_test)
        self.key_remove_btn.clicked.connect(self.on_key_remove)
        self._eye.triggered.connect(lambda: self.key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if self.key_edit.echoMode() == QLineEdit.EchoMode.Password
            else QLineEdit.EchoMode.Password))
        self.bridge.key_test.connect(self.on_key_tested)
        self._refresh_key_status()
        self.start_btn.clicked.connect(self.on_start)
        self.pause_btn.clicked.connect(self.on_pause)
        self.stop_btn.clicked.connect(self.on_stop)
        self.estop_btn.clicked.connect(self.on_emergency)
        self.dry_run.toggled.connect(self._update_mode_pill)
        self._update_mode_pill()
        self.platform.currentIndexChanged.connect(self._on_platform_changed)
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

    def _update_mode_pill(self) -> None:
        if self.dry_run.isChecked():
            self.mode_pill.set("dry run", "warn")
        else:
            self.mode_pill.set("live input", "danger")

    def _set_state(self, state: str) -> None:
        self._state = state
        kind = {"preview": "info", "running": "run", "paused": "warn", "e-stop": "danger"}.get(state, "")
        self.state_pill.set(state, kind)

    # --------------------------------------------------------------- API key
    def _refresh_key_status(self) -> None:
        stored = secrets_store.load_key()
        if stored:
            self.key_edit.setPlaceholderText(f"Saved {secrets_store.mask(stored)} · paste to replace")
            self.key_status.setText("✓ Key saved")
            self.key_status.setStyleSheet(f"color: {ui.SUCCESS};")
        elif secrets_store.env_key_present():
            self.key_edit.setPlaceholderText("Paste your API key (sk-ant-…)")
            self.key_status.setText("Using ANTHROPIC_API_KEY from the environment")
            self.key_status.setStyleSheet(f"color: {ui.INFO};")
        else:
            self.key_edit.setPlaceholderText("Paste your API key (sk-ant-…)")
            self.key_status.setText("No key yet - paste one above")
            self.key_status.setStyleSheet(f"color: {ui.WARN};")
        self.key_remove_btn.setEnabled(bool(stored))

    def on_key_save(self) -> None:
        key = self.key_edit.text().strip()
        if not key:
            return
        if not secrets_store.looks_like_key(key):
            self.key_status.setText("That doesn't look like an Anthropic API key (starts with sk-ant-)")
            self.key_status.setStyleSheet(f"color: {ui.DANGER};")
            return
        try:
            secrets_store.save_key(key)
        except Exception as exc:
            QMessageBox.critical(self, "API key", f"Could not save to Windows Credential Manager:\n{exc}")
            return
        self.key_edit.clear()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._refresh_key_status()
        self._log(f"API key saved ({secrets_store.mask(key)}). Testing it…")
        self.on_key_test()

    def on_key_test(self) -> None:
        typed = self.key_edit.text().strip()
        key = typed if secrets_store.looks_like_key(typed) else secrets_store.load_key()
        self.key_test_btn.setEnabled(False)
        self.key_status.setText("Testing…")
        self.key_status.setStyleSheet(f"color: {ui.MUTED};")
        threading.Thread(target=lambda: self.bridge.key_test.emit(*verify_credentials(key)),
                         name="KeyTest", daemon=True).start()

    @Slot(bool, str)
    def on_key_tested(self, ok: bool, msg: str) -> None:
        self.key_test_btn.setEnabled(True)
        self.key_status.setText(("✓ " if ok else "✗ ") + msg)
        self.key_status.setStyleSheet(f"color: {ui.SUCCESS if ok else ui.DANGER};")
        self._log(f"API key test: {msg}" if ok else f"WARNING: API key test failed - {msg}")

    def on_key_remove(self) -> None:
        if QMessageBox.question(self, "Remove API key",
                                "Remove the saved API key from this computer?") != QMessageBox.StandardButton.Yes:
            return
        secrets_store.delete_key()
        self._refresh_key_status()
        self._log("API key removed from Windows Credential Manager.")

    # --------------------------------------------------------------- actions
    @Slot(str)
    def _log(self, text: str) -> None:
        self.log_view.add(text)
        if self._logfile is not None:
            try:
                self._logfile.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
            except OSError:
                self._logfile = None

    def _open_logfile(self) -> None:
        """Session log (same text as the on-screen log; never contains the API key)."""
        self._logfile = None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"session-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._logfile = open(path, "a", encoding="utf-8", buffering=1)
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
        client = self._client(quiet=True)

        def work() -> None:
            try:
                self.bridge.guide_done.emit(fetch_guide(url, client=client, pricing=estimate_cost), "")
            except GuideError as exc:
                self.bridge.guide_done.emit(None, str(exc))
            except Exception as exc:
                self.bridge.guide_done.emit(None, repr(exc))

        threading.Thread(target=work, name="GuideFetch", daemon=True).start()

    @Slot(object, str)
    def on_guide_done(self, guide: Guide | None, err: str) -> None:
        self._busy(False)
        if guide is None:
            self.guide_status.setText(f"Fetch failed: {err}")
            self._log(f"Guide fetch failed: {err}")
            return
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(guide.sections)} sections · {guide.char_count:,} chars")
        self._log(f"Guide loaded: {guide.title} ({len(guide.sections)} sections)")

    # ------------------------------------------- guides search, plans, queue
    def _client(self, quiet: bool = False) -> anthropic.Anthropic | None:
        """Claude client for searches/plans/fetches; ``quiet`` returns None instead of asking."""
        key = secrets_store.load_key()
        if key is None and not secrets_store.env_key_present():
            if quiet:
                return None
            QMessageBox.information(self, "Claude API key", "This needs your Claude API key - add it in the "
                                    "Claude tab first.")
            self.tabs.setCurrentWidget(self.claude_tab)
            return None
        try:
            return anthropic.Anthropic(api_key=key, max_retries=1, timeout=120.0) if key \
                else anthropic.Anthropic(max_retries=1, timeout=120.0)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Claude client", f"Could not create the Claude client:\n{exc}")
            return None

    def _busy(self, busy: bool) -> None:
        for b in (self.plan_btn, self.find_btn, self.fetch_btn):
            b.setEnabled(not busy)

    def on_find_guides(self) -> None:
        objective = self.objective.text().strip()
        if not objective:
            self._log("Enter an objective first, then Find guides.")
            return
        client = self._client()
        if client is None:
            return
        model = self.model.currentText().strip()
        self._busy(True)
        self.guide_status.setText("Searching guide sites…")

        def work() -> None:
            try:
                res = find_guides(client, objective, model=model, pricing=estimate_cost)
                for h in res.hits:
                    self.bridge.log.emit(f"  found [{h.site}] {h.title}\n    {h.url}")
                if not res.hits:
                    self.bridge.guide_done.emit(None, res.note)
                    return
                guides, errors = fetch_many(res.hits, limit=2, client=client, pricing=estimate_cost)
                for e in errors:
                    self.bridge.log.emit(f"  could not read {e}")
                self.bridge.log.emit(f"Guide search: {res.searches} search(es), est. ${res.cost_usd:.3f}")
                g = combine_guides(guides)
                self.bridge.guide_done.emit(g, "" if g else "found guides but none could be read")
            except anthropic.APIError as exc:
                self.bridge.guide_done.emit(None, f"search failed: {exc}")
            except Exception as exc:  # noqa: BLE001
                self.bridge.guide_done.emit(None, repr(exc))

        threading.Thread(target=work, name="GuideSearch", daemon=True).start()

    def on_plan(self) -> None:
        request = self.achievement.text().strip()
        if not request:
            self._log("Type the achievement / trophy you want first.")
            return
        if self.agent is not None:
            QMessageBox.information(self, "Plan", "Stop the agent before planning a new achievement.")
            return
        unfinished = [t for t in self.queue.targets if not t.finished]
        if unfinished and QMessageBox.question(
                self, "Replace queue?", f"The queue still has {len(unfinished)} unfinished target(s).\n\n"
                "Replace it with the new plan?") != QMessageBox.StandardButton.Yes:
            return
        client = self._client()
        if client is None:
            return
        model = self.model.currentText().strip()
        self._busy(True)
        self.queue_status.setText("Planning… (searching guides, reading them, building steps)")
        threading.Thread(target=lambda: self.bridge.plan_done.emit(plan_achievement(
            client, request, model=model, pricing=estimate_cost, progress=self.bridge.plan_progress.emit)),
            name="Planner", daemon=True).start()

    @Slot(object)
    def on_plan_done(self, res: PlanResult) -> None:
        self._busy(False)
        if res.error or res.plan is None:
            self._log(f"Plan failed: {res.error}")
            self.queue_status.setText(f"Plan failed: {res.error}")
            return
        plan = res.plan
        self.queue = res.queue
        self._log(f"PLAN '{plan.achievement}': {plan.summary}"
                  + (f"\n  CAVEATS: {plan.caveats}" if plan.caveats else "")
                  + ("" if plan.autopilot_suitable else "\n  WARNING: parts of this probably need you to play.")
                  + "".join(f"\n  {i}. {t.name}" for i, t in enumerate(self.queue.targets, 1)))
        have = [t.name for t in self.queue.targets if self.store.is_done(t.name)]
        if have:
            self._log(f"  {len(have)} of these are already in your records and will be skipped.")
        if res.guides:
            g = res.guides[0]
            self.guide = combine_guides(res.guides)
            self.url.setText(g.url)
            self.guide_status.setText(f"{len(res.guides)} guide(s): " + ", ".join(x.source for x in res.guides))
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
            self.store.mark(t.name, "already_collected", how="manual", kind=t.kind)
        self._refresh_queue()

    def on_queue_reset(self) -> None:
        for t in self._selected_targets():
            t.status, t.note = "pending", ""
            rec = self.store.get(t.name)
            if rec is not None and rec.how == "manual":
                self.store.remove(t.name)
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

    def _load_guides(self, urls: list[str]) -> Guide | None:
        """Agent's guide loader (planner worker thread): direct fetch, Claude web_fetch if blocked."""
        guides, errors = fetch_many([GuideHit(u, u) for u in urls], limit=2, client=self._fetch_client,
                                    pricing=self._track_cost)
        for e in errors:
            self.bridge.log.emit(f"  could not read {e}")
        return combine_guides(guides)

    def _track_cost(self, model: str, usage) -> float:
        cost = estimate_cost(model, usage)
        if self.recorder is not None:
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

    def _profile(self):
        return PROFILES.get(self.platform.currentData(), PROFILES[DEFAULT_PROFILE])

    def _source(self) -> str:
        return self.source.currentData() or "window"

    def _pad_type(self) -> str:
        return self.pad_kind.currentData() or self._profile().pad_type

    def _on_platform_changed(self) -> None:
        prof = self._profile()
        self.windows.setText(", ".join(prof.window_titles))
        self.open_map_btn.setCurrentText(prof.open_map)
        self.combo.setText(prof.autodrive_combo)
        self.pad_kind.setCurrentIndex(max(0, self.pad_kind.findData(prof.pad_type)))
        if prof.key == "pc":
            self.source.setCurrentIndex(0)  # PC: capture the game window itself
        self._log(f"Platform: {prof.name}. {prof.note}")
        self._on_source_changed()

    def _on_source_changed(self, restart: bool = True) -> None:
        card = self._source().startswith(CARD_PREFIX)
        self.windows.setEnabled(not card)
        self.video_area.setEnabled(not card)
        if card:
            self.source_hint.setText("Reads the card directly - close Elgato Studio first (only one app can use "
                                     "the card). No viewer overlay can cover the picture.")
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
        self._preview_cap = make_capture(self._source(), self._titles(), crop=crop)
        self._preview_logged = None
        self._preview_timer.start(50)

    def _stop_preview(self) -> None:
        self._preview_timer.stop()
        if self._preview_cap is not None:
            self._preview_cap.close()
            self._preview_cap = None

    def _preview_tick(self) -> None:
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
            how = "detected" if cap.crop_detected else "not detected - using full window"
            self.capture_pill.set(cap.source_name, "ok")
            self._log(f"Preview: '{cap.source_name}' via {cap.backend}; video area {area} ({how})")
        try:
            tracker = GpsTracker(MinimapConfig(roi=self._parse_roi()))
        except ValueError:
            tracker = GpsTracker()
        reading = tracker.analyze(frame)
        compass = self._compass.analyze(frame)
        self._show_gps(reading.found, reading.error, compass.found, compass.error)
        self.t_action.set("Preview", "press Start to run the agent", ui.INFO)
        self.pad_view.set_state(PadState(), False)
        self._emit_frame(draw_overlay(frame, reading, compass))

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

    # ------------------------------------------------- manual input test
    def _test_allowed(self, what: str) -> bool:
        if self.agent is not None and self.agent.running:
            QMessageBox.information(self, "Test input", "Stop the agent first.")
            return False
        if self.dry_run.isChecked():
            QMessageBox.information(self, "Test input", "Dry run is on, so nothing would be sent.\n\n"
                                    "Untick Dry run to send a real test input.")
            return False
        target = ("the PlayStation via PS Remote Play (keep it open and connected)"
                  if self._pad_type() == "ds4" else "the console/game via your Remote Play app")
        ok = QMessageBox.question(self, "Send a real input?",
                                  f"This plugs in the virtual controller and sends {what} to {target}.\n\n"
                                  "Make sure nobody else is playing right now.")
        return ok == QMessageBox.StandardButton.Yes

    def _test_press(self) -> None:
        name = self.test_btn_pick.currentText()
        if not self._test_allowed(f"one {name} press"):
            return
        pad = self._ensure_controller()
        if pad.dry_run:
            self._log(f"Test input: controller unavailable ({pad.error}).")
            return
        pad.hold(name)
        QTimer.singleShot(150, pad.release_all)
        self._log(f"Test input: pressed {name} once.")

    def _test_combo(self) -> None:
        try:
            steps = parse_combo(self.combo.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Autodrive sequence", str(exc))
            return
        text = ", ".join(f"{b}:{h:g}" for b, h in steps)
        if not self._test_allowed(f"the autodrive sequence ({text})"):
            return
        pad = self._ensure_controller()
        if pad.dry_run:
            self._log(f"Test input: controller unavailable ({pad.error}).")
            return
        self._log(f"Test input: sending {text}")
        self.test_combo_btn.setEnabled(False)
        delay = 0
        for name, hold in steps:  # press, hold, release, short gap - all on the GUI timer
            QTimer.singleShot(delay, lambda n=name: pad.hold(n))
            delay += int(hold * 1000)
            QTimer.singleShot(delay, pad.release_all)
            delay += 600
        QTimer.singleShot(delay, lambda: (self.test_combo_btn.setEnabled(True),
                                          self._log("Test input: sequence done.")))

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
        cfg = AgentConfig(objective=objective, window_titles=self._titles(), video_crop=video_area,
                          source=self._source(), open_map_button=open_map, autodrive_combo=tuple(combo),
                          planner_interval_s=self.interval.value(), minimap=MinimapConfig(roi=roi))
        rules = system_rules(prof.button_legend, open_map, self.combo.text().strip())
        api_key = secrets_store.load_key()
        if api_key is None and not secrets_store.env_key_present():
            box = QMessageBox(QMessageBox.Icon.Information, "Claude API key",
                              "No Claude API key is saved yet.\n\nPaste one in the Claude tab "
                              "(Get an API key ↗ opens the Anthropic Console).", parent=self)
            add = box.addButton("Add key", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Continue anyway", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is add:
                self.tabs.setCurrentWidget(self.claude_tab)
                self.key_edit.setFocus()
                return
        try:
            brain = ClaudeBrain(model=self.model.currentText().strip(), effort=self.effort.currentText(),
                                api_key=api_key, rules=rules)
        except Exception as exc:
            QMessageBox.critical(self, "Claude client", f"Could not create the Claude client:\n{exc}\n\n"
                                 "Add your API key in the Claude tab.")
            return
        self._save_settings()
        # Hand the open preview capture to the agent: a capture card can only be opened once.
        cap, self._preview_cap = self._preview_cap, None
        self._stop_preview()
        pad = self._ensure_controller()
        self.dry_run.setEnabled(False)  # mode is fixed while the agent runs
        cb = Callbacks(frame=self._emit_frame, log=self.bridge.log.emit, stats=self.bridge.stats.emit,
                       stopped=self.bridge.stopped.emit, queue_changed=self.bridge.queue_changed.emit)
        self.store.load()
        self._fetch_client = self._client(quiet=True)
        self.recorder = SessionRecorder(title=self.queue.title if use_queue and self.queue.title else objective,
                                        model=brain.model, dry_run=pad.dry_run)
        if self.guide is not None:
            self.recorder.add_guide(self.guide.title, self.guide.url)
        self.agent = Agent(cfg, pad, brain, self.guide, cb, capture=cap,
                           queue=self.queue if use_queue else None, store=self.store, recorder=self.recorder,
                           guide_loader=self._load_guides)
        if self.guide is None and not use_queue:
            self._log("No guide loaded - Claude will rely on the screen and objective only.")
        what = f"queue '{self.queue.title or 'targets'}' ({len(self.queue)} targets)" if use_queue else f"'{objective}'"
        self._log(f"START: {what} with {brain.model} (effort {brain.effort})")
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
        self._release()
        if self.agent:
            self.agent.emergency()
            self._set_state("e-stop")
        self._log("EMERGENCY RELEASE - all axes, triggers and buttons zeroed. Agent halted (Resume to continue).")

    @Slot()
    def on_agent_stopped(self) -> None:
        self._release()
        self.agent = None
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

    @Slot(QImage)
    def on_frame(self, img: QImage) -> None:
        self.video.set_image(img)

    @Slot(dict)
    def on_stats(self, s: dict) -> None:
        action = s["action"]
        color = {"follow_gps": ui.ACCENT, "sprint": ui.ACCENT, "wait": ui.MUTED, "complete": ui.SUCCESS,
                 "PAUSED": ui.WARN, "E-STOP": ui.DANGER}.get(action.split(" ")[0], ui.VIOLET)
        self.t_action.set(action.replace("_", " "), f"{s['fps']:.0f} fps · motion {s['stuck_diff']:.1f}", color)
        self._show_gps(s["gps"], s["err"], s["compass"], s["compass_err"])
        if s["planner_busy"]:
            self.t_claude.set(f"{s['calls']} calls", "thinking…", ui.INFO)
        else:
            self.t_claude.set(f"{s['calls']} calls", f"{_k(s['in'])} in · {_k(s['out'])} out")
        self.t_cost.set(f"${s['cost']:.3f}", f"{_k(s['cache_read'])} cached")
        live = self.controller is not None and not self.controller.dry_run
        self.pad_view.set_state(s["pad"], live)
        self.capture_pill.set("capturing", "ok")

    # ------------------------------------------------------------- shutdown
    def _save_settings(self) -> None:
        for k, v in (("objective", self.objective.text()), ("url", self.url.text()),
                     ("windows", self.windows.text()), ("model", self.model.currentText()),
                     ("effort", self.effort.currentText()), ("interval", self.interval.value()),
                     ("roi_v2", self.roi.text()),
                     ("video_area", self.video_area.text()), ("platform", self.platform.currentData()),
                     ("source", self._source()), ("open_map", self.open_map_btn.currentText()), ("pad_type", self._pad_type()),
                     ("autodrive_combo", self.combo.text()), ("achievement", self.achievement.text()),
                     ("queue", self.queue.to_json())):
            self.settings.setValue(k, v)

    def closeEvent(self, event) -> None:
        try:
            self._save_settings()
            self._stop_preview()
            if self.agent:
                self.agent.stop()
            self.hotkey.stop()
        finally:
            if self.controller is not None:
                self.controller.close()
            if self._logfile is not None:
                self._logfile.close()
                self._logfile = None
        super().closeEvent(event)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = QApplication(sys.argv)
    app.setApplicationName("Leonida Autopilot")
    ui.apply_theme(app)
    win = MainWindow()
    win.show()
    try:
        return app.exec()
    finally:
        win._release()


if __name__ == "__main__":
    sys.exit(main())
