"""Builds the window: every tab, and what each button does. app.py puts the parts together."""

from __future__ import annotations

import sys
import threading
import time

from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

import custom_games
import ui
from about import AboutDialog
from ai_providers import DEFAULT_PROVIDER, EFFORTS, PROVIDERS
from autodrive import GTA_VI_COMBO, OLD_COMBO
from behaviours import BehaviourConfig
from capture import CARD_PREFIX, MAX_FPS, list_capture_devices
from controller import BUTTONS, pad_choices
from footage import Recording
from guide_sources import SOURCES
from learned import open_steps
from paths import LOG_DIR
from profiles import DEFAULT_GAME, DEFAULT_PLATFORM, PLATFORM_PROFILES, set_custom_games, window_titles_for
from setup_dialog import SetupDialog
from version import AUTHOR, __version__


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


def _scrolled(page: QWidget) -> QScrollArea:
    """A tab that scrolls when the window is low: at 150 % scaling a laptop has only 720 rows, and all controls must stay on it."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # it follows the control that has the focus
    area.setWidget(page)
    area.viewport().setAutoFillBackground(False)
    page.setAutoFillBackground(False)
    page.setMinimumWidth(1)  # as wide as the tab, never wider: nothing scrolls sideways
    return area


class Tabs(QTabWidget):
    """Tabs whose pages scroll. Everybody else goes on speaking of the pages, or of something on one."""

    def add(self, page: QWidget, name: str) -> None:
        self.addTab(_scrolled(page), name)

    def currentWidget(self) -> QWidget | None:
        area = super().currentWidget()
        return area.widget() if isinstance(area, QScrollArea) else area

    def indexOf(self, widget: QWidget) -> int:
        while widget is not None:
            at = super().indexOf(widget)
            if at >= 0:
                return at
            widget = widget.parentWidget()
        return -1

    def setCurrentWidget(self, widget: QWidget) -> None:
        self.setCurrentIndex(self.indexOf(widget))


class SourceBox(QComboBox):
    """Where the picture comes from. Opening the list looks for cards that were plugged in later."""

    def __init__(self) -> None:
        super().__init__()
        self.addItem("Viewer / game window", "window")
        self.look()

    def look(self) -> None:
        for name in list_capture_devices():
            if self.findData(CARD_PREFIX + name) < 0:
                self.addItem(f"Capture device: {name}", CARD_PREFIX + name)

    def showPopup(self) -> None:
        self.look()
        super().showPopup()


class LeftSide(QWidget):
    """The picture and the tiles. When it gets narrow, the drawing of the controller goes first."""

    PAD_FROM = 1000

    def __init__(self) -> None:
        super().__init__()
        self.pad_card: QWidget | None = None
        self.setMinimumWidth(500)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.pad_card is not None:
            self.pad_card.setVisible(self.width() >= self.PAD_FROM)


class RightSide(QWidget):
    """Tabs, buttons and the log. In a low window the log goes without its title and buttons, so that the tabs keep some room."""

    LOW = 640

    def __init__(self) -> None:
        super().__init__()
        self.extras: list[QWidget] = []
        self.log: QWidget | None = None
        self.setMinimumWidth(440)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        for w in self.extras:
            w.setVisible(self.height() >= self.LOW)
        if self.log is not None:  # a third of what there is to spare; the tabs scroll, so they can give some
            self.log.setMinimumHeight(max(44, min(180, 44 + (self.height() - self.LOW) // 3)))


class BuildPart:
    # -------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        everything = QScrollArea()  # a very small screen, or 200 %: scroll rather than hide the buttons below its edge
        everything.setWidgetResizable(True)
        everything.setFrameShape(QFrame.Shape.NoFrame)
        everything.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        everything.setWidget(root)
        self.setCentralWidget(everything)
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
        left = LeftSide()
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
        left.pad_card = pad_card
        for c in range(4):
            tiles.setColumnStretch(c, 1)
        ll.addLayout(tiles)
        split.addWidget(left)

        # ---- right: settings tabs, controls, log
        right = RightSide()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(14)

        cfg_card = ui.Card(margins=14)
        tabs = self.tabs = Tabs()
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
        tabs.add(mission, "Mission")
        tabs.add(self._build_goal_list(), "Goals")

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
        self.source = SourceBox()
        saved_src = str(self.settings.value("source", "window"))
        if self.source.findData(saved_src) < 0 and saved_src.startswith(CARD_PREFIX):  # keep the choice: it may only be unplugged
            self.source.addItem(f"Capture device: {saved_src[len(CARD_PREFIX):]}", saved_src)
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
        tabs.add(setup, "Capture")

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
        self.reflex_thrown = QCheckBox("Let go at once when thrown off the bike")
        self.reflex_thrown.setToolTip("On foot, gas and steering mean something else. Needs \"Keep distance\", which looks at the road")
        self.reflex_get_up = QCheckBox("Get up at once (not checked yet)")
        self.reflex_get_up.setToolTip("Not checked with real pictures yet. When the picture shows a button with \"GET UP\" beside it: once, and never Square, which is a punch")
        self.reflex_over = QCheckBox("\"Wasted\": let go (not checked yet)")
        self.reflex_over.setToolTip("Not checked with real pictures yet. At \"Wasted\" or \"Busted\" Leonida lets go of everything, forgets the route, waits for the game and looks again. It never loads a save")
        for box, key, on in ((self.reflex_thrown, "reflex_thrown", True), (self.reflex_get_up, "reflex_get_up", False),
                             (self.reflex_over, "reflex_over", False)):
            box.setChecked(self.settings.value(key, on, type=bool))
            cf.addRow("", box)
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
        self.save_slot.setPlaceholderText("for example: Hamlet Nights (35%)")
        self.save_slot.setToolTip("GTA VI, goal \"Save my game\": the name of the save that Leonida may overwrite, exactly as the game's "
                                  "list shows it, with the percent. When several saves have the same name and percent, it does not save. Empty: it never saves. After saving, the game may give the save "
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
        tabs.add(controls, "Controls")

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
        self.behaviour_tab = beh
        tabs.add(beh, "Behaviour")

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
        self.model = ui.ShortCombo()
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
        tabs.add(ai, "AI")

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
        tabs.add(lab_w, "Lab")
        rl.addWidget(cfg_card, 3)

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
        right.log = self.log_view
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
        right.extras = [log_title, self.clear_log_btn, self.report_btn, self.progress_btn, self.logs_btn]
        rl.addWidget(log_card, 1)

        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1060, 480])

    def _name(self) -> None:
        """Names for screen readers, where the window has no label or one that serves several controls."""
        ui.say({self.tabs: "Settings", self.video: "Picture of the game", self.pad_view: "Drawing of the virtual controller",
                self.log_view: "Log", self.objective: "Objective", self.url: "Address of a guide", self.achievement: "Achievement",
                self.roi: "Minimap box, four fractions", self.test_btn_pick: "Button to test", self.copilot_pick: "Your own controller",
                self.copilot_idle: "Seconds without your input before Leonida goes on", self.bh_greet: "Button to greet",
                self.bh_current: "Character that is played now", self.key_edit: "API key", self.model: "Model",
                self.lab_rec: "Recording", self.lab_slider: "Picture of the recording", self.lab_actions: "Right actions",
                self.lab_status: "Right status", self.lab_trophies: "Trophies in the picture", self.lab_hazards: "Dangers in the picture",
                self.lab_note: "Note about the picture"})
        for key, (on, text, every) in self.bh_care.items():
            ui.say({text: f"{on.text()}: what to do", every: f"{on.text()}: minutes in between"})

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
        self.bridge.queue_changed.connect(self._show_goals)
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
                        self.save_after.toggled, self.reflex_thrown.toggled, self.reflex_get_up.toggled, self.reflex_over.toggled):
            changed.connect(lambda _=None: self._live_settings())
        # A window is opened for so many pictures per second, and Start takes over the preview's.
        self.max_fps.editingFinished.connect(self._on_max_fps)
        self.start_btn.clicked.connect(lambda: self.on_start())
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
