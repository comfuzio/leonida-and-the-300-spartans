"""Dialog to add a game of your own, or edit one you made or imported."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout)

from controller import BUTTONS
from custom_games import MAX_NOTES, make_key, unique_key
from profiles import GameProfile, parse_combo

NEW_GAME_HUD = dict(minimap_roi=(0.017, 0.758, 0.234, 0.970), minimap_center=(0.5, 0.6), minimap_outer=1.2,
                    route_colors=("teal", "purple", "yellow"))


class GameEditor(QDialog):
    """Name, window, controls and notes for the AI. The HUD is set afterwards with Calibrate…
    ``taken`` are keys already in use (a new game gets a key that clashes with none)."""

    def __init__(self, game: GameProfile | None, taken, parent=None) -> None:
        super().__init__(parent)
        self.original, self.taken, self.result_game = game, set(taken), None
        self.setWindowTitle(f"Edit game · {game.name}" if game else "Add a game")
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        intro = QLabel("Any open-world game you can see on screen and play with a controller. Save, then press "
                       "Calibrate… in the Capture tab with the game on screen to set up its minimap.")
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(10)
        g = game
        self.name = QLineEdit(g.name if g else "")
        self.name.setMaxLength(80)
        self.name.setPlaceholderText("e.g. Mafia: Definitive Edition")
        self.guide = QLineEdit(g.guide_name if g else "")
        self.guide.setMaxLength(80)
        self.guide.setPlaceholderText("how guide sites name it (optional)")
        self.titles = QLineEdit(", ".join(g.window_titles) if g else "")
        self.titles.setPlaceholderText("words from the game's window title, comma-separated")
        self.pc = QCheckBox("PC (game window)")
        self.ps = QCheckBox("PlayStation (capture card / Remote Play)")
        plats = g.platforms if g else ("pc",)
        self.pc.setChecked("pc" in plats)
        self.ps.setChecked("playstation" in plats)
        runs = QHBoxLayout()
        runs.addWidget(self.pc)
        runs.addWidget(self.ps)
        runs.addStretch(1)
        self.open_map = QComboBox()
        self.open_map.addItems(sorted(BUTTONS))
        self.open_map.setCurrentText(g.open_map if g else "BACK")
        self.has_autodrive = QCheckBox("The game can drive itself to the waypoint")
        self.has_autodrive.setChecked(bool(g and g.has_autodrive))
        self.combo = QLineEdit(g.autodrive_combo if g and g.has_autodrive else "")
        self.combo.setAccessibleName("Autodrive buttons")
        self.combo.setPlaceholderText("buttons in order, e.g. DPAD_DOWN:1.2, START, B:1.2")
        self.has_autodrive.toggled.connect(self.combo.setEnabled)
        self.combo.setEnabled(self.has_autodrive.isChecked())
        self.has_compass = QCheckBox("Compass bar with a waypoint pin at the top of the screen")
        self.has_compass.setChecked(bool(g and g.has_compass))
        self.notes = QPlainTextEdit(g.prompt_context if g else "")
        self.notes.setPlaceholderText("What the AI should know: where the minimap is, route colours, how to open "
                                      "the map and set a waypoint…")
        self.notes.setFixedHeight(96)
        self.notes.setTabChangesFocus(True)
        form.addRow("Name", self.name)
        form.addRow("Guide name", self.guide)
        form.addRow("Window title", self.titles)
        form.addRow("Runs on", runs)
        form.addRow("Map button", self.open_map)
        form.addRow("Autodrive", self.has_autodrive)
        form.addRow("", self.combo)
        form.addRow("Compass", self.has_compass)
        form.addRow("Notes for the AI", self.notes)
        lay.addLayout(form)
        self.count = QLabel()
        self.count.setObjectName("hint")
        self.notes.textChanged.connect(self._count)
        self._count()
        lay.addWidget(self.count)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Save game")
        save.setObjectName("primary")
        save.clicked.connect(self._save)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        lay.addLayout(buttons)

    def _count(self) -> None:
        n = len(self.notes.toPlainText())
        self.count.setText(f"Notes: {n} / {MAX_NOTES} characters")

    def build(self) -> GameProfile:
        """The game from the form. Raises ValueError with a message for the user."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("Give the game a name.")
        titles = tuple(t.strip() for t in self.titles.text().split(",") if t.strip())[:8]
        platforms = tuple(p for p, cb in (("playstation", self.ps), ("pc", self.pc)) if cb.isChecked())
        if not platforms:
            raise ValueError("Tick where the game runs (PC and/or PlayStation).")
        if "pc" in platforms and not titles:
            raise ValueError("Enter the game's window title, so Leonida can find its window.")
        notes = self.notes.toPlainText().strip()
        if len(notes) > MAX_NOTES:
            raise ValueError(f"Notes for the AI are limited to {MAX_NOTES} characters.")
        combo = self.combo.text().strip()
        if self.has_autodrive.isChecked():
            try:
                parse_combo(combo)
            except ValueError as exc:
                raise ValueError(f"Autodrive sequence: {exc}") from None
        fields = dict(name=name, guide_name=self.guide.text().strip(), window_titles=titles,
                      open_map=self.open_map.currentText(), has_autodrive=self.has_autodrive.isChecked(),
                      autodrive_combo=combo if self.has_autodrive.isChecked() else "DPAD_DOWN:1.2, START, B:1.2",
                      has_compass=self.has_compass.isChecked(), prompt_context=notes, platforms=platforms,
                      custom=True)
        if self.original is not None:
            return replace(self.original, **fields)
        return GameProfile(key=unique_key(make_key(name), self.taken), calibrated=False, **NEW_GAME_HUD, **fields)

    def _save(self) -> None:
        try:
            self.result_game = self.build()
        except ValueError as exc:
            QMessageBox.warning(self, "Game", str(exc))
            return
        self.accept()
