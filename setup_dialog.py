"""The window of "Check my setup": a list with green, yellow or red, and the way to the first controller test."""

from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QVBoxLayout,
                               QWidget)

import setup_check
import ui
from setup_check import BAD, GOOD, LOOK, Facts, Row

LEVELS = {GOOD: ("OK", "run"), LOOK: ("LOOK AT THIS", "warn"), BAD: ("TO DO", "danger")}  # words too, not only colours


class SetupDialog(QDialog):
    """``facts``: what the main window knows, asked again at every check. ``test``: go to the controller test."""

    _found = Signal(object, int)

    def __init__(self, parent, facts: Callable[[], Facts], test: Callable[[], None],
                 collect: Callable[[Facts], Facts] = setup_check.collect) -> None:
        super().__init__(parent)
        self._facts, self._collect, self._round = facts, collect, 0
        self.rows: list[Row] = []
        self.setWindowTitle("Check my setup")
        self.resize(660, 720)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)
        title = QLabel("Check my setup")
        title.setObjectName("appTitle")
        lay.addWidget(title)
        hint = QLabel("Leonida looks at what it needs. This presses nothing in the game, installs nothing and costs nothing. "
                      "Do the red ones from top to bottom, then press Check again.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self._list = QVBoxLayout()
        self._list.setSpacing(8)
        inner = QWidget()
        inner.setObjectName("root")
        outer = QVBoxLayout(inner)
        outer.setContentsMargins(0, 0, 6, 0)
        outer.addLayout(self._list)
        outer.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setAccessibleName("What was found")  # it takes the keyboard: the arrows scroll it
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inner)
        lay.addWidget(area, 1)
        self.next = QLabel()
        self.next.setWordWrap(True)
        lay.addWidget(self.next)
        row = QHBoxLayout()
        self.again_btn = QPushButton("Check again")
        self.test_btn = QPushButton("Go to the controller test")
        self.test_btn.setObjectName("primary")
        close = QPushButton("Close")
        for b in (self.again_btn, self.test_btn, close):
            b.setMinimumHeight(36)
            b.setAutoDefault(False)
        row.addWidget(self.again_btn)
        row.addStretch(1)
        row.addWidget(close)
        row.addWidget(self.test_btn)
        lay.addLayout(row)
        self.again_btn.clicked.connect(self.check)
        self.test_btn.clicked.connect(lambda: (self.accept(), test()))
        close.clicked.connect(self.reject)
        self._found.connect(self._show)

    def check(self) -> None:
        """Look again; it takes up to a few seconds, so not on the window's thread."""
        self._round += 1
        self.again_btn.setEnabled(False)
        self.test_btn.setEnabled(False)
        self.next.setText("Looking…")
        facts, number = self._facts(), self._round

        def work() -> None:
            found = setup_check.rows(self._collect(facts))
            try:
                self._found.emit(found, number)
            except RuntimeError:
                pass  # Leonida was closed in the meantime

        threading.Thread(target=work, name="SetupCheck", daemon=True).start()

    def _show(self, rows: list[Row], number: int) -> None:
        if number != self._round:
            return
        while self._list.count():
            self._list.takeAt(0).widget().deleteLater()
        self.rows = rows
        for r in rows:
            self._list.addWidget(self._card(r))
        self.again_btn.setEnabled(True)
        ok = setup_check.ready(rows)
        self.test_btn.setEnabled(ok)
        self.next.setText("<b>Next: the controller test.</b> The game's pause menu should open. It costs nothing." if ok else
                          "<b>The controller test comes next,</b> when nothing is red any more.")

    def _card(self, r: Row) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        name = QLabel(f"<b>{r.title}</b>")
        head.addWidget(name)
        head.addStretch(1)
        head.addWidget(ui.Pill(*LEVELS[r.level]))
        lay.addLayout(head)
        text = QLabel(r.text)
        text.setTextFormat(Qt.TextFormat.PlainText)  # it may hold a window's title
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(text)
        if r.command:
            row = QHBoxLayout()
            line = QLineEdit(r.command)
            line.setReadOnly(True)
            line.setCursorPosition(0)
            line.setFont(ui.mono_font(9))
            copy = QPushButton("Copy")
            ui.say({line: f"Command for {r.title}", copy: f"Copy the command for {r.title}"})
            copy.setAutoDefault(False)

            def do(_=False, command=r.command, button=copy) -> None:
                QGuiApplication.clipboard().setText(command)
                button.setText("Copied")
                button.setAccessibleName("Copied")

            copy.clicked.connect(do)
            row.addWidget(line, 1)
            row.addWidget(copy)
            lay.addLayout(row)
        return card
