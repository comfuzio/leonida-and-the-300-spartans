"""Window that reads the PS5's trophy list along while the player scrolls it, and puts the ticked rows into the records.
It only looks: no button is pressed, no AI is asked."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

import trophy_list
from progress import ProgressStore
from trophy_list import Trophy

EVERY_MS = 400
PICTURE = QSize(284, 24)


def status(t: Trophy) -> str:
    if t.earned is None:
        return "I don't know"
    if t.earned:
        return "earned"
    return "not earned" if t.percent is None else f"{t.percent}%"


class TrophyDialog(QDialog):
    """Nothing is stored until Save, and then only what is ticked."""

    def __init__(self, store: ProgressStore, next_picture: Callable[[], np.ndarray | None], known: Iterable[str] = (),
                 parent=None) -> None:
        super().__init__(parent)
        self.store, self.next_picture, self.known = store, next_picture, list(known)
        self.trophies: list[Trophy] = []
        self._before: list[Trophy] = []
        self.saved = 0
        self.setWindowTitle("Read trophy list")
        self.resize(820, 560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        intro = QLabel("Open the game's trophy list on your PS5 and scroll through it slowly, with a short stop after each "
                       "step. Leonida reads along and presses nothing. Compare each name with its picture, correct it "
                       "with a double click, and tick what is right. Names you saved once are recognised the next time. "
                       "Hidden trophies are left out.")
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["In the picture", "Name", "Status"])
        self.table.verticalHeader().hide()
        self.table.setIconSize(PICTURE)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, PICTURE.width() + 16)
        self.table.setColumnWidth(2, 110)
        self.table.itemChanged.connect(self._edited)
        lay.addWidget(self.table, 1)
        self.state = QLabel()
        self.state.setObjectName("hint")
        lay.addWidget(self.state)
        row = QHBoxLayout()
        self.buttons = {}
        for text, slot in (("Tick all", self.tick_all), ("", None), ("Cancel", self.reject), ("Save", self.save)):
            if slot is None:
                row.addStretch(1)
                continue
            b = self.buttons[text] = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.look)
        self._timer.start(EVERY_MS)
        self.look()

    def look(self) -> None:
        """One picture. It counts only when the one before says the same: while the list moves, letters are blurred."""
        frame = self.next_picture()
        now = trophy_list.read(frame, self.known) if frame is not None else []
        still = now and now == self._before
        self._before = now
        if still:
            self.trophies = trophy_list.merge(self.trophies, now)
            self._show()
        if frame is None:
            text = "No picture. Is the viewer open, and is Leonida stopped?"
        elif not now:
            text = "No trophy list in the picture yet."
        else:
            text = "Reading along."
        self.state.setText(f"{text} {len(self.trophies)} trophies found.")

    def _show(self) -> None:
        self.table.blockSignals(True)
        for r, t in enumerate(self.trophies):
            if r == self.table.rowCount():
                self.table.insertRow(r)
                picture = QTableWidgetItem(_icon(t.picture), "")
                picture.setFlags(Qt.ItemFlag.ItemIsEnabled)
                name = QTableWidgetItem(t.name)
                name.setCheckState(Qt.CheckState.Checked if t.sure else Qt.CheckState.Unchecked)
                known = QTableWidgetItem()
                known.setFlags(Qt.ItemFlag.ItemIsEnabled)
                for c, item in enumerate((picture, name, known)):
                    self.table.setItem(r, c, item)
            self.table.item(r, 2).setText(status(t))
            if t.earned is None:  # nothing to save about it
                self.table.item(r, 1).setCheckState(Qt.CheckState.Unchecked)
        self.table.blockSignals(False)

    def _edited(self, item: QTableWidgetItem) -> None:
        """A name the player typed is right."""
        r = item.row()
        if item.column() != 1 or r >= len(self.trophies):
            return
        self.table.blockSignals(True)
        if self.trophies[r].earned is None or not item.text().strip():
            item.setCheckState(Qt.CheckState.Unchecked)
        elif item.text() != (item.data(Qt.ItemDataRole.UserRole) or self.trophies[r].name):
            item.setCheckState(Qt.CheckState.Checked)
        item.setData(Qt.ItemDataRole.UserRole, item.text())
        self.table.blockSignals(False)

    def tick_all(self) -> None:
        for r, t in enumerate(self.trophies):
            if t.earned is not None:
                self.table.item(r, 1).setCheckState(Qt.CheckState.Checked)

    def save(self) -> None:
        chosen = []
        for r, t in enumerate(self.trophies):
            item = self.table.item(r, 1)
            if item.checkState() == Qt.CheckState.Checked and item.text().strip():
                chosen.append(Trophy(item.text().strip(), True, t.percent, t.earned))
        self.store.load()
        self.saved = trophy_list.record(self.store, chosen)
        self.accept()

    def done(self, result: int) -> None:
        self._timer.stop()
        super().done(result)


def _icon(picture: np.ndarray | None) -> QIcon:
    if picture is None or not picture.size:
        return QIcon()
    rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QIcon(QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()))
