"""Dialog for the player's own notes, and to look at (or delete) what Leonida wrote down itself."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from learned import MAX_NOTE, MAX_TOPIC, LearnedSteps, Note


class NotesDialog(QDialog):
    """Edits the notes of one game. Nothing is stored until Save."""

    def __init__(self, db: LearnedSteps, game: str, title: str, parent=None) -> None:
        super().__init__(parent)
        self.db, self.game = db, game
        self.setWindowTitle(f"Notes · {title}")
        self.resize(760, 460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        intro = QLabel("The AI reads a note when the goal contains all of its words: 'rydeme' or 'gym tequesta'. "
                       "Leonida adds a note by itself when it finishes a goal, or fails to find something. "
                       "Notes stay on this PC; the ones that match a goal are sent to your AI provider with it.")
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["When the goal mentions", "Note", "By"])
        self.table.verticalHeader().hide()
        self.table.setWordWrap(True)
        self.table.setTabKeyNavigation(False)  # Tab leads out of the table, the arrows move in it
        self.table.setAccessibleName("Notes")
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 210)
        self.table.setColumnWidth(2, 80)
        lay.addWidget(self.table, 1)
        for note in db.notes(game):
            self._row(note)
        self.table.resizeRowsToContents()
        row = QHBoxLayout()
        for text, slot in (("+ Add", self.add), ("Remove", self.remove)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        for text, slot in (("Cancel", self.reject), ("Save", self.save)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)

    def _row(self, note: Note) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, text in enumerate((note.topic, note.text, "you" if note.mine else "Leonida")):
            item = QTableWidgetItem(text)
            if c == 2 or not note.mine:  # its own notes are replaced by the next run: write your own instead
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(text)
            self.table.setItem(r, c, item)

    def add(self) -> None:
        self._row(Note("", "", True))
        r = self.table.rowCount() - 1
        self.table.setCurrentCell(r, 0)
        self.table.editItem(self.table.item(r, 0))

    def remove(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)

    def rows(self) -> list[Note]:
        out = []
        for r in range(self.table.rowCount()):
            topic, text, by = (self.table.item(r, c).text().strip() for c in range(3))
            if topic and text:
                out.append(Note(topic[:MAX_TOPIC], text[:MAX_NOTE], by == "you"))
        return out

    def save(self) -> None:
        self.setFocus()  # closes an open cell editor, so its text counts
        self.db.replace_notes(self.game, self.rows())
        self.accept()
