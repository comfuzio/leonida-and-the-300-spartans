"""The page about GTA VI's criminal profile: a calculator with unofficial numbers, and what was counted (criminal_profile.py)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

import criminal_profile as cp

SURE = {"data_mined": "found in the game's files", "tested": "tested by players", "guess": "a guess"}


class ProfileDialog(QDialog):
    def __init__(self, counting: bool = False, count: Callable[[bool], None] = lambda on: None, parent=None, book: cp.Book | None = None) -> None:
        super().__init__(parent)
        self.book, self.events = book or cp.Book.load(), cp.facts()["events"]
        self.setWindowTitle("Criminal profile · GTA VI")
        self.resize(860, 640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(10)
        src = cp.facts()["source"]
        intro = QLabel(f"<b>Unofficial numbers.</b> Rockstar has published none; these are from a video by {src['author']} "
                       f"({src['published']}), and where one profile ends and the next begins is not known. Leonida only calculates: "
                       "it commits no crime because of this page.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        self.profile = QComboBox()
        for name in cp.ORDER:
            self.profile.addItem(name.capitalize(), name)
        self.profile.setCurrentIndex(self.profile.findData(self.book.profile))
        self.profile.setAccessibleName("Current profile")
        scale = cp.facts()["scale"]
        self.points = QSpinBox()
        self.points.setRange(scale["min"] - 1, scale["max"])  # the lowest value means "not known"
        self.points.setSpecialValueText("not known")
        self.points.setValue(scale["min"] - 1 if self.book.points is None else round(self.book.points))
        self.points.setAccessibleName("Your estimate of the points, from minus 100 to 10")
        self.points.setToolTip("Only if you have counted along: from −100 (the worst) to 10 (the best)")
        row = QHBoxLayout()
        for text, w in (("Current &profile", self.profile), ("&Estimated points", self.points)):
            label = QLabel(text)
            label.setBuddy(w)
            row.addWidget(label)
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)

        self.table = QTableWidget(len(self.events), 4)
        self.table.setHorizontalHeaderLabels(["How often", "What", "Points each", "How sure"])
        self.table.setAccessibleName("What moves the profile")
        self.table.verticalHeader().hide()
        self.table.setWordWrap(True)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setTabKeyNavigation(False)  # Tab leads out of the table
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column, wide in ((0, 90), (2, 100), (3, 170)):
            self.table.setColumnWidth(column, wide)
        self.spins: dict[str, QSpinBox] = {}
        for r, e in enumerate(self.events):
            spin = self.spins[e["id"]] = QSpinBox()
            spin.setRange(0, 99)
            spin.setValue(self.book.counts.get(e["id"], 0))
            spin.setAccessibleName(f"How often: {e['how']}")
            spin.valueChanged.connect(self._changed)
            self.table.setCellWidget(r, 0, spin)
            for c, text in ((1, f"{e['how']} ({e['where']})"), (2, ""), (3, SURE.get(e["confidence"], ""))):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.table.setItem(r, c, item)
        lay.addWidget(self.table, 1)

        self.total = QLabel()
        self.total.setWordWrap(True)
        self.danger = QLabel()
        self.danger.setObjectName("warning")
        self.danger.setWordWrap(True)
        lay.addWidget(self.total)
        lay.addWidget(self.danger)
        advice = QLabel("What helps: " + " ".join(cp.facts()["advice"]))
        advice.setObjectName("hint")
        advice.setWordWrap(True)
        lay.addWidget(advice)

        self.count = QCheckBox("Count the game's pop-ups while Leonida runs (not checked with real pictures yet)")
        self.count.setChecked(counting)
        self.count.toggled.connect(count)
        self.tally = QLabel()
        self.tally.setWordWrap(True)
        lay.addWidget(self.count)
        lay.addWidget(self.tally)

        row = QHBoxLayout()
        for text, slot in (("Clear the p&lan", self.clear), ("&Forget the count", self.forget)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)

        self.profile.currentIndexChanged.connect(self._changed)
        self.points.valueChanged.connect(self._changed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._count_again)
        self.timer.start(2000)
        self._changed()
        self.table.resizeRowsToContents()

    def _changed(self, _=None) -> None:
        self.book.profile = self.profile.currentData()
        self.book.points = None if self.points.value() < cp.facts()["scale"]["min"] else float(self.points.value())
        self.book.counts = {k: s.value() for k, s in self.spins.items() if s.value()}
        for r, e in enumerate(self.events):
            p = cp.one(e, self.book.profile)
            self.table.item(r, 2).setText("not known" if p is None else cp.signed(p[0]) if p[0] == p[1] else f"{cp.signed(p[0])} to {cp.signed(p[1])}")
        change = cp.plan(self.book.counts, self.book.profile)
        text = f"This plan: about <b>{change.text()}</b>" if self.book.counts else "Set how often you would do something to see what it brings."
        after = cp.lands(self.book.points, change)
        if self.book.counts and after is not None:
            low, high = map(cp.signed, after)
            text += f", from {cp.signed(self.book.points)} to about {low if low == high else f'{low} to {high}'}"
        self.total.setText(text + (" (unofficial)." if self.book.counts else ""))
        self.danger.setText(cp.warning(self.book.profile, self.book.points, change))
        self.danger.setVisible(bool(self.danger.text()))
        self._keep()

    def _keep(self) -> None:
        """The agent counts in the same file: what it has counted meanwhile stays."""
        if self.book.file is not None:
            now = cp.Book.load(self.book.file)
            self.book.seen, self.book.since = now.seen, now.since
        self.book.save()
        self.tally.setText("Counted pop-ups: " + self.book.tally())

    def _count_again(self) -> None:
        if self.book.file is not None:
            now = cp.Book.load(self.book.file)
            self.book.seen, self.book.since = now.seen, now.since
            self.tally.setText("Counted pop-ups: " + self.book.tally())

    def clear(self) -> None:
        for s in self.spins.values():
            s.blockSignals(True)
            s.setValue(0)
            s.blockSignals(False)
        self._changed()

    def forget(self) -> None:
        self.book.forget()
        self.book.save()
        self.tally.setText("Counted pop-ups: " + self.book.tally())
