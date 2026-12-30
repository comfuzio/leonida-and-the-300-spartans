"""The list of goals without AI in the window (goal_list.py). app.py puts the parts together."""

from __future__ import annotations

from PySide6.QtCore import QTime, QUrl, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QSpinBox, QTimeEdit,
    QVBoxLayout, QWidget,
)

from goal_list import MOST_ROUNDS, SKIP, STOP, GoalList, clock
from night import PICTURES_MB, NightReport
from profile_dialog import ProfileDialog

IDEAS = ("Go to the nearest gym", "Work out", "Meditate", "Go to the nearest food place", "Go to the nearest gas station and refuel",
         "Go to my marker", "Take a cab to the nearest gym", "Scan this place", "Save my game")


class GoalListPart:
    def _build_goal_list(self) -> QWidget:
        """The tab "Goals"."""
        self.goal_list = GoalList.load()
        tab = QWidget()
        box = QVBoxLayout(tab)
        box.setSpacing(10)
        what = QLabel("Goals that Leonida does one after the other, without AI and without costs (GTA VI). It goes on only "
                      "when the picture shows that a goal is done.")
        what.setObjectName("hint")
        what.setWordWrap(True)
        box.addWidget(what)

        self.gl_text = QComboBox()
        self.gl_text.setEditable(True)
        self.gl_text.addItems(IDEAS)
        self.gl_text.setCurrentText("")
        self.gl_text.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.gl_text.lineEdit().setPlaceholderText("e.g. Go to the nearest gym")
        self.gl_text.setAccessibleName("New goal for the list")
        self.gl_add = QPushButton("&Add")
        row = QHBoxLayout()
        row.addWidget(self.gl_text, 1)
        row.addWidget(self.gl_add)
        box.addLayout(row)

        self.gl_view = QListWidget()
        self.gl_view.setMinimumHeight(120)
        self.gl_view.setAccessibleName("List of goals")
        self.gl_view.setToolTip("✓ done · ✗ failed · ▶ next")
        box.addWidget(self.gl_view, 1)

        self.gl_up, self.gl_down = QPushButton("Move &up"), QPushButton("Move &down")
        self.gl_remove, self.gl_again = QPushButton("&Remove"), QPushButton("Start &over")
        self.gl_again.setToolTip("Begin at the first goal again, and forget how the last run went")
        row = QHBoxLayout()
        row.setSpacing(6)
        for b in (self.gl_up, self.gl_down, self.gl_remove, self.gl_again):
            b.setStyleSheet("padding: 5px 8px; font-weight: 500;")
            row.addWidget(b)
        box.addLayout(row)

        self.gl_rounds = QSpinBox()
        self.gl_rounds.setRange(1, MOST_ROUNDS)
        self.gl_rounds.setValue(self.goal_list.rounds)
        self.gl_rounds.setPrefix("Do the list ")
        self.gl_rounds.setSuffix(" time(s)")
        self.gl_rounds.setAccessibleName("How many times to do the list")
        self.gl_until_on = QCheckBox("Stop at")
        self.gl_until_on.setToolTip("No new goal begins after this time. One that is running gets five more minutes.")
        self.gl_until = QTimeEdit(QTime(*(clock(self.goal_list.until) or (7, 0))))
        self.gl_until.setDisplayFormat("HH:mm")
        self.gl_until.setAccessibleName("Time to stop at")
        self.gl_until_on.setChecked(bool(self.goal_list.until))
        self.gl_until.setEnabled(bool(self.goal_list.until))
        row = QHBoxLayout()
        row.addWidget(self.gl_rounds)
        row.addStretch(1)
        row.addWidget(self.gl_until_on)
        row.addWidget(self.gl_until)
        box.addLayout(row)

        self.gl_fail = QComboBox()
        self.gl_fail.addItem("When a goal fails twice: go on with the next", SKIP)
        self.gl_fail.addItem("When a goal fails twice: stop", STOP)
        self.gl_fail.setCurrentIndex(self.gl_fail.findData(self.goal_list.on_fail))
        self.gl_fail.setAccessibleName("What to do when a goal fails twice")
        box.addWidget(self.gl_fail)

        self.gl_still = QSpinBox()
        self.gl_still.setRange(0, 30)
        self.gl_still.setPrefix("Stop when nothing moves for ")
        self.gl_still.setSuffix(" min")
        self.gl_still.setSpecialValueText("Do not stop when nothing moves")
        self.gl_still.setValue(int(self.settings.value("goals_still_min", 2)))
        self.gl_still.setAccessibleName("Stop when nothing on the screen changes for so many minutes")
        self.gl_still.setToolTip("Every goal without AI stops and pauses the game after an arrest, a death or a wanted star, when the "
                                 "picture or the controller is gone, when nothing changes for so long, and as soon as you press "
                                 "something on your own controller (if it is connected to this PC).")
        self.gl_still.valueChanged.connect(lambda v: self.settings.setValue("goals_still_min", v))
        box.addWidget(self.gl_still)

        self.gl_pictures = QSpinBox()
        self.gl_pictures.setRange(0, 5000)
        self.gl_pictures.setSingleStep(50)
        self.gl_pictures.setPrefix("Report pictures: up to ")
        self.gl_pictures.setSuffix(" MB")
        self.gl_pictures.setSpecialValueText("Report without pictures")
        self.gl_pictures.setValue(int(self.settings.value("goals_pictures_mb", PICTURES_MB)))
        self.gl_pictures.setAccessibleName("Space for the pictures of the morning reports in megabytes")
        self.gl_pictures.setToolTip("One picture at the end of every goal, only on this PC. When they need more space, the oldest are "
                                    "deleted. Where Leonida does not know the place, the picture is so coarse that no person can be made out.")
        self.gl_pictures.valueChanged.connect(lambda v: self.settings.setValue("goals_pictures_mb", v))
        self.gl_report = QPushButton("&Morning report")
        self.gl_report.setToolTip("What was done when, what failed and why, and what it cost")
        self.gl_report.setStyleSheet("padding: 5px 8px; font-weight: 500;")
        self.gl_report.clicked.connect(self.on_morning_report)
        self.gl_profile = QPushButton("&Criminal profile")
        self.gl_profile.setToolTip("GTA VI: what moves Jason's and Lucia's profile, what a plan would bring, and what was counted. Unofficial numbers")
        self.gl_profile.setStyleSheet("padding: 5px 8px; font-weight: 500;")
        self.gl_profile.clicked.connect(self.on_criminal_profile)
        box.addWidget(self.gl_pictures)
        row = QHBoxLayout()
        row.addWidget(self.gl_report)
        row.addWidget(self.gl_profile)
        box.addLayout(row)

        self.gl_place = QLabel()
        self.gl_place.setObjectName("hint")
        self.gl_place.setWordWrap(True)
        self.gl_run = QPushButton("Start the &list")
        self.gl_run.setObjectName("primary")
        self.gl_run.setMinimumHeight(40)
        box.addWidget(self.gl_place)
        box.addWidget(self.gl_run)

        self.gl_add.clicked.connect(self.on_goal_add)
        self.gl_text.lineEdit().returnPressed.connect(self.on_goal_add)
        self.gl_remove.clicked.connect(self.on_goal_remove)
        self.gl_up.clicked.connect(lambda: self._move_goal(-1))
        self.gl_down.clicked.connect(lambda: self._move_goal(1))
        self.gl_again.clicked.connect(self.on_goals_again)
        self.gl_run.clicked.connect(self.on_goals_start)
        self.gl_until_on.toggled.connect(self.gl_until.setEnabled)
        for changed in (self.gl_rounds.valueChanged, self.gl_until_on.toggled, self.gl_until.timeChanged, self.gl_fail.currentIndexChanged):
            changed.connect(lambda _=None: self._goal_options())
        self._show_goals()
        return tab

    @property
    def _list_runs(self) -> bool:
        return self.agent is not None and getattr(self.agent, "goals", None) is not None

    def _goal_options(self) -> None:
        g = self.goal_list
        rounds = self.gl_rounds.value()
        if rounds > g.rounds and g.finished and g.steps:
            for s in g.steps:  # one more round: it goes on from here
                s.state = s.why = ""
            g.at = g.tries = 0
        g.rounds, g.on_fail = rounds, self.gl_fail.currentData()
        g.round = min(g.round, rounds)
        g.until = self.gl_until.time().toString("HH:mm") if self.gl_until_on.isChecked() else ""
        g.save()
        self._show_goals()

    def _show_goals(self) -> None:
        g, row = self.goal_list, self.gl_view.currentRow()
        # In a dry run the agent works through a copy.
        shown = self.agent.goals if self._list_runs else g
        lines = [shown.line(i) for i in range(len(shown.steps))]
        if lines != [self.gl_view.item(i).text() for i in range(self.gl_view.count())]:
            self.gl_view.clear()
            self.gl_view.addItems(lines)
            self.gl_view.setCurrentRow(min(max(0, row), len(lines) - 1))
        self.gl_place.setText(shown.place)
        free = not self._list_runs
        for w in (self.gl_add, self.gl_text, self.gl_remove, self.gl_up, self.gl_down, self.gl_again, self.gl_rounds, self.gl_until_on, self.gl_fail):
            w.setEnabled(free)
        self.gl_until.setEnabled(free and self.gl_until_on.isChecked())
        self.gl_report.setEnabled(bool(g.run))
        self.gl_run.setEnabled(free and bool(g.steps) and self.agent is None)
        self.gl_run.setText("Go on with the &list" if not g.finished and (g.round or g.at or g.tries) else "Start the &list")

    @Slot()
    def on_goal_add(self) -> None:
        if self._list_runs:
            return
        text = self.gl_text.currentText()
        why = self.goal_list.add(text, self._game())
        if why:
            self.gl_place.setText(why)
            return
        self.gl_text.setCurrentText("")
        self._show_goals()
        self.gl_view.setCurrentRow(self.gl_view.count() - 1)

    @Slot()
    def on_goal_remove(self) -> None:
        self.goal_list.remove(self.gl_view.currentRow())
        self._show_goals()

    def _move_goal(self, by: int) -> None:
        row = self.gl_view.currentRow()
        if row >= 0:
            row = self.goal_list.move(row, by)
            self._show_goals()
            self.gl_view.setCurrentRow(row)

    @Slot()
    def on_goals_again(self) -> None:
        self.goal_list.start_over()
        self._show_goals()

    @Slot()
    def on_goals_start(self) -> None:
        g = self.goal_list
        if self.agent is not None or not g.steps:
            return
        unknown = g.unknown(self._game())
        if unknown:
            QMessageBox.warning(self, "List of goals", f'"{unknown[0]}" cannot be done without AI in {self._game().name}. '
                                "Take it out of the list or choose another game.")
            return
        if g.finished:
            g.start_over()
        dry = self.dry_run.isChecked()
        goals = g.rehearsal() if dry else g
        goals.begin()
        self.on_start(goals)
        if self.agent is None and not dry:
            goals.halt("it was not started")
        self._show_goals()

    @Slot()
    def on_morning_report(self) -> None:
        path = NightReport(self.goal_list).write()
        if path is None:
            self._log("The morning report could not be written.")
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _counts_popups(self) -> bool:
        return self.settings.value("count_profile", False, type=bool) and self._game().search_name == "GTA VI"

    @Slot()
    def on_criminal_profile(self) -> None:
        ProfileDialog(self.settings.value("count_profile", False, type=bool), self._count_popups, self).exec()

    def _count_popups(self, on: bool) -> None:
        self.settings.setValue("count_profile", on)
        self._live_settings()

    def _goals_stopped(self) -> None:
        """The agent has ended: the list keeps its place."""
        goals = getattr(self.agent, "goals", None)
        if goals is not None and not goals.finished and not goals.stopped:
            goals.halt("you pressed Stop")
        if goals is not None and goals is self.goal_list and goals.history:
            path = NightReport(goals).write()
            if path is not None:
                self._log(f"Morning report: {path}")
