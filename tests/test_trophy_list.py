"""The PS5's trophy list, read without AI from drawn lists (invented names and art)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from drawn_trophies import HIDDEN, NAMES, Drawn, Page, any_page, judge, picture
from progress import ProgressStore
from trophy_list import Trophy, known_name, merge, read, record

HD, FULL = (1280, 720), (1920, 1080)
ROWS = (Drawn("Early Bird", earned=True), Drawn("Night Shift", percent=75), Drawn(HIDDEN, hidden=True), Drawn("Low Tide", percent=8))


@pytest.mark.parametrize("size", ((1024, 576), HD, FULL))
@pytest.mark.parametrize("font", ("opencv", "pillow"))
def test_a_list_is_read(size, font):
    found = read(picture(Page(ROWS, size, font=font)), NAMES)
    assert [(t.name, t.sure, t.percent, t.earned, t.hidden) for t in found] == [
        ("Early Bird", True, None, True, False), ("Night Shift", True, 75, False, False),
        (None, False, None, False, True), ("Low Tide", True, 8, False, False)]


@pytest.mark.parametrize("size", (HD, FULL))
def test_never_a_wrong_value_in_random_lists(size):
    counts = {}
    wrong = [w for seed in range(25) for w in judge(any_page(seed, size), counts)]
    assert not wrong
    assert counts["rows"] == 100
    assert counts.get("not seen", 0) <= 6 and counts.get("percent unknown", 0) <= 10 and counts.get("name unknown", 0) <= 10


def test_the_share_of_players_is_never_taken_for_progress():
    rows = (Drawn("Early Bird"), Drawn("Night Shift"), Drawn("Low Tide"))
    assert [t.percent for t in read(picture(Page(rows, FULL, rarity="75%")), NAMES)] == [None] * 3


def test_picture_and_date_must_agree():
    rows = (Drawn("Early Bird", earned=True), Drawn("Night Shift", percent=50), Drawn("Low Tide", earned=True))
    found = read(picture(Page(rows, FULL, dates=(0, 1))), NAMES)
    assert [(t.earned, t.percent) for t in found] == [(None, None), (None, None), (True, None)]


def test_a_number_that_is_cut_or_smeared_is_unknown():
    im = picture(Page(ROWS, FULL))
    k = 1920 / 1024
    im[round(340 * k):round(352 * k), round(140 * k):round(150 * k)] = (66, 55, 51)  # half of the 7
    night = read(im, NAMES)[1]
    assert night.name == "Night Shift" and night.percent is None


def test_other_pictures_are_no_list():
    assert read(np.zeros((1080, 1920, 3), np.uint8)) == []
    assert read(np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8).astype(np.uint8)) == []
    assert read(picture(Page(ROWS[:1], FULL))) == []  # one row alone might be anything
    assert read(np.zeros((900, 900, 3), np.uint8)) == [] and read(None) == []


def test_names_of_hidden_trophies_go_nowhere(tmp_path):
    found = read(picture(Page((Drawn(HIDDEN, hidden=True),) * 3, FULL)), [HIDDEN, *NAMES])
    assert len(found) == 3 and all(t.hidden and t.name is None and t.picture is None for t in found)
    store = ProgressStore(tmp_path / "p.json")
    assert merge([], found) == [] and record(store, found) == 0 and not store.records


def test_a_known_name_must_fit_and_be_the_only_one():
    assert known_name("Stirk FiddIer", ["Stick Fiddler", "Night Shift"]) == "Stick Fiddler"
    assert known_name("Something else", ["Stick Fiddler"]) is None
    assert known_name("Complete Part 3", ["Complete Part 1", "Complete Part 2"]) is None
    assert known_name("Complete Part 2", ["Complete Part 1", "Complete Part 2"]) == "Complete Part 2"


def test_scrolling_adds_rows_and_a_contradiction_becomes_unknown():
    a = [Trophy("Early Bird", True, None, True), Trophy("Night Shift", True, None, False)]
    b = [Trophy("Night Shift", True, 75, False), Trophy("Low Tide", True, 8, False)]
    both = merge(merge([], a), b)
    assert [(t.name, t.percent) for t in both] == [("Early Bird", None), ("Night Shift", 75), ("Low Tide", 8)]
    assert merge(both, [Trophy("Night Shift", True, 76, False)])[1].percent is None
    assert len(merge([Trophy("Complete Part 1")], [Trophy("Complete Part 2")])) == 2


def test_only_what_is_sure_is_recorded(tmp_path):
    store = ProgressStore(tmp_path / "p.json")
    rows = [Trophy("Early Bird", True, None, True), Trophy("Night Shift", True, 75, False), Trophy("L0w Tlde", False, 8, False),
            Trophy("Open Road", True, None, None)]
    assert record(store, rows) == 2
    again = ProgressStore(tmp_path / "p.json")
    assert (again.get("Early Bird").status, again.get("Early Bird").kind) == ("unlocked", "trophy")
    assert (again.get("Night Shift").status, again.get("Night Shift").note, again.is_done("Night Shift")) == ("pending", "75%", False)
    assert again.get("Open Road") is None and record(again, rows) == 0
    assert record(again, [Trophy("Night Shift", True, 80, False), Trophy("Early Bird", True, 5, False)]) == 1
    assert again.get("Night Shift").note == "80%" and again.is_done("Early Bird")  # a trophy is never lost


def test_the_window_reads_along_and_saves_what_is_ticked(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from trophy_dialog import TrophyDialog
    app = QApplication.instance() or QApplication([])
    now = [None]
    store = ProgressStore(tmp_path / "p.json")
    dlg = TrophyDialog(store, lambda: now[0], ["Early Bird"])
    dlg._timer.stop()
    assert "No picture" in dlg.state.text()
    now[0] = picture(Page(ROWS, HD))
    dlg.look()
    assert dlg.table.rowCount() == 0  # only seen once: it might be moving
    dlg.look()
    assert dlg.table.rowCount() == 3 and [dlg.table.item(r, 2).text() for r in range(3)] == ["earned", "75%", "8%"]
    ticked = [dlg.table.item(r, 1).checkState() == Qt.CheckState.Checked for r in range(3)]
    assert ticked == [True, False, False]  # only the known name
    dlg.table.item(1, 1).setText("Night Shift!")  # corrected by the player: ticked by itself
    assert dlg.table.item(1, 1).checkState() == Qt.CheckState.Checked
    dlg.look()
    assert dlg.table.rowCount() == 3 and dlg.table.item(1, 1).text() == "Night Shift!"
    assert not store.records
    dlg.save()
    assert dlg.saved == 2 and store.is_done("Early Bird") and store.get("Night Shift!").note == "75%"
    assert store.get("Low Tide") is None and not dlg._timer.isActive()
    app.processEvents()


def test_the_report_shows_the_progress(tmp_path, monkeypatch):
    import reports
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path)
    store = ProgressStore(tmp_path / "p.json")
    record(store, [Trophy("Night Shift", True, 75, False)])
    assert "pending 75%" in reports.progress_report(store).read_text(encoding="utf-8")
