"""Notes about earlier goals: the player's and Leonida's own. No capture, no AI."""

import pytest

from learned import FAILED, LearnedSteps, Note
from test_agent_targets import decision, feed, make_agent, targets


@pytest.fixture
def db():
    return LearnedSteps(":memory:")


def test_a_note_fits_when_the_goal_has_all_its_words(db):
    db.replace_notes("GTA VI", [Note("rydeme", "Hold L2 for the options", True), Note("gym Tequesta", "Upstairs", True)])
    assert "Hold L2" in db.notes_for("GTA VI", "Take a RydeMe to the beach")
    assert db.notes_for("GTA VI", "go to the gym") == "" and "Upstairs" in db.notes_for("GTA VI", "gym in Tequesta!")
    assert db.notes_for("GTA V", "rydeme") == "" and db.notes_for("GTA VI", "rydemexyz") == ""


def test_scrap_1_is_not_scrap_12(db):
    db.write_down("G", "Letter Scrap #1", "under the pier", True)
    assert "pier" in db.notes_for("G", "Letter Scrap #1 go there") and db.notes_for("G", "Letter Scrap #12") == ""


def test_what_worked_is_kept_and_a_failed_search_is_replaced(db):
    db.write_down("G", "Scrap 1", "looked at the pier", False)
    assert FAILED in db.notes_for("G", "scrap 1")
    db.write_down("G", "Scrap 1", "it is on the roof", True)
    assert not db.write_down("G", "Scrap 1", "nothing here", False)
    assert [n.text for n in db.notes("G")] == ["Worked before: it is on the roof"]


def test_forget_keeps_the_players_notes(db):
    db.replace_notes("G", [Note("a", "mine", True), Note("b", "own")])
    assert db.count() == 1
    db.clear()
    assert db.notes("G") == [Note("a", "mine", True)] and db.count() == 0


def run(tmp_path, db, status="collected_now", helped=False, dry=False):
    a, logs, *_ = make_agent(tmp_path, targets())
    a.learned, a.pad.dry_run, a._helped = db, dry, helped
    feed(a, decision(action="look", progress_note="Pier searched, nothing at the north end"))
    feed(a, decision(action="complete", target_status=status, progress_note="Scrap was behind the kiosk",
                     pickups_seen=["Letter Scrap 1/50"] if status == "collected_now" else []))
    return a


def test_leonida_writes_down_how_it_went_and_reads_it_next_time(tmp_path, db):
    a = run(tmp_path, db)
    note, = db.notes(a.cfg.game)
    assert note.topic == "Letter Scrap #1" and "behind the kiosk" in note.text and not note.mine
    assert "kiosk" not in a.guide_excerpt  # the next target is another scrap
    b, *_ = make_agent(tmp_path / "again", targets())
    b.learned = db
    assert "behind the kiosk" in b._reference(None, b.cfg.objective)


@pytest.mark.parametrize("kw", [dict(helped=True), dict(dry=True)])
def test_no_note_from_a_dry_run_or_when_the_player_helped(tmp_path, db, kw):
    run(tmp_path, db, **kw)
    assert db.count() == 0


def test_the_dialog_saves_and_keeps_the_order(db):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from notes_dialog import NotesDialog
    app = QApplication.instance() or QApplication([])
    before = [Note("a", "1", True), Note("b", "2", True), Note("c", "3")]
    db.replace_notes("G", before)
    assert db.notes("G") == before
    dlg = NotesDialog(db, "G", "Game")
    dlg.add()
    dlg.table.item(3, 0).setText("cab")
    dlg.table.item(3, 1).setText("Press triangle")
    dlg.add()  # left empty: ignored
    dlg.save()
    assert Note("cab", "Press triangle", True) in db.notes("G") and len(db.notes("G")) == 4
    dlg = NotesDialog(db, "G", "Game")
    dlg.table.selectRow(0)
    dlg.remove()
    dlg.reject()
    assert len(db.notes("G")) == 4
    app.processEvents()


def test_switched_off_only_the_players_notes_count(tmp_path, db):
    a, *_ = make_agent(tmp_path, targets())
    a.learned, a.cfg.repeat_learned = db, False
    db.replace_notes("GTA VI", [Note("scrap", "ask the clerk", True), Note("Letter Scrap #1", "own")])
    a.cfg.game = "GTA VI"
    assert "clerk" in a._own_notes("go 1") and "own" not in a._own_notes("go 1")
    feed(a, decision(action="complete", target_status="collected_now", progress_note="x"))
    assert db.count() == 1
