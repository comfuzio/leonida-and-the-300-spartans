"""The list of goals without AI: the list itself, the agent's real loop working through it in a drawn town, the tab."""

import json
from datetime import datetime

import pytest

from goal_list import LATE_S, SKIP, STOP, GoalList, Step, clock, next_time
from goals import Goal, understand
from profiles import GAME_PROFILES
from test_goals import MARKER, Town, town  # noqa: F401 - the fixture

GTA = GAME_PROFILES["gta_vi"]


def make(*texts, **kw):
    return GoalList([Step(t) for t in texts], **kw)


# ------------------------------------------------------------------ the list
def test_only_goals_without_ai_get_in(tmp_path):
    g = GoalList(file=tmp_path / "g.json")
    assert g.add("Go to the  nearest gym", GTA) == "" and g.add("work out", GTA) == ""
    assert "needs the AI" in g.add("rob the bank", GTA) and g.add(" ", GTA)
    assert "needs the AI" in g.add("work out", GAME_PROFILES["gta_v_enhanced"])
    assert [s.text for s in g.steps] == ["Go to the nearest gym", "work out"]
    assert g.goal(GTA) == understand("go to the nearest gym", GTA) and g.unknown(GTA) == []
    assert g.unknown(GAME_PROFILES["gta_v_enhanced"]) == ["Go to the nearest gym", "work out"]


def test_rounds_tries_and_going_on():
    g = make("a", "b", rounds=2)
    g.begin(0)
    assert g.result(True, "ok", 1) and g.step.text == "b"
    assert g.result(False, "no", 2) and g.step.text == "b"  # once more
    assert g.result(False, "no", 3) and (g.round, g.at) == (1, 0) and not g.steps[1].state
    assert g.result(False, "no", 4) and g.result(True, "ok", 5) and not g.result(True, "ok", 6)
    assert g.finished and g.stopped == g.sum_up() == "the list is finished: 3 done, 1 not"
    assert [(t.round, t.text, t.ok) for t in g.history] == [
        (1, "a", True), (1, "b", False), (1, "b", False), (2, "a", False), (2, "a", True), (2, "b", True)]
    assert not g.result(True, "too much", 7)


def test_it_stops_after_the_second_failure_and_keeps_its_place():
    g = make("a", "b", on_fail=STOP)
    g.begin(0)
    assert g.result(True, "", 1) and g.result(False, "why", 2) and not g.result(False, "why", 3)
    assert "failed 2 times: why" in g.stopped and g.step.text == "b"
    g.begin(4)
    assert not g.stopped and g.result(False, "why", 5) and not g.result(True, "", 6) and g.finished


def test_something_worse_stops_it_at_once():
    g = make("a", "b", on_fail=SKIP)
    g.begin(0)
    assert not g.result(False, "police", 1, stop=True) and g.stopped == "police" and g.step.text == "a"


def test_the_set_time():
    noon = datetime(2026, 12, 30, 12, 0).timestamp()
    assert next_time("12:30", noon) == noon + 1800 and next_time("11:00", noon) == noon + 23 * 3600
    assert next_time("12:00", noon) == noon + 86400 and next_time("", noon) == 0 and clock("25:00") is None and clock(None) is None
    g = make("a", "b", until="12:30")
    g.begin(noon)
    assert g.result(True, "", noon + 60) and not g.time_is_up(noon + 1799) and g.time_is_up(noon + 1800)
    assert not g.time_is_up(noon + 1800, LATE_S)
    assert not g.result(True, "", noon + 1900) and g.finished


def test_it_survives_a_restart(tmp_path):
    f = tmp_path / "sub" / "g.json"
    g = make("work out", "meditate", rounds=3, until="07:15", on_fail=STOP)
    g.file = f
    g.begin(10)
    g.result(True, "all lifted", 20)
    g.result(False, "no prompt", 30)
    h = GoalList.load(f)
    assert (h.at, h.round, h.tries, h.rounds, h.until, h.on_fail) == (1, 0, 1, 3, "07:15", STOP)
    assert h.steps == g.steps and h.history == g.history and h.step.text == "meditate"
    assert not list(f.parent.glob("*.new"))


@pytest.mark.parametrize("text", ("", "[]", "{", '{"steps": 5}', '{"steps": [{"text": "a"}], "at": 99, "round": -4, "rounds": 1e400}',
                                  '{"steps": [{"text": "a"}], "at": 7, "until": 5, "history": [{}]}', '"x"', "null"))
def test_a_damaged_file_is_no_reason_not_to_start(tmp_path, text):
    f = tmp_path / "g.json"
    f.write_text(text, encoding="utf-8")
    g = GoalList.load(f)
    g.step, g.place, g.finished, g.begin()
    json.loads(f.read_text(encoding="utf-8"))


def test_a_new_list_begins_at_the_top_however_it_is_sorted():
    g = make("a", "b")
    g.move(0, 1)
    assert g.step.text == "b" and g.at == 0


def test_moving_and_removing_keep_the_place():
    g = make("a", "b", "c")
    g.result(True, "", 1)
    assert g.move(1, -1) == 0 and g.step.text == "b" and g.move(0, -1) == 0 and g.move(2, 1) == 2
    g.move(0, 1)
    g.remove(0)
    assert g.step.text == "b" and [s.text for s in g.steps] == ["b", "c"]
    g.remove(0)
    assert g.step.text == "c"
    g.remove(0), g.remove(0)
    assert g.finished and g.step is None and g.place == "The list is empty."


# ------------------------------------------------------------------ through the agent's real loop
class Walk(Town):
    """Whoever has arrived finds a new marker at the end of the same street."""

    def __init__(self, folder, goals, each=lambda t: None, **kw):
        def both(t):
            if self.a._between is not None and self.a._between != self.last:
                self.legs += 1
                self.back()
            self.last = self.a._between
            each(t)
        self.last, self.legs = None, 0
        super().__init__(folder, MARKER, each=both, **kw)
        self.a.goals, self.a._understand = goals, lambda text: understand(text, GTA)
        self.start = self.me.x, self.me.y, self.me.way

    def back(self):
        self.me.x, self.me.y, self.me.way = self.start
        self.me.speed, self.place, self.at_goal = 0.0, 1, False

    def through(self, seconds=2000):
        a, end = self.a, self.clock.now + seconds
        before = self.each

        def each(t):
            before(t)
            assert not (a._between is not None and self.pad.state.buttons)
            if a.paused or t.clock.now > end:
                a.stop()
        self.each = each
        self.run()
        s = self.pad.state
        assert not any("ERROR" in x or "crashed" in x for x in self.logs), self.logs[-3:]
        assert not s.buttons and s.lt == s.rt == s.lx == s.ly == s.rx == 0.0 and not self.driver.held()
        assert a.brain.usage.calls == 0 and not self.brain.asked
        return a.goals


ROAD = {"road": ((60, 0), (100, 0))}


@pytest.fixture
def walk(tmp_path):
    made = []

    def make_(*args, **kw):
        made.append(Walk(tmp_path, *args, **{**ROAD, **kw}))
        return made[-1]
    yield make_
    for t in reversed(made):
        t.close_all()


def test_two_rounds_from_start_to_finish(walk):
    g = make("Go to my marker", "Drive to the waypoint", rounds=2)
    g.begin()
    t = walk(g)
    t.through()
    assert g.finished and [(h.round, h.ok) for h in g.history] == [(1, True), (1, True), (2, True), (2, True)], t.logs[-6:]
    assert t.recorder.counts() == {"collected": 4} and all(h.ended > h.began for h in g.history)
    assert any("List of goals: 2 of 2, round 2 of 2" in s for s in t.logs)


def test_a_goal_that_fails_is_tried_again_and_then_left_out(walk):
    g = make("Work out", "Go to my marker")  # there is no equipment on this street
    g.begin()
    t = walk(g)
    t.through()
    assert [(h.text, h.ok) for h in g.history] == [("Work out", False), ("Work out", False), ("Go to my marker", True)], t.logs[-6:]
    assert "1 done, 1 not" in g.stopped


def test_it_stops_there_when_the_player_wants_that(walk):
    g = make("Work out", "Go to my marker", on_fail=STOP)
    g.begin()
    walk(g).through()
    assert len(g.history) == 2 and g.step.text == "Work out" and "failed 2 times" in g.stopped


def test_the_next_one_waits_until_the_game_is_there_again(walk):
    """No minimap after the first goal: a menu may be open."""
    g = make("Go to my marker", "Go to my marker")
    g.begin()

    def each(t):
        if t.legs == 1:
            t.shown = "plain"
    t = walk(g, each)
    t.pictures = {**t.pictures, "plain": [next(iter(t.pictures.values()))[0] * 0 + 90]}
    t.through()
    assert g.at == 1 and "minimap did not come back" in g.stopped and len(g.history) == 1


def test_a_pause_between_two_goals_does_not_count(walk):
    g = make("Go to my marker", "Go to my marker")
    g.begin()
    waited = []

    def each(t):
        if t.legs == 1 and not waited:
            waited.append(t.clock.now)
            t.a._paused.set()
        if waited and len(waited) == 1 and t.clock.now - waited[0] > 100:
            waited.append(0)
            t.a.set_paused(False)
    t = walk(g, each)
    before = t.each
    a = t.a
    end = t.clock.now + 2000

    def loop(town_):
        before(town_)
        if a.paused and len(waited) != 1 or town_.clock.now > end:
            a.stop()
    t.each = loop
    t.run()
    assert g.finished and [h.ok for h in g.history] == [True, True], (g.stopped, t.logs[-5:])


def test_the_set_time_ends_it(walk):
    g = make("Go to my marker", rounds=9, until="07:00")
    g.begin()
    g.ends_at = 1.0  # long ago
    t = walk(g)
    t.through()
    assert g.stopped == "it is 07:00" and not g.finished and len(g.history) == 1 and not g.history[0].ok


def test_a_dry_run_goes_through_it_once_and_writes_nothing(walk, tmp_path):
    g = make("Go to my marker", "Work out", rounds=5)
    g.file = tmp_path / "g.json"
    d = g.rehearsal()
    d.begin()
    t = walk(d, dry=True)
    t.through()
    assert [h.text for h in d.history] == ["Go to my marker", "Work out"] and all("dry run" in h.why for h in d.history)
    assert not g.history and not g.file.exists()


def test_a_line_that_this_game_does_not_know_stops_it(walk):
    g = make("rob the bank")
    g.begin()
    t = walk(g)
    t.through()
    assert "cannot be done without AI" in g.stopped and not g.history


# ------------------------------------------------------------------ the window
def test_the_tab(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    import app
    import goal_list
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(goal_list, "FILE", tmp_path / "g.json")
    monkeypatch.setattr(app.MainWindow, "_start_preview", lambda self: None)
    monkeypatch.setattr(app, "QSettings", lambda *a: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(app.MainWindow, "_make_brain", lambda *_: pytest.fail("it wants an AI"))
    monkeypatch.setattr(QMessageBox, "exec", lambda *_: pytest.fail("it asks something"))
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    started = []

    class Fake:
        def __init__(self, _cfg, pad, brain, *_a, **kw):
            started.append(kw)
            self.goals, self.running, self.dry = kw["goals"], True, pad.dry_run

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(app, "Agent", Fake)
    w = app.MainWindow()
    try:
        w.game.setCurrentIndex(w.game.findData("gta_vi"))
        for text in ("Work out", "Go to my marker", "Rob the bank"):
            w.gl_text.setCurrentText(text)
            w.on_goal_add()
        assert "needs the AI" in w.gl_place.text() and w.gl_view.count() == 2
        w.gl_view.setCurrentRow(1)
        w.gl_up.click()
        assert [s.text for s in w.goal_list.steps] == ["Go to my marker", "Work out"] and w.gl_view.currentRow() == 0
        w.gl_rounds.setValue(3)
        w.gl_until_on.setChecked(True)
        w.gl_fail.setCurrentIndex(1)
        saved = GoalList.load(tmp_path / "g.json")
        assert (saved.rounds, saved.until, saved.on_fail) == (3, "07:00", STOP) and len(saved.steps) == 2
        w.dry_run.setChecked(True)
        w.gl_run.click()
        assert started[0]["goal"] == Goal("marker") and started[0]["goals"] is not w.goal_list and started[0]["queue"] is None
        assert not w.gl_add.isEnabled() and not w.gl_run.isEnabled()
        w.on_agent_stopped()
        assert w.gl_add.isEnabled() and w.gl_run.isEnabled() and not w.goal_list.history
        w.goal_list.result(True, "arrived")
        w._show_goals()
        assert "Go on" in w.gl_run.text() and "Next: goal 2 of 2, round 1 of 3" in w.gl_place.text()
        w.game.setCurrentIndex(w.game.findData("gta_v_enhanced"))
        w.gl_run.click()
        assert len(started) == 1 and "cannot be done without AI" in warned[0]
        w.gl_again.click()
        assert "goal 1 of 2" in w.gl_place.text()
        w.gl_view.setCurrentRow(0)
        w.gl_remove.click(), w.gl_remove.click()
        assert not w.gl_run.isEnabled()
    finally:
        w.agent = None
        w.close()
