"""Fewer AI calls: cruising, waiting and learned steps. No capture, no AI, a fake clock."""

from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

import agent as agent_mod
from claude_brain import BrainResult
from learned import MAX_IN_ROW, LearnedSteps, fingerprint, same_screen
from test_agent_targets import decision, make_agent

ROUTE, NOTHING = NS(found=True, color="purple", error=0.0), NS(found=False, color="", error=0.0)


def screen(seed: int) -> np.ndarray:
    """A menu-like picture: large blocks, different for every seed."""
    blocks = np.random.default_rng(seed).integers(0, 255, (9, 16, 3), np.uint8)
    return blocks.repeat(60, axis=0).repeat(60, axis=1)


class Game:
    """Drives ``_maybe_plan`` like the reflex loop does, with a clock and an AI that answers from a script."""

    def __init__(self, monkeypatch, tmp_path, answer, learned=None, **cfg):
        self.now, self.calls = 1000.0, []
        monkeypatch.setattr(agent_mod, "time", NS(monotonic=lambda: self.now, time=lambda: self.now))
        self.a, self.logs, *_ = make_agent(tmp_path)
        self.a.learned = learned
        for k, v in cfg.items():
            setattr(self.a.cfg, k, v)

        def submit(_fn, _jpeg, _objective, telemetry, _history):
            self.calls.append((self.now, telemetry.splitlines()[0]))
            f = Future()
            f.set_result(BrainResult(answer(self), 0.1, 0.0, 1, 1, "m"))
            return f
        self.a._pool = NS(submit=submit)

    def run(self, seconds, frame, reading=ROUTE, compass=NOTHING, stuck_at=()):
        end, stuck_at = self.now + seconds, [self.now + s for s in stuck_at]
        while self.now < end and not self.a.paused:
            stuck = bool(stuck_at) and self.now >= stuck_at[0]
            if stuck:
                stuck_at.pop(0)
            self.a._collect_planner()
            if not self.a.paused:
                self.a._maybe_plan(frame() if callable(frame) else frame, reading, compass, stuck)
            self.now += 0.1


def drive(_g):
    return decision(action="follow_gps")


def test_ten_minutes_of_driving(monkeypatch, tmp_path):
    before = Game(monkeypatch, tmp_path, drive, save_calls=False)
    before.run(600, screen(1))
    after = Game(monkeypatch, tmp_path, drive)
    after.run(600, screen(1))
    assert 95 <= len(before.calls) <= 101 and 19 <= len(after.calls) <= 21
    assert len(after.calls) + after.a.saved_calls == pytest.approx(len(before.calls), abs=5)


def test_the_end_of_the_route_asks_at_once(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, drive)
    g.run(10, screen(1))
    n, t = len(g.calls), g.now
    g.run(3, screen(1), reading=NOTHING)
    assert len(g.calls) == n + 1 and g.calls[-1][0] - t < 2.0 and "route lost" in g.calls[-1][1]


def test_first_stuck_reverses_the_second_one_asks(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, drive)
    g.run(8, screen(1))
    n = len(g.calls)
    g.run(10, screen(1), stuck_at=(1,))
    assert len(g.calls) == n and any("auto reverse" in m for m in g.logs)
    g.run(5, screen(1), stuck_at=(1,))
    assert len(g.calls) == n + 1


def test_waiting_on_an_unchanged_screen_backs_off(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, lambda _g: decision(action="wait", hold_seconds=2))
    g.run(70, screen(1), reading=NOTHING)
    gaps = [round(b[0] - a[0]) for a, b in zip(g.calls, g.calls[1:])]
    assert gaps[:3] == [6, 12, 24]
    t = g.now
    g.run(3, screen(2), reading=NOTHING)  # something changed: look at once
    assert g.calls[-1][0] - t < 1.0


def test_a_wait_lasts_as_long_as_the_ai_said(monkeypatch, tmp_path):
    """A cab ride: every picture is different, and the AI asked for 10 seconds."""
    seeds = iter(range(10, 10_000))
    g = Game(monkeypatch, tmp_path, lambda _g: decision(action="wait", hold_seconds=10))
    g.run(60, lambda: screen(next(seeds)))
    assert 5 <= len(g.calls) <= 7
    g.a._foot_event = "somebody is close"
    n = len(g.calls)
    g.run(2, lambda: screen(next(seeds)))
    assert len(g.calls) == n + 1


def test_a_long_wait_does_not_hold_under_water(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, lambda _g: decision(action="wait", hold_seconds=10))
    g.a.air = NS(underwater=False)
    g.a._action_until, g.a.action = g.now + 10, "wait"
    assert g.a._not_needed(screen(1), g.now, 1.0)
    g.a.air.underwater = True
    assert not g.a._not_needed(screen(1), g.now, 1.0)


def test_dry_runs_ask_as_before(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, drive, learned=LearnedSteps(":memory:"))
    g.a.pad.dry_run = True
    g.run(60, screen(1))
    assert len(g.calls) >= 10 and g.a._episode is None


# --------------------------------------------------------------------------- learned steps
MENU = [("open_map", "none"), ("interact", "X"), ("interact", "B")]


class Menu:
    """Screens 0..n: the right button leads to the next one; on the last one the AI says it is finished."""

    def __init__(self):
        self.at, self.taps = 0, []

    def tap(self, button, _s=0.1):
        self.taps.append(button)
        want = {"open_map": "BACK"}.get(MENU[self.at][0], MENU[self.at][1]) if self.at < len(MENU) else None
        if button == want:
            self.at += 1


def play(monkeypatch, tmp_path, db, objective="sleep", answer=None):
    menu = Menu()

    def ai(_g):
        if menu.at == len(MENU):
            return decision(action="complete", target_status="collected_now")
        action, button = MENU[menu.at]
        return decision(action=action, button=button, hold_seconds=0.5, pickups_seen=["Letter Scrap 9"])
    g = Game(monkeypatch, tmp_path, answer or ai, learned=db)
    g.a.cfg.objective, g.a.pad.tap = objective, menu.tap
    g.menu = menu
    g.run(60, lambda: screen(menu.at), reading=NOTHING)
    return g


def test_steps_are_learned_and_repeated(monkeypatch, tmp_path):
    db = LearnedSteps(tmp_path / "l.db")
    first = play(monkeypatch, tmp_path, db)
    assert len(first.calls) == 4 and db.count() == 4 and first.a.paused  # 3 steps and a note
    db.close()
    db = LearnedSteps(tmp_path / "l.db")  # survives a restart
    second = play(monkeypatch, tmp_path, db)
    assert second.menu.taps == first.menu.taps and second.a.paused
    assert len(second.calls) == 1 and second.a.saved_calls == 3  # only "is it finished?" is asked
    assert db.count() == 4 and any("Own memory" in m for m in second.logs)
    other = play(monkeypatch, tmp_path, db, objective="eat")
    assert len(other.calls) == 4


def test_a_step_without_effect_goes_to_the_ai_and_is_dropped(monkeypatch, tmp_path):
    db = LearnedSteps(":memory:")
    play(monkeypatch, tmp_path, db)
    monkeypatch.setattr("test_fewer_calls.MENU",
                        [MENU[0], ("interact", "Y"), MENU[2]])  # an update changed the button
    again = play(monkeypatch, tmp_path, db)
    assert again.a.paused and "Y" in again.menu.taps and len(again.calls) == 2
    third = play(monkeypatch, tmp_path, db)
    assert third.menu.taps == ["BACK", "Y", "B"] and len(third.calls) == 1


def test_a_failed_attempt_and_the_players_help_teach_nothing():
    db, d = LearnedSteps(":memory:"), decision(action="interact", button="X")
    pic = fingerprint(screen(1))
    ep = db.begin("g", "o")
    db.observe(ep, pic, d)
    assert db.finish(ep, False) == 0 and db.count() == 0
    ep = db.begin("g", "o")
    db.observe(ep, pic, d)
    ep.spoiled = True
    assert db.finish(ep, True) == 0 and db.count() == 0
    ep = db.begin("g", "o")
    db.observe(ep, pic, d)
    assert db.finish(ep, True) == 1
    ep = db.begin("g", "O ")
    assert db.recall(ep, pic).button == "X" and db.recall(ep, pic) is None
    db.finish(ep, False)
    assert db.recall(db.begin("g", "o"), pic) is None  # lost its credit
    db.clear()
    assert db.count() == 0


def test_detours_that_lead_back_are_left_out_and_the_ai_looks_now_and_then():
    db = LearnedSteps(":memory:")
    pics = [fingerprint(screen(i)) for i in range(12)]
    ep = db.begin("g", "o")
    for i, button in ((0, "A"), (1, "Y"), (0, "X"), (2, "B")):  # screen 1 was a wrong turn
        db.observe(ep, pics[i], decision(action="interact", button=button))
    db.observe(ep, pics[5], decision(action="walk"))  # not a menu step
    assert db.finish(ep, True) == 2
    ep = db.begin("g", "o")
    assert db.recall(ep, pics[1]) is None and db.recall(ep, pics[0]).button == "X"
    ep = db.begin("g", "long")
    for p in pics:
        db.observe(ep, p, decision(action="interact", button="A"))
    db.finish(ep, True)
    ep = db.begin("g", "long")
    assert sum(db.recall(ep, p) is not None for p in pics) == MAX_IN_ROW


def test_another_highlighted_row_is_another_screen():
    menu = np.full((1080, 1920, 3), 30, np.uint8)
    a, b = menu.copy(), menu.copy()
    a[300:345, 100:500] = 220
    b[345:390, 100:500] = 220
    noisy = np.clip(a.astype(int) + np.random.default_rng(0).integers(-12, 13, a.shape), 0, 255).astype(np.uint8)
    assert same_screen(fingerprint(a), fingerprint(noisy)) and not same_screen(fingerprint(a), fingerprint(b))


def test_the_database_does_not_store_what_was_read_from_the_picture():
    db = LearnedSteps(":memory:")
    ep = db.begin("g", "o")
    pic = fingerprint(screen(1))
    db.observe(ep, pic, decision(action="interact", button="A", pickups_seen=["Letter Scrap 9"], trophies_seen=["T"]))
    db.finish(ep, True)
    d = db.recall(db.begin("g", "o"), pic)
    assert d.pickups_seen == [] and d.trophies_seen == []


def test_the_end_of_a_long_autodrive_is_noticed(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, lambda _g: decision(action="wait", hold_seconds=2))
    g.a.action, g.a.autodriving, g.a._autodrive_sent_t = "autodrive", True, g.now
    g.a._last_plan_t, g.a._action_until = g.now, g.now + 10
    g.run(60, screen(1), reading=NOTHING)  # cinematic camera, no minimap
    assert g.calls == []
    t = g.now
    g.run(3, screen(2))
    assert g.calls and g.calls[0][0] - t < 1.0 and "minimap returned" in g.calls[0][1]
