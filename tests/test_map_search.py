"""Searching the map without end: the AI is warned, then the target is dropped. No capture, no AI."""

import numpy as np

from agent_base import MAP_LIMIT, MAP_LIMIT_KNOWN, MAP_WARN
from missions import Target
from test_agent_targets import decision, feed, make_agent, targets
from test_fewer_calls import NOTHING, Game


def scan(a, n, action="map_cursor"):
    for _ in range(n):
        feed(a, decision(action=action))


def test_the_next_target_after_too_many_moves(tmp_path):
    a, logs, store, _ = make_agent(tmp_path, targets())
    scan(a, MAP_LIMIT - 1)
    assert a.target.name == "Letter Scrap #1"
    scan(a, 1, "open_map")
    assert a.target.name == "Letter Scrap #2" and a._map_moves == 0 and not a.paused
    assert store.get("Letter Scrap #1").status == "not_found" and not store.is_done("Letter Scrap #1")


def test_more_patience_when_the_place_is_known(tmp_path):
    a, *_ = make_agent(tmp_path, [Target("go", "Scrap", location_hint="under the pier")])
    scan(a, MAP_LIMIT_KNOWN - 1)
    assert not a.paused
    scan(a, 1)
    assert a.paused


def test_a_press_starts_the_count_again_waiting_does_not(tmp_path):
    a, *_ = make_agent(tmp_path, targets())
    scan(a, 5)
    scan(a, 1, "wait")
    assert a._map_moves == 5
    scan(a, 1, "interact")
    assert a._map_moves == 0


def test_a_dry_run_pauses_and_records_nothing(tmp_path):
    a, logs, store, _ = make_agent(tmp_path, targets())
    a.pad.dry_run = True
    scan(a, MAP_LIMIT)
    assert a.paused and a.target.name == "Letter Scrap #1" and store.get("Letter Scrap #1") is None


def test_a_detour_is_dropped_and_the_objective_resumes(tmp_path):
    a, *_ = make_agent(tmp_path)
    scan(a, 3)
    rule = next(iter(a.behaviour.care.values()))
    assert a._start_care(rule, "test", None) and a._map_moves == 0
    while a._care is not None:
        scan(a, 1)
    assert a._care is None and a.cfg.objective == "single" and not a.paused


def test_the_ai_is_warned(monkeypatch, tmp_path):
    g = Game(monkeypatch, tmp_path, lambda _g: decision(action="map_cursor"))
    seen = []
    submit = g.a._pool.submit
    g.a._pool.submit = lambda f, j, o, telemetry, h: (seen.append("map_search" in telemetry), submit(f, j, o, telemetry, h))[1]
    g.run(120, np.zeros((540, 960, 3), np.uint8), reading=NOTHING)
    assert seen == [False] * MAP_WARN + [True] * (MAP_LIMIT - MAP_WARN) and g.a.paused
