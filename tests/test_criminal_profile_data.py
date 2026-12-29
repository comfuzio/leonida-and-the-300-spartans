"""The criminal profile facts: complete, inside the scale, credited."""

import json
from pathlib import Path

DATA = json.loads((Path(__file__).parents[1] / "assets/gta_vi_criminal_profile.json").read_text("utf-8"))


def test_source_is_credited_and_marked_unofficial():
    assert DATA["official"] is False
    assert DATA["source"]["author"] and DATA["source"]["url"].startswith("https://")


def test_events_are_complete_and_on_the_scale():
    low, high = DATA["scale"]["min"], DATA["scale"]["max"]
    assert low < 0 < high
    assert len({e["id"] for e in DATA["events"]}) == len(DATA["events"])
    for e in DATA["events"]:
        assert e["how"] and e["where"] and e["confidence"] in DATA["confidence"]
        assert e["icon"] in {*DATA["scale"]["order"], "angel"}
        assert set(e.get("points_by_profile", {})) <= set(DATA["scale"]["order"])
        for p in (e["points"], *e.get("points_by_profile", {}).values(), *e.get("points_range", ())):
            assert p is None or low < p < high


def test_the_signs_fit_the_icons():
    for e in DATA["events"]:
        if e["points"]:
            assert (e["points"] < 0) == (e["icon"] in {"violent", "psycho"}), e["id"]
