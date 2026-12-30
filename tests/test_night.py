"""The morning report of a list of goals."""

import re

import cv2
import numpy as np
import pytest
from test_goal_list import walk  # noqa: F401 - a fixture
from test_goals import GTA

import night
from goal_list import GoalList, Step, Tried
from goals import Goal, understand

FRAME = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8)
MAP = (20, 540, 300, 700)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(night, "FOLDER", tmp_path / "reports")
    return tmp_path / "reports"


def tried(text="Work out", ok=True, why="the counter is full", began=0.0, **kw):
    return Tried(text, 1, 1.7e9 + began, 1.7e9 + began + 90, ok, why, **kw)


def some(*tries, **kw):
    return GoalList([Step(t.text) for t in tries], history=list(tries), run="20270101-010203", **kw)


# ------------------------------------------------------------------ pictures
@pytest.mark.parametrize("text, ok, sharp", (
    ("Work out", True, True), ("Go to the nearest gym", True, True), ("Refuel", True, True), ("Go to the nearest gym", False, False),
    ("Go to my marker", True, False), ("Meditate", True, False), ("Save my game", True, False), ("Scan this place", True, False),
    ("Go to the nearest food place", True, False)))
def test_only_known_places_are_shown_as_they_are(text, ok, sharp):
    assert night.shows_people(understand(text, GTA), ok, text) is sharp


def test_the_word_alone_is_enough():
    assert not night.shows_people(Goal("workout"), True, "Work out at the nudist camp")


def test_a_coarse_picture_shows_nobody_but_the_minimap():
    f = cv2.imdecode(np.frombuffer(night.picture(FRAME, False, MAP), np.uint8), cv2.IMREAD_COLOR)
    assert f.shape == (540, 960, 3)
    block = f[5:35, 5:35].astype(int)
    assert np.ptp(block, axis=(0, 1)).max() < 12  # one colour
    x0, y0, x1, y1 = (round(v * 0.75) for v in MAP)
    assert f[y0 + 9:y1 - 9, x0 + 9:x1 - 9].std() > 20
    sharp = cv2.imdecode(np.frombuffer(night.picture(FRAME, True, MAP), np.uint8), cv2.IMREAD_COLOR)
    assert sharp[5:35, 5:35].std() > 20


def test_the_oldest_pictures_go_first(folder):
    import os
    d = folder / "goals-1"
    d.mkdir(parents=True)
    for i in range(6):
        (d / f"goal-{i}.jpg").write_bytes(b"x" * 100_000)
        os.utime(d / f"goal-{i}.jpg", (i, i))
    other = [d / "holiday.jpg", folder / "20260101-000000"]
    other[0].write_bytes(b"x" * 900_000)
    other[1].mkdir()
    (other[1] / "goal-0.jpg").write_bytes(b"x")
    assert night.tidy(0.35) == 3
    assert sorted(p.name for p in d.glob("goal-*")) == ["goal-3.jpg", "goal-4.jpg", "goal-5.jpg"]
    assert other[0].exists() and (other[1] / "goal-0.jpg").exists()


def test_no_pictures_at_all(folder):
    assert night.NightReport(some(tried()), 0).keep(FRAME, Goal("workout"), True, "Work out", MAP) == "" and not folder.exists()


# ------------------------------------------------------------------ the page
def test_what_it_says():
    g = some(tried(numbers={"repetitions": 20}), tried("Go to my marker", False, "the police <are> after the character", 100),
             tried("Go to my marker", True, "arrived", 300, numbers={"$ spent on cabs": 46}), tried("Meditate", False, "too short", 500),
             rounds=2, round=1, stopped="you took the controller")
    text = " ".join(night.in_short(g))
    assert "2 goals done, 1 not" in text and "goal 1 of 4 in round 2 of 2: you took the controller" in text
    assert "no AI was asked" in text and "cabs cost $46" in text
    page = night.page(g, night.folder_of(g))
    assert "&lt;are&gt;" in page and "<are>" not in page and "<img" not in page
    failed = page.split("What failed")[1].split("</ul>")[0]
    assert "Meditate" in failed and "marker" not in failed  # that was done at the second try
    assert "repetitions: <b>20</b>" in page and not re.search(r"(src|href)=\"http", page)
    assert night.lines(g).count("NOT DONE") == 2


def test_an_empty_one_and_a_very_long_one():
    assert "Nothing was done yet" in night.page(GoalList(run="1"), night.FOLDER)
    g = some(*(tried(began=i) for i in range(night.MOST_ROWS + 5)))
    assert "5 older rows" in night.page(g, night.FOLDER) and night.lines(g).count("done  ") == night.MOST_ROWS + 5


def test_a_full_disk_does_no_harm(monkeypatch, folder):
    folder.parent.joinpath("reports").write_text("a file where the folder should be")
    r = night.NightReport(some(tried()))
    assert r.write() is None and r.keep(FRAME, Goal("workout"), True, "Work out", MAP) == ""


def test_the_list_remembers_it(tmp_path):
    g = some(tried(picture="goal-1.jpg", numbers={"breaths": 12.0}))
    g.file = tmp_path / "g.json"
    g.save()
    new = GoalList.load(g.file)
    assert new.history == g.history and new.run == g.run
    g.run, g.history[0].picture = "../../evil", "../../x.jpg"
    g.save()
    new = GoalList.load(g.file)
    assert new.run == "" and new.history[0].picture == "x.jpg"
    g.start_over()
    assert g.run == ""


# ------------------------------------------------------------------ in the loop
def test_it_is_there_after_every_goal(walk, tmp_path, folder):  # noqa: F811
    g = GoalList([Step("Go to my marker"), Step("Go to my marker")], file=tmp_path / "g.json")
    g.begin()
    seen = []

    def each(t):
        files = list(folder.glob("goals-*/morning.html"))
        if files:
            seen.append(files[0].read_text(encoding="utf-8").count("✓ done"))
    t = walk(g, each)
    t.through()
    assert set(seen) >= {1} and night.folder_of(g).joinpath("log.txt").read_text(encoding="utf-8").count("done  ") == 2
    assert all((night.folder_of(g) / h.picture).exists() for h in g.history) and len({h.picture for h in g.history}) == 2
