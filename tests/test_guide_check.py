"""Is there anything that says where the item is? Checked locally, before the first AI call."""

import os
from types import SimpleNamespace as NS

import pytest

from ign_scraper import Guide, GuideSection, covers, numbered_item
from learned import LearnedSteps, Note
from missions import Target
from test_agent_targets import make_agent

GOAL = "Collect Letter Scrap #12 following the IGN guide"
WRONG = Guide("https://x.y/Mattresses", "Geographies of Trash - Mattresses",
              [GuideSection(f"Mattress {i}", ["Behind the motel. " * 20]) for i in range(1, 31)])
RIGHT = Guide("", "Collectibles", [GuideSection("All Letter Scraps", ["Under the pier", "On the roof"])])


@pytest.mark.parametrize("text,item", [
    (GOAL, ("Letter Scrap #12", "")),
    ("Letter Scrap No. 7: under the pier", ("Letter Scrap #7", "under pier")),
    ("Go to the nearest gym", None), ("Go to 24/7 on Ocean Drive", None), ("Σκισμένο γράμμα #3", None)])
def test_numbered_item(text, item):
    assert numbered_item(text) == item


def test_covers():
    assert not covers(WRONG, GOAL) and covers(RIGHT, GOAL)
    assert covers(WRONG, "Mattress #12") and covers(WRONG, "Go to the gym")
    assert covers(Guide("https://ign.com/letter-scraps-locations", "Locations", []), GOAL)


def test_the_wrong_page_is_not_sent(tmp_path):
    a, *_ = make_agent(tmp_path)
    text = a._reference(WRONG, GOAL)
    assert "says nothing about Letter Scrap #12" in text and len(text) < 200
    assert "Under the pier" in a._reference(RIGHT, GOAL)


def test_what_the_app_asks_before_it_starts():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = pytest.importorskip("app")
    db = LearnedSteps(":memory:")
    win = NS(guide=None, learned=db, use_learned=NS(isChecked=lambda: True))
    ask = lambda goal=GOAL, target=None: app.MainWindow._nothing_says_where(win, target, goal, "GTA VI")  # noqa: E731
    assert "No guide is loaded" in ask()
    assert ask("Letter Scrap #12 under the pier") == "" and ask("Go to the nearest gym") == ""
    assert ask(target=Target(GOAL, location_hint="pier")) == "" and ask(target=Target(GOAL, guide_urls=["u"])) == ""
    win.guide = WRONG
    assert "does not mention Letter Scrap #12" in ask()
    db.write_down("GTA VI", "Letter Scrap #12", "searched the pier", False)
    assert ask()
    db.replace_notes("GTA VI", [Note("letter scrap 12", "on the roof", True)])
    assert ask() == ""
    db.clear(), db.replace_notes("GTA VI", [])
    win.guide = RIGHT
    assert ask() == ""
