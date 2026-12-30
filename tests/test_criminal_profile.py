"""The criminal profile: calculator, page and pop-up reader (criminal_profile.py, profile_dialog.py, profile_popups.py).
The pop-ups are drawn from a description; no picture from the game was there to compare."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import criminal_profile as cp  # noqa: E402
import profile_popups as pop  # noqa: E402
from agent_base import AgentConfig  # noqa: E402
from build import __file__ as build_file  # noqa: E402
from profile_dialog import ProfileDialog  # noqa: E402
from test_signs import scenery, seen_through_the_stream  # noqa: E402


# ------------------------------------------------------------------ the numbers
def test_a_perfect_store():
    p = cp.plan({"alarm_disabled": 1, "footage_deleted": 1, "store_controlled": 1}, "hardened")
    assert (p.low, p.high, p.unknown) == (3, 3, ()) and p.text() == "+3 points"


def test_the_profile_changes_what_a_kill_costs():
    assert [cp.plan({"civilian_killed": 2}, p).low for p in cp.ORDER] == [-4, -4, -10, -10]
    assert cp.plan({"lethal": 1}, "violent").low == 1 and cp.plan({"lethal": 1}, "professional").low == -1


def test_ranges_and_unknown_numbers_are_said():
    p = cp.plan({"incognito": 2, "operation_non_lethal": 1, "nonsense": 5}, "violent")
    assert (p.low, p.high) == (1, 2) and p.unknown == ("operation_non_lethal",)
    assert p.text() == "+1 to +2 points, and some without a known number"


def test_the_scale_has_ends():
    assert cp.lands(9, cp.Points(5, 5)) == (10, 10) and cp.lands(-99, cp.Points(-5, 2)) == (-100, -97)
    assert cp.lands(None, cp.Points(5, 5)) is None


@pytest.mark.parametrize("profile, points, change, warns", (
    ("psycho", None, -2, True), ("psycho", None, 3, False), ("psycho", -85, 3, True), ("violent", -70, -12, True),
    ("violent", -70, -4, False), ("hardened", None, -5, False), ("hardened", None, -20, True), ("professional", 5, -5, False)))
def test_the_warning_before_irredeemable(profile, points, change, warns):
    text = cp.warning(profile, points, cp.Points(change, change))
    assert bool(text) is warns and (not warns or "cannot be undone" in text)


# ------------------------------------------------------------------ the file
def test_the_file_survives_a_restart_and_nonsense(tmp_path):
    f = tmp_path / "p.json"
    b = cp.Book.load(f)
    b.profile, b.points, b.counts = "violent", -20.0, {"undetected": 2}
    b.saw("psycho"), b.saw("psycho"), b.save()
    again = cp.Book.load(f)
    assert again == b and again.seen["psycho"] == 2 and "psycho 2" in again.tally()
    for bad in ("", "[]", "null", '{"profile": 5, "points": "x"}', '{"counts": [1], "seen": {"psycho": "x"}}', '{"points": NaN}'):
        f.write_text(bad, encoding="utf-8")
        got = cp.Book.load(f)
        assert got.profile in cp.ORDER and got.tally()


def test_the_numbers_are_in_the_package():
    assert '"gta_vi_criminal_profile.json"' in Path(build_file).read_text(encoding="utf-8")


# ------------------------------------------------------------------ the page
@pytest.fixture
def page(tmp_path):
    app = QApplication.instance() or QApplication([])
    assert app is not None
    d = ProfileDialog(book=cp.Book.load(tmp_path / "p.json"))
    yield d
    d.close()


def test_the_page_says_unofficial_and_calculates(page):
    assert any("Unofficial" in w.text() for w in page.findChildren(type(page.total)))
    page.spins["no_casualties"].setValue(1)
    page.spins["undetected"].setValue(1)
    assert "+6 points" in page.total.text() and "unofficial" in page.total.text() and page.danger.isHidden()
    page.points.setValue(0)
    assert "from 0 to about +6" in page.total.text()


def test_the_page_warns(page):
    page.profile.setCurrentIndex(0)
    page.spins["civilian_killed"].setValue(1)
    assert not page.danger.isHidden() and "cannot be undone" in page.danger.text()
    page.clear()
    assert page.danger.isHidden() and not page.book.counts


def test_the_count_of_a_running_agent_is_kept(page):
    other = cp.Book.load(page.book.file)
    other.saw("violent"), other.save()
    page.spins["undetected"].setValue(3)
    d = json.loads(page.book.file.read_text(encoding="utf-8"))
    assert d["seen"]["violent"] == 1 and d["counts"] == {"undetected": 3} and "violent 1" in page.tally.text()
    page.forget()
    assert cp.Book.load(page.book.file).seen["violent"] == 0


# ------------------------------------------------------------------ the pop-ups
def popup(name, seed=3, icon=None, bright=1.0, x=1330, y=300):
    """Icon and word, as they might look."""
    f = (scenery(seed=seed).astype(np.float32) * bright).astype(np.uint8)
    cv2.rectangle(f, (x - 20, y - 40), (x + 330, y + 40), (28, 24, 22), -1)
    colour = {"psycho": (150, 150, 150), "violent": (190, 50, 150), "hardened": (60, 140, 200), "professional": (200, 170, 60)}[icon or name]
    cv2.circle(f, (x + 14, y), 24, colour, -1)
    if (icon or name) == "psycho":
        for dx in (-9, 9):
            cv2.circle(f, (x + 14 + dx, y - 4), 4, (30, 30, 230), -1)
    cv2.putText(f, name.upper(), (x + 58, y + 11), (245, 245, 245), cv2.FontFace("sans"), 30, 700)
    return seen_through_the_stream(f)


@pytest.mark.parametrize("name", cp.ORDER)
@pytest.mark.parametrize("bright", (1.0, 0.25))
def test_each_pop_up_is_read(name, bright):
    assert [pop.look(popup(name, seed, bright=bright)) for seed in (3, 4)] == [name] * 2


def test_what_does_not_fit_together_does_not_count():
    assert pop.look(popup("psycho", icon="violent")) == "" and pop.look(popup("violent", icon="hardened")) == ""
    assert not any(pop.look(seen_through_the_stream(scenery(seed=s))) for s in range(6))


def test_one_pop_up_counts_once_and_the_next_one_again():
    w, f, plain = pop.Watch(), popup("violent"), scenery()
    seen = [w.see(f if t < 3 or 6 < t < 9 else plain, t) for t in np.arange(0, 12, 0.05)]
    assert [s for s in seen if s] == ["violent", "violent"]


def test_counting_is_off_at_first():
    assert AgentConfig().count_profile is False
