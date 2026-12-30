"""Saving, with a drawn pause menu that answers the buttons. How the real one looks and moves was only read about, so it is
drawn in several ways. What counts: no other save is ever overwritten, and Square is never pressed."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from test_mapindex import write
import test_meditate

import menutext
import savegame
from controller import Controller
from savegame import Saver, is_name, look, over

W, H = 1280, 720
TABS = ("MAP", "BRIEF", "STATS", "GAME", "SETTINGS")
SLOTS = ["Hamlet Nights 22%", "Hamlet Nights 35%", "Muscle Sands 12%", "Zenith Plaza 48%", "Boat Trip 51%", "Old Harbour 7%"]
OURS = "Hamlet Nights 35%"


def put(f, name, x, y):
    """A button sign, as large as in the game."""
    small = np.zeros((40, 40, 3), np.uint8)
    test_meditate.put(small, name, 20, 20)
    f[y - 11:y + 11, x - 11:x + 11] = cv2.resize(small[11:29, 11:29], (22, 22), interpolation=cv2.INTER_CUBIC)


def bar(f, x, y, w, h):
    f[y - h // 2:y + h // 2, x:x + w] = 245


class Menu:
    """``deaf``: these presses (counted) are lost. ``jump``: after so many presses in the list the cursor is at the top."""

    def __init__(self, slots=SLOTS, wrap=True, deaf=(), jump=0, spoil="", first=0, tab="RB", fade=0, answer="yes", start=0):
        self.slots, self.wrap, self.deaf, self.jump, self.spoil, self.tab = list(slots), wrap, set(deaf), jump, spoil, tab
        self.at, self.t, self.e, self.i, self.first = "game", start, 0, 0, first
        self.answer, self.n, self.moved = answer, 0, 0
        self.pressed, self.saved, self.deleted = [], [], []
        self.world = cv2.resize(np.random.default_rng(6).integers(30, 110, (9, 16, 3), np.uint8), (W, H))

    @property
    def entries(self):
        return ("SAVE", "LOAD", "NEW GAME", "QUIT")

    def tap(self, b):
        self.n += 1
        self.pressed.append(b)
        if self.n in self.deaf:
            return
        step = {"DPAD_DOWN": 1, "DPAD_UP": -1}.get(b, 0)
        if self.at == "game":
            if b == "START" and self.spoil != "no menu":
                self.at = "tabs"
        elif b == "X":
            self.deleted.append(self.slots[self.i])
        elif self.at == "tabs":
            if b == self.tab:
                self.t = (self.t + 1) % len(TABS)
            elif b == "A" and TABS[self.t] == "GAME":
                self.at, self.e = "entries", 1
            elif b == "B":
                self.at = "game"
        elif self.at == "entries":
            self.e = (self.e + step) % 4
            if b == "A" and self.e == 0 and self.spoil != "mission":
                self.at, self.i = "slots", self.first
            elif b == "A" and self.e:
                self.deleted.append("wrong entry")
            elif b == "B":
                self.at = "tabs"
        elif self.at == "slots":
            if step:
                self.moved += 1
                n = len(self.slots)
                self.i = (self.i + step) % n if self.wrap else min(n - 1, max(0, self.i + step))
                if self.jump and self.moved == self.jump:
                    self.i = 0
            elif b == "A":
                if self.spoil == "slips":  # the cursor jumps in the last moment
                    self.i = 0
                self.at = "ask" if self.spoil != "no question" else "slots"
            elif b == "B":
                self.at = "entries"
        elif self.at == "ask":
            if self.answer.startswith("bar") and step:
                self.answer = "bar yes" if self.answer == "bar no" else "bar no"
            elif b == "A":
                if self.answer != "bar no":
                    (self.deleted if self.spoil in ("delete", "load") else self.saved).append(self.slots[self.i])
                    self.slots[self.i] = "Newest Mission 36%"
                self.at = "slots"
            elif b == "B":
                self.at = "slots"

    def picture(self):
        if self.at == "game":
            return self.world
        f = (self.world * 0.25).astype(np.uint8)
        for j, name in enumerate(TABS):
            x = 90 + 200 * j
            mine = j == self.t
            if mine:
                bar(f, x - 14, 60, 150, 34)
            write(f, name, x, 60, 20, dark=mine)
        if TABS[self.t] == "GAME" and self.at in ("tabs", "entries"):
            for j, name in enumerate(self.entries):
                y = 150 + 44 * j
                mine = self.at == "entries" and j == self.e
                if mine:
                    bar(f, 90, y, 330, 36)
                write(f, name, 104, y, 20, dark=mine)
        if self.at in ("slots", "ask"):
            write(f, "SAVE GAME", 104, 110, 22)
            top = max(0, self.i - 9)
            for j, name in enumerate(self.slots[top:top + 10]):
                y = 160 + 44 * j
                mine = top + j == self.i
                if mine:
                    bar(f, 90, y, 520, 36)
                write(f, name, 104, y, 20, dark=mine)
            put(f, "X", 1000, 690)
            write(f, "DELETE", 1025, 690, 17)
        if self.at == "ask":
            f = (f * 0.35).astype(np.uint8)
            f[250:470, 330:950] = 25
            named = {"wrong name": "Hamlet Nights 22%", "no name": "this save"}.get(self.spoil, self.slots[self.i])
            write(f, {"delete": "Delete this save?", "load": "Load this save?"}.get(self.spoil, "Overwrite this save?"), 360, 290, 22)
            write(f, named, 360, 335, 22)
            if self.answer.startswith("bar"):
                for j, name in enumerate(("NO", "YES")):
                    mine = self.answer == "bar " + name.lower()
                    if mine:
                        bar(f, 350, 385 + 42 * j, 200, 36)
                    write(f, name, 364, 385 + 42 * j, 20, dark=mine)
            else:
                put(f, "X" if self.answer == "square" else "A", 380, 430)
                write(f, "YES", 408, 430, 20)
                put(f, "B", 520, 430)
                write(f, "NO", 548, 430, 20)
        return f


class Real(Menu):
    """As on pictures from a PS5: "Name (35%)", the date in the same row, the question on a page of its own, and the signs
    right of YES and NO."""
    ask = "will be permanently overwritten with your new save."
    title = "OVERWRITE SAVED GAME?"

    def __init__(self, slots, **how):
        super().__init__(slots, **how)
        self.dates = [f"12/{27 - j}/26 1{j}:20" for j in range(len(slots))]
        self.asks_for = None  # another row than the marked one

    def picture(self):
        if self.at not in ("slots", "ask"):
            return super().picture()
        f = np.full((H, W, 3), (95, 50, 80), np.uint8)
        if self.at == "ask":
            j = self.i if self.asks_for is None else self.asks_for
            write(f, self.title, 312, 340, 30)
            write(f, f'"{self.slots[j]}" ({self.dates[j]})', 312, 392, 20)
            write(f, self.ask, 312, 424, 20)
            for x, name, sign, at in ((1130, "YES", "A", 1182), (1202, "NO", "B", 1241)):
                write(f, name, x, 690, 16)
                put(f, sign, at, 690)
            return f
        write(f, "SAVE", 30, 60, 30)
        for j, name in enumerate(self.slots):
            y = 135 + 43 * j
            if j == self.i:
                bar(f, 30, y, 620, 38)
            write(f, name, 38, y, 20, dark=j == self.i)
            write(f, self.dates[j], 480, y, 20, dark=j == self.i)
        write(f, self.slots[self.i].upper(), 780, 135, 26)
        for x, name, sign in ((760, "DELETE", "X"), (900, "OVERWRITE", "A"), (1080, "BACK", "B")):
            write(f, name, x, 680, 17)
            put(f, sign, x + (90 if name == "DELETE" else 125 if name == "OVERWRITE" else 62), 680)
        return f


REAL = ["Building a Life (18%)", "Coffee Break (35%)", "The End of the Road (76%)", "Honest Abe (99%)", "The End of the Road (22%)"]


def play(m, slot=OURS, late=0.15, rate=20, seconds=300, cover=None, frozen=0.0, save=None):
    """``cover``: changes the picture for 0.6 s after the last Cross; ``frozen``: no new picture for so long then."""
    s, t, later, key, shown, last = Saver(slot, 0.0), 0.0, [], None, None, None
    while not s.done and t < seconds:
        while later and later[0][0] <= t:
            m.tap(later.pop(0)[1])
        now = (m.at, m.t, m.e, m.i, m.answer, tuple(m.slots))
        if s.asked and last is None:
            last = t
        hidden = cover is not None and last is not None and t - last < 0.6
        now = (*now, hidden)
        fresh = last is None or t - last > frozen  # a stream goes on when nothing moves
        if now != key and fresh:
            key, shown = now, cover(m.picture()) if hidden else m.picture()
        p = s.update(shown, t, fresh)
        assert p.lx == p.ly == p.lt == p.rt == 0 and p.keep == ""
        if p.press:
            later.append((max([t + (late() if callable(late) else late), *(x for x, _ in later)]), p.press))
        t += 1 / rate
    assert s.done and "X" not in m.pressed and not m.deleted, (s.why, m.pressed, m.deleted)
    assert set(m.saved) <= {save or slot}, "the wrong save was overwritten"
    return s


def line(text, dark=False, size=20):
    f = np.full((50, 700, 3), 245 if dark else 30, np.uint8)
    write(f, text, 20, 25, size, dark=dark)
    return menutext.read(f[8:44].min(2), dark)


@pytest.mark.parametrize("dark", (False, True))
@pytest.mark.parametrize("name", ("Hamlet Nights 35%", "Old Harbour 7%", "Muscle Sands 100%", "35%", "The Big One"))
def test_the_name_is_recognised(name, dark):
    assert is_name(line(name, dark), name)


@pytest.mark.parametrize("shown", ("Hamlet Nights 22%", "Hamlet Nights 36%", "Hamlet Nights 3%", "Hamlet Nights 5%", "Hamlet Nights 85%",
                                   "Hamlet Nights 53%", "Hamlet Nights", "Zenith Plaza 35%", "Hamlet 35%"))
def test_a_similar_name_is_another_save(shown):
    assert not is_name(line(shown), OURS)


@pytest.mark.parametrize("dark", (False, True))
@pytest.mark.parametrize("typed", ("The End of the Road (35%)", "The End of the Road 35%"))
def test_the_percent_in_brackets_counts(typed, dark):
    assert is_name(line("The End of the Road (35%) 12/27/26 02:41", dark, 18), typed)
    for other in (22, 25, 31, 34, 53, 55, 75, 99, 3, 5):
        assert not is_name(line(f"The End of the Road ({other}%) 12/27/26 02:41", dark, 18), typed), other
    assert not is_name(line("(Autosave) The End of the Road (35%)", dark, 18), typed)


@pytest.mark.parametrize("slot", ("Coffee Break (35%)", "Coffee Break 35%", "The End of the Road (22%)", "Honest Abe (99%)"))
@pytest.mark.parametrize("wrap", (True, False))
def test_it_saves_in_the_real_menu(slot, wrap):
    m = Real(REAL, wrap=wrap)
    save = next(v for v in REAL if v.replace("(", "").replace(")", "") == slot.replace("(", "").replace(")", ""))
    s = play(m, slot, save=save)
    assert s.ok and m.saved == [save] and m.at == "game", (s.why, m.pressed)


@pytest.mark.parametrize("slot", ("Coffee Break (36%)", "The End of the Road (75%)", "The End of the Road (32%)", "The End of the Road", "Building a Life"))
def test_the_real_menu_without_that_save(slot):
    m = Real(REAL)
    s = play(m, slot)
    assert not s.ok and not m.saved and s.why


def test_the_real_question_about_another_percent():
    m = Real(REAL)
    m.asks_for = 2  # "The End of the Road (76%)" for "(22%)"
    s = play(m, REAL[4])
    assert not s.ok and not m.saved and "does not name" in s.why, s.why


@pytest.mark.parametrize("title, ask", (("START A NEW GAME?", "and all unsaved progress will be lost. Save first."), ("DELETE SAVED GAME?", "will be permanently deleted."),
                                        ("LOAD SAVED GAME?", "Unsaved progress will be lost.")))
def test_other_questions_on_the_real_page(title, ask):
    m = Real(REAL)
    m.title, m.ask = title, ask
    s = play(m, REAL[1])
    assert not s.ok and not m.saved, s.why


def test_two_real_saves_with_the_same_name():
    m = Real([*REAL, "Coffee Break (35%)"])
    s = play(m, REAL[1])
    assert not s.ok and not m.saved and "more than one" in s.why


def test_every_number_is_told_from_every_other():
    lines = {n: line(f"{n}%") for n in range(0, 101, 3)}
    for n, read in lines.items():
        for m in lines:
            assert not is_name(read, f"{m}%") or m == n, (n, m)


@pytest.mark.parametrize("how", (dict(), dict(wrap=False, first=3), dict(wrap=False, first=5), dict(first=1), dict(answer="bar no"), dict(answer="bar yes"),
                                 dict(tab="DPAD_RIGHT"), dict(start=3), dict(jump=3), dict(jump=7), dict(jump=9)), ids=str)
def test_it_saves_over_the_chosen_one(how):
    m = Menu(**how)
    s = play(m)
    assert s.ok and m.saved == [OURS] and m.at == "game", (s.why, m.pressed)


@pytest.mark.parametrize("deaf", range(1, 19))
def test_a_lost_press_does_no_harm(deaf):
    m = Menu(deaf=(deaf,))
    s = play(m)
    assert s.ok == (m.saved == [OURS])
    assert s.ok or deaf == 1  # nobody presses Options a second time: it would close the menu


@pytest.mark.parametrize("seed", range(6))
def test_many_lost_presses_never_overwrite_the_wrong_one(seed):
    rng = np.random.default_rng(seed)
    m = Menu(deaf=set((np.flatnonzero(rng.random(90) < 0.3) + 1).tolist()) - {1}, wrap=bool(seed % 2), jump=int(rng.integers(0, 9)))
    s = play(m, late=float(rng.uniform(0.05, 0.6)))
    assert m.saved in ([], [OURS]) and (not s.ok or m.saved)


@pytest.mark.parametrize("seed", range(8))
def test_presses_that_arrive_late_never_choose_the_wrong_entry(seed):
    """Up to 2.5 s late: then a press that seemed lost moves the mark just before Cross (found by tools/long_list.py)."""
    rng = np.random.default_rng(seed)
    m = Menu(wrap=bool(seed % 2))
    s = play(m, late=lambda: float(rng.uniform(0.8, 2.5)))  # play() checks what was chosen
    assert m.saved in ([], [OURS]) and (not s.ok or m.saved)


@pytest.mark.parametrize("spoil, why", (("delete", "something else"), ("load", "something else"), ("wrong name", "does not name"), ("no name", "does not name"),
                                        ("slips", "does not name"), ("no question", "did not ask"), ("mission", "may not allow"), ("no menu", "not recognised")))
def test_a_wrong_screen_ends_it(spoil, why):
    m = Menu(spoil=spoil)
    s = play(m)
    assert not s.ok and why in s.why and not m.saved and m.at == "game"


@pytest.mark.parametrize("behind", (False, True))
def test_the_question_wants_square(behind, monkeypatch):
    m = Menu(answer="square")
    if behind:  # "SAVE" stays marked in the menu behind the question
        real = m.picture

        def picture():
            f = real()
            if m.at in ("slots", "ask"):
                bar(f, 700, 200, 200, 36)
                write(f, "SAVE", 714, 200, 20, dark=True)
            elif m.at == "entries" and m.e == 0:
                f[130:170] = 30
                bar(f, 700, 200, 200, 36)
                write(f, "SAVE", 714, 200, 20, dark=True)
            return f
        monkeypatch.setattr(m, "picture", picture)
    s = play(m)
    assert not s.ok and "not clear that Cross" in s.why and not m.saved


@pytest.mark.parametrize("slots, why", (([*SLOTS, OURS], "more than one"), ([v for v in SLOTS if v != OURS], "there is no save"), ([], "")))
def test_an_unclear_list_ends_it(slots, why):
    m = Menu(slots or ["Empty", "Empty", "Empty"])
    s = play(m)
    assert not s.ok and why in s.why and not m.saved and m.at == "game"


FAR = [f"{n}%" for n in ("Boat Trip 51", "Old Harbour 7", "Muscle Sands 12", "Zenith Plaza 48", "Quiet Lagoon 63", "Fast Money 71", "Iron Gate 82",
                         "Coral Road 87", "Pink Sunset 93", "Deep Water 96", "Wild Card 97")]


@pytest.mark.parametrize("wrap", (True, False))
@pytest.mark.parametrize("first", (0, 8))
@pytest.mark.parametrize("slots", ([OURS, *FAR, OURS], [OURS, *FAR[:4], OURS, *FAR[4:]], [OURS + " 12/24", *FAR, OURS + " 12/29"], [OURS, *["Empty"] * 6, *FAR[:3], OURS],
                                   [OURS, *FAR[:3], OURS, *FAR[3:6], OURS]), ids=("ends", "middle", "dates", "empty", "three"))
def test_two_of_the_same_name_never_on_the_screen_together(slots, first, wrap):
    m = Menu(slots, wrap=wrap, first=first)
    s = play(m)
    assert not s.ok and not m.saved and "once" in s.why + s.why.replace("more than one", "once"), s.why


@pytest.mark.parametrize("slots", ([FAR[0], *["Empty"] * 6, OURS], [OURS, *["Empty"] * 9], [f"Other Job {n}%" for n in (82, 87, 93, 96, 97)] + [OURS], [OURS], [OURS, FAR[0]]), ids=len)
@pytest.mark.parametrize("wrap", (True, False))
def test_rows_that_look_alike(slots, wrap):
    m = Menu(slots, wrap=wrap)
    s = play(m)
    assert s.ok and m.saved == [OURS], (s.why, m.pressed)


def box(f):
    f = f.copy()
    f[230:490] = 20
    write(f, "Connection unstable", 400, 350, 22)
    return f


@pytest.mark.parametrize("cover", (lambda f: f * 0, lambda f: (f * 0.35).astype(np.uint8), lambda f: cv2.GaussianBlur(f, (0, 0), 6), box), ids=("black", "dim", "blurred", "box"))
@pytest.mark.parametrize("lost", (True, False))
def test_only_the_list_says_that_it_is_saved(cover, lost):
    first = Menu()
    play(first)
    m = Menu(deaf=(first.pressed.index("A", len(first.pressed) - 1 - first.pressed[::-1].index("A")) + 1,) if lost else ())
    s = play(m, cover=cover)
    assert s.ok == bool(m.saved) and m.saved in ([], [OURS]), s.why
    assert s.ok or lost


def test_the_last_cross_is_not_repeated_on_a_picture_that_stands_still():
    m = Menu()
    s = play(m, frozen=5.0)
    assert m.saved == [OURS] and m.at == "game" and not s.ok and "not clear" in s.why


@pytest.mark.parametrize("said", ("DEL ETE SAVE7", "Hemove thIs save7", "Delete this save?", "Load this save?"))
def test_a_badly_read_question_counts_as_the_wrong_one(said):
    s = Saver(OURS, 0.0)
    s.screen = savegame.Screen(lines=[menutext.Line(said, 400, 340, 200, 20, 0.7), replace(line(OURS), x=400, y=400)])
    assert "something else" in s._question(savegame.Screen())
    s.screen.lines[0] = replace(s.screen.lines[0], text="Overwrite this existing save?")
    assert s._question(savegame.Screen()) == "ours"


def test_without_a_name_nothing_is_pressed():
    m = Menu()
    assert not play(m, slot=" ").ok and not m.pressed


def test_a_game_without_the_menu_shows_no_bar():
    s = look(Menu().picture())
    assert not s.bars and not s.has(savegame.KNOWN)


@pytest.mark.parametrize("word, is_it", (("WASTED", True), ("BUSTED", True), ("MISSION PASSED", False), ("", False)))
def test_wasted_and_busted(word, is_it):
    f = Menu().world.copy()
    cv2.putText(f, word, (420, 390), (60, 60, 200) if word == "WASTED" else (240, 240, 240), cv2.FontFace("sans"), 90, 800)
    assert over(f) is is_it


def test_a_blocked_button_never_leaves_the_controller():
    pad = Controller(dry_run=True)
    pad.hold("X")
    pad.block("X")
    assert not pad.state.buttons
    pad.tap("X")
    pad.hold("X")
    assert not pad.state.buttons
    pad.set_state(type(pad.state)(buttons={"X", "A"}))  # the player's own controller is another matter
    assert pad.state.buttons == {"X", "A"}
    pad.set_state(type(pad.state)())
    pad.tap("X")
    assert not pad.state.buttons
    pad.block()
    pad.tap("X")
    assert "X" in pad.state.buttons
    pad.close()
