"""The groups of the shooting range (range_plan.py), in the simulator of tools/range_sim.py. Not tried in the game."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import range_sim as sim  # noqa: E402
from range_plan import BODY, Book, Marksman, Place  # noqa: E402
from shooting_range import Command, Score, Seen  # noqa: E402

DT = 1 / 30


def shown(place, view, size=1.2, foe=True, head=1.92):
    return Seen(place[0] - view[0], place[1] - view[1], size, foe, head)


def play(m: Marksman, places, seconds: float, start: float = 0.0, slow: float = 1.0):
    """``places``: t -> what is there, in degrees of the range. -> when what was done, and where the view was then."""
    view, out, t = [0.0, 0.0], [], start
    while t < start + seconds:
        c = m.update(t, [shown(p, view) for p in places(t)], slow=slow)
        out.append((t, c, tuple(view)))
        view[0] += c.turn * m.gain * slow * DT
        view[1] += c.tilt * m.gain * slow * DT
        t += DT
    return out


def marksman(book=None, **kw):
    m = Marksman(book, learn=False, delay=0.0, **kw)
    m.start()
    return m


def test_the_multiplier_goes_up_to_five():
    s = Score()
    assert [s.hit(True) for _ in range(21)][4::5] == [100, 200, 300, 400] and s.factor == 5
    for _ in range(20):
        s.hit(True)
    assert s.factor == 5
    s.miss()
    assert s.factor == 4 and s.row == 15  # one step down, and its bar is empty


def test_two_on_the_body_then_the_head():
    out = play(marksman(), lambda t: [(0, 0)], 2.0)
    ups = [round(view[1], 1) for _, c, view in out if c.fire][:3]
    assert BODY == 2 and abs(ups[0]) < 0.4 and abs(ups[1]) < 0.4 and abs(ups[2] - 1.92) < 0.3


def test_straight_to_the_head_when_there_is_little_time():
    book = Book([Place(0, 0, True, 0.0, 0.7)])
    first = next(view for _, c, view in play(marksman(book), lambda t: [(0, 0)], 2.0) if c.fire)
    assert abs(first[1] - 1.92) < 0.4


def test_it_waits_already_aimed():
    book = Book([Place(0, 0, True, 0.0, 1.0), Place(-20, 2, True, 4.0, 7.0)])
    out = play(marksman(book), lambda t: [(-20, 2)] if t > 4.5 else [], 5.5)
    assert abs(next(v for t, _, v in out if t > 3.5)[0] + 20) < 1
    fired = next(t for t, c, _ in out if c.fire)
    assert fired < 5.0  # the group was half a second late, and it still waited there


def test_it_does_not_wait_for_ever_for_a_group_that_does_not_come():
    book = Book([Place(20, 0, True, 1.0, 3.0), Place(-20, 0, True, 6.0, 9.0)])
    out = play(marksman(book), lambda t: [(-20, 0)] if t > 6 else [], 8)
    assert any(c.fire for _, c, _ in out)


def test_reloading_waits_for_a_gap():
    book = Book([Place(0, 0, True, 0.0, 1.5), Place(5, 0, True, 1.8, 3.0), Place(0, 0, True, 9.0, 11.0)])
    m = marksman(book)
    m.shots = 12
    out = play(m, lambda t: [(0, 0)] if t < 1.0 else [(5, 0)] if 1.8 < t < 3 else [], 8)
    assert 3.0 < next(t for t, c, _ in out if c.reload) < 5


def test_who_only_watches_presses_nothing():
    m = marksman(watch=True)
    out = play(m, lambda t: [(5, 0)] if 1 < t < 3 else [], 5)
    m.stop()
    assert not any(c.fire or c.reload for _, c, _ in out)
    assert len(m.book.places) == 1 and abs(m.book.places[0].x - 5) < 0.5 and m.book.places[0].begin == pytest.approx(1.0, abs=0.3)


@pytest.mark.parametrize("foe", (False, None))
def test_never_near_somebody_also_not_near_their_head(foe):
    """The other one stands lower: their head is where the target's body is."""
    m, fired = marksman(), 0
    for i in range(60):
        fired += m.update(i * DT, [Seen(0, 0, 1.2, True, 1.92), Seen(0.5, -3.4, 1.2, foe, 1.92)]).fire
    assert not fired


def test_in_slow_motion_the_stick_is_pushed_further():
    a, b = marksman(), marksman()
    foe = [Seen(3, 0, 1.2, True, 1.92)]
    one, two = a.update(0.0, foe), b.update(0.0, foe, slow=0.5)
    assert two.turn == pytest.approx(min(1.0, 2 * one.turn))
    out = play(marksman(), lambda t: [(12, 0)], 2.0, slow=0.5)
    assert any(c.fire for _, c, _ in out)


def test_the_book_survives_a_file_and_nonsense():
    b = Book([Place(1, 2, True, 3, 4, 5)], 80.0, 0.15)
    assert Book.read(b.text()) == b
    for bad in ("", "[]", "{}", '{"places": [{}], "gain": 1, "delay": 1}', '{"places": [], "gain": NaN, "delay": 1}', "null"):
        assert Book.read(bad) == Book()


def test_another_round_makes_the_book_better_not_longer():
    b = Book([Place(10, 0, True, 5.0, 7.0)])
    b.add([Place(11, 0, True, 4.8, 7.5), Place(10, 0, True, 6.5, 7.4), Place(-9, 0, True, 5.0, 5.1)], new=False)
    assert b.places == [Place(10.5, 0, True, 4.8, 7.5)]
    b.add([Place(-20, 0, True, 5.0, 8.0)], new=False)
    assert len(b.places) == 2


def test_it_does_nothing_before_start():
    m = Marksman()
    assert m.update(0.0, [Seen(0, 0, 1.2, True)]) == Command()


def test_knowing_the_groups_is_worth_it():
    got = sim.compare(range(20, 23), 6)
    mean = {w: sum(r.score.points for r in rs) / len(rs) for w, rs in got.items()}
    assert mean["groups"] > mean["alone"] > 1.2 * mean["head"] > 1.2 * mean["body"], mean
    assert not any(r.friends_hit for w in ("alone", "groups") for r in got[w])


def test_no_shot_where_a_friend_is_about_to_come_up():
    book = Book([Place(0, 0, True, 0.0, 9.0), Place(1, 0, False, 2.0, 4.0)])
    out = play(marksman(book, watch=False), lambda t: [(0, 0)], 4.0)
    assert any(c.fire for t, c, _ in out if t < 1.3) and not any(c.fire for t, c, _ in out if 1.5 < t < 2.9)
