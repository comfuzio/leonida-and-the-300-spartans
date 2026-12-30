import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import range_sim  # noqa: E402
from shooting_range import Command, Score, Seen, Shooter  # noqa: E402

DT = 1 / 30


def run(shooter: Shooter, seen, seconds: float = 1.5, start: float = 0.0) -> list[Command]:
    """The same picture again and again, as if the view did not turn."""
    return [shooter.update(start + i * DT, seen) for i in range(int(seconds / DT))]


def ready(**kw) -> Shooter:
    s = Shooter(**kw)
    s.start()
    return s


def test_counting_like_the_game():
    s = Score()
    assert [s.hit(True) for _ in range(5)] == [100] * 5
    assert s.hit(False) == 50  # x2 after 5 in a row
    for _ in range(4):
        s.hit(True)
    assert s.hit(True) == 300  # x3 after 10
    s.miss()
    assert s.hit(True) == 200 and (s.hits, s.misses, s.bullseyes) == (12, 1, 11)  # one step down, not back to the start
    s.miss(), s.miss(), s.miss()
    assert s.hit(True) == 100


def test_does_nothing_before_start_and_after_stop():
    s, foe = Shooter(), [Seen(0, 0, 1.2, True)]
    assert set(run(s, foe)) == {Command()}
    s.start()
    assert any(c.fire for c in run(s, foe, start=5))
    s.stop()
    assert set(run(s, foe, start=10)) == {Command()}


def test_stops_by_itself_away_from_the_range():
    s, foe = ready(), [Seen(0, 0, 1.2, True)]
    assert s.update(0.0, foe, on_range=False) == Command() and not s.active
    assert set(run(s, foe, start=1)) == {Command()}  # and does not start again by itself


@pytest.mark.parametrize("foe", [False, None])
def test_never_fires_at_friends_or_at_what_it_cannot_tell(foe):
    assert not any(c.fire for c in run(ready(), [Seen(0, 0, 1.2, foe)], 4))


@pytest.mark.parametrize("foe", [False, None])
@pytest.mark.parametrize("away,fires", [(1.0, False), (1.9, False), (6.0, True)])
def test_leaves_room_for_somebody_close_by(foe, away, fires):
    seen = [Seen(0, 0, 1.2, True), Seen(away, 0, 1.2, foe)]
    assert any(c.fire for c in run(ready(), seen)) is fires


def test_does_not_fire_while_the_target_is_off_the_crosshair():
    out = run(ready(), [Seen(12, 0, 1.2, True)], 0.3)
    assert not any(c.fire for c in out) and out[-1].turn > 0.5


def test_reloads_when_empty_and_in_a_pause():
    s = ready(magazine=2)
    out = run(s, [Seen(0, 0, 1.2, True)], 4)
    first = next(i for i, c in enumerate(out) if c.reload)
    assert sum(c.fire for c in out[:first]) == 2
    assert not any(c.fire for c in out[first:first + int(s.reload_s / DT)])
    s = ready(magazine=6)
    s.shots = 2
    assert any(c.reload for c in run(s, []))


@pytest.mark.parametrize("factor", [0.6, 0.68, 1.3])
def test_learns_how_fast_the_view_turns(factor):
    known = range_sim.play(3, factor=factor)
    assert known.gain == pytest.approx(1.0, abs=0.12)
    assert abs(known.delay) < 0.07


def test_learning_helps():
    seeds = range(6)
    with_it = sum(range_sim.play(s, factor=0.68).score.points for s in seeds)
    without = sum(range_sim.play(s, factor=0.68, learn=False).score.points for s in seeds)
    assert with_it > without


def test_rounds_at_the_pretended_range():
    rounds = [range_sim.play(s) for s in range(12)] + [range_sim.play(s, unsure=0.2) for s in range(6)]
    assert sum(r.friends_hit for r in rounds) == 0
    assert sum(r.score.misses for r in rounds) / len(rounds) < 3
    assert sum(r.score.hits for r in rounds) / sum(r.foes for r in rounds) > 0.65


def test_who_has_just_ducked_still_counts():
    s, friend, foe = ready(learn=False), Seen(1.5, 0, 1.2, False), Seen(0, 0, 1.2, True)
    assert not any(c.fire for c in run(s, [foe, friend], 1.0))
    out = run(s, [foe], 5.0, start=1.0)
    assert not any(c.fire for c in out[:int(2.5 / DT)]) and any(c.fire for c in out)


def test_who_was_only_glimpsed_does_not_hold_back_the_shots_for_long():
    """The reader takes a piece of wall for a friend in one picture while turning: that cost all the time of a target."""
    friend, foe = Seen(1.5, 0, 1.2, False), Seen(0, 0, 1.2, True)
    for pictures, soon in ((2, True), (4, False)):
        s = ready(learn=False)
        assert not any(c.fire for c in run(s, [foe, friend], pictures * DT))
        out = run(s, [foe], 2.0, start=pictures * DT)
        assert not any(c.fire for c in out[:int(0.4 / DT)]) and any(c.fire for c in out) is soon


def test_when_everybody_runs_the_same_way_it_is_the_view():
    s = ready(learn=False)
    fired = [s.update(i * DT, [Seen(6 * i * DT - 1 + dx, 0, 1.5, True) for dx in (0, 9)]).fire for i in range(20)]
    assert not any(fired)


def test_more_room_until_the_turning_speed_is_known():
    s = ready()
    assert s.keep_away > s.KEEP_AWAY and ready(learn=False).keep_away == s.KEEP_AWAY
