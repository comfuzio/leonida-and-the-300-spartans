"""The closed aiming loop (range_aim.py) in the nasty pretended range (tools/range_hard.py)."""

import statistics
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

import range_hard as hard  # noqa: E402
from range_aim import Sharpshooter, Stick  # noqa: E402
from range_losses import Round, best  # noqa: E402
from range_plan import Marksman  # noqa: E402
from shooting_range import Seen  # noqa: E402


def pushed(stick, speed, delay, dead, curve, mode="aim", late=True):
    """Pushes the stick to and fro and shows it what a view with these numbers does."""
    true = Stick(speed)
    true.dead, true.curve, true.speeds = dead, curve, {(mode, 0): speed, (mode, 1): 0.8 * speed}
    dt, where, shown = 0.02, [(0.0, 0.0)], (0.0, 0.0)
    back = round(delay / dt)
    for i in range(160):
        t, p = i * dt, (1.0, -1.0, 0.7, -0.7, 0.85, -0.85)[i // 12 % 6]
        stick.pushes.append((t, p, p))
        where.append(tuple(w + true.rate(p, mode, a) * dt for a, w in enumerate(where[-1])))
        if i % 3 == 0:
            now = where[max(0, i - back)]
            if i:
                stick.moves.append((t - 3 * dt, t, now[0] - shown[0], now[1] - shown[1], mode))
            shown = now


@pytest.mark.parametrize("speed, delay, dead, curve", [(30, 0.22, 0.1, 3.5), (30, 0.5, 0.1, 4.0), (45, 0.3, 0.15, 2.0), (20, 0.16, 0.05, 1.5)])
def test_learns_the_stick(speed, delay, dead, curve):
    s = Stick()
    pushed(s, speed, delay, dead, curve)
    true = Stick(speed)
    true.dead, true.curve, true.speeds = dead, curve, {("aim", 0): speed}
    assert s.learn() and s.delay == pytest.approx(delay, abs=0.04)
    for p in (0.7, 0.85, 1.0):
        assert s.rate(p, "aim") == pytest.approx(true.rate(p, "aim"), rel=0.25)
    assert s.speed("aim", 1) == pytest.approx(0.8 * s.speed("aim", 0), rel=0.1)


def test_slow_motion_has_its_own_speed():
    s = Stick()
    assert s.speed("focus", 0) == pytest.approx(0.5 * s.speed("aim", 0))  # until it is measured
    pushed(s, 13, 0.22, 0.1, 3.5, "focus")
    assert s.learn() and s.speed("focus", 0) == pytest.approx(13, rel=0.15) and s.speed("aim", 0) == pytest.approx(s.first)


def test_the_stick_is_not_learned_from_nothing_or_nonsense():
    s = Stick()
    assert not s.learn()
    pushed(s, 30, 0.22, 0.1, 3.5)
    for i, m in enumerate(list(s.moves)):
        s.moves[i] = (*m[:2], 3.0 * (-1) ** (i // 2), 2.0 * (-1) ** (i // 3), "aim")
    assert not s.learn() and not s.learnt


@pytest.mark.parametrize("rate", [-25, -3, 0.5, 8, 29])
def test_push_and_rate_are_opposites(rate):
    s = Stick()
    assert s.rate(s.push(rate, "aim"), "aim") == pytest.approx(rate)
    assert s.push(500, "aim") == pytest.approx(1.0)


class Range:
    """One target straight ahead, only its chest; the view does not move, so nothing else can be reached."""

    def __init__(self, points=lambda shots: 0):
        self.s, self.t, self.fired, self.points = Sharpshooter(), 0.0, [], points
        self.s.start()

    def run(self, seconds, foe=True, x=0.0, head=0.0):
        out = []
        for _ in range(round(seconds / 0.05)):
            self.t += 0.05
            late = [f for f in self.fired if f < self.t - 0.25]
            c = self.s.update(self.t, [Seen(x, 0.0, 1.2, foe, head)], new=True, moved=(0.0, 0.0), points=self.points(len(late)))
            self.fired += [self.t] * c.fire
            out.append(c)
        return out


def test_no_second_shot_before_the_first_is_known():
    r = Range(lambda n: 25 * n)
    r.run(4)
    gaps = [b - a for a, b in zip(r.fired, r.fired[1:])]
    assert len(r.fired) >= 3 and min(gaps) > 0.25 and r.s.score.misses == 0


def test_every_miss_is_noticed_and_after_two_it_measures_again():
    r = Range()
    r.run(5)
    assert len(r.s.noticed) >= 2 and all(b - a < 0.6 for a, b in r.s.noticed)
    second = r.s.noticed[1][1]
    assert not [f for f in r.fired if second < f < second + r.s.AGAIN_S]


def test_no_shot_at_a_head_that_no_picture_shows_in_the_middle():
    """The game slows the view on a target. The stick was pushed far enough for the head, but the pictures show no turning."""
    r = Range(lambda n: 25 * n)
    r.run(5, head=0.8)
    assert len(r.fired) == 2 and r.s.score.misses == 0  # both at the chest


def test_friends_and_strangers_are_never_shot():
    for foe in (False, None):
        r = Range()
        r.run(3, foe=foe)
        assert not r.fired


def test_a_score_that_cannot_be_read_does_not_stop_it():
    r = Range(lambda n: None)
    r.run(5)
    assert len(r.fired) >= 3 and r.s.score.misses == 0


@pytest.fixture(scope="module")
def rounds():
    groups, out = hard.alien(), {"new": [], "before": [], "slow": []}
    for seed in range(5):
        for who in out:
            d = hard.day(seed)
            d.delay += 0.27 * (who == "slow")
            book = hard.known(groups, seed)
            s = Marksman(book) if who == "before" else Sharpshooter(book, stands=(d.turned, 0.0))
            out[who].append(hard.play(s, groups, d, seed, placed=who != "before"))
    return out


def test_much_better_than_before(rounds):
    points = {k: statistics.median(p.score.points for p in v) for k, v in rounds.items()}
    assert points["new"] > 7000 and points["slow"] > 2000 and points["before"] < 1000


def test_misses_are_noticed_before_the_next_shot(rounds):
    for p in rounds["new"] + rounds["slow"]:
        assert len(p.noticed) >= p.score.misses - 1 and all(s < 1.3 for s in p.noticed)


def test_no_friend_is_hit_between_the_targets():
    for number in (3, 4):
        groups = hard.course(number)
        d = hard.day(number)
        p = hard.play(Sharpshooter(hard.known(groups, number)), groups, d, number, mixed=True)
        assert p.friends_hit == 0 and p.score.points > 0


def test_the_diary_adds_up(rounds):
    for p in rounds["new"]:
        lost = hard.losses(p.diary)
        assert sum(lost.values()) + p.score.points == best(len(p.diary.targets)) and Round.read(p.diary.text()) == p.diary


def test_the_same_round_for_everybody():
    g = hard.alien()
    a, b = (hard.play(Sharpshooter(hard.known(g, 1)), g, hard.day(1), 1) for _ in range(2))
    assert a.diary == b.diary and a.score.points == b.score.points and best(sum(len(x) for x in g)) == 11125


def counting(readings, fired=()):
    """A loop that sees nobody, and what it believes is left after each picture (every 0.1 s, true 0.25 s before)."""
    s, out = Sharpshooter(delay=0.25), []
    s.start()
    for i, n in enumerate(readings):
        t = i * 0.1
        s._shot_at += [f for f in fired if t - 0.1 < f <= t]
        s._look_at_bullets(t, n)
        out.append((s.shots, s.magazine))
    return s, out


def test_the_magazine_is_learned_from_the_display():
    _, out = counting([6, 6, 6])
    assert out == [(33, 33), (6, 6), (6, 6)]
    _, out = counting([5, 5, 6, 6, 4, 4])  # it was not full at first
    assert out[1] == (5, 5) and out[3] == (6, 6) and out[5] == (4, 6)


def test_one_wrong_or_missing_number_changes_nothing():
    _, out = counting([6, 6, 1, 6, None, 6, 33, 6, 6])
    assert set(out[1:]) == {(6, 6)}


def test_a_shot_the_late_picture_does_not_show_yet_is_not_forgotten():
    _, out = counting([6] * 8, fired=[0.42])
    assert out[5][0] == 6 - 1  # the picture is from before the shot
    _, out = counting([6] * 8 + [5] * 3, fired=[0.42])
    assert out[-1] == (5, 6)


@pytest.mark.parametrize("holds", [3, 6, 20])
def test_a_small_magazine_is_reloaded_in_time(holds):
    groups = hard.alien()
    book = hard.known(groups, 1)
    p = hard.play(Sharpshooter(book), groups, hard.day(1), 1, magazine=holds)
    assert len(p.diary.reloads) >= p.score.hits // holds - 1 and p.score.hits > 25


def test_without_the_number_everything_is_as_before():
    s = Sharpshooter()
    s.start()
    for i in range(20):
        s.update(i * 0.1, [], new=True)
    assert (s.shots, s.magazine) == (33, 33)


def test_heads_only_when_asked_and_only_from_that_multiplier():
    def aims(heads_from, row, missed=0):
        s = Sharpshooter(heads_from=heads_from)
        s.start()
        s.score.row, s.row = row, missed
        s._time_for_more = lambda tr: True
        return s._aim(type("T", (), {"head": 1.5, "body": 0})())[1]
    assert not aims(None, 20) and not aims(5, 19) and aims(5, 20) and not aims(5, 20, missed=1)
