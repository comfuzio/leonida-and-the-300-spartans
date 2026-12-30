"""Goals without AI. The runs from start to finish go through the agent's real loop, with a drawn game and a pretended
clock and controller. Whoever asks the AI there ends the test."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "sim")]

import goals  # noqa: E402
import places  # noqa: E402
import test_cab  # noqa: E402
import test_mapindex  # noqa: E402
import test_meditate  # noqa: E402
import test_refuel  # noqa: E402
import test_savegame  # noqa: E402
import test_scan  # noqa: E402
import test_workout  # noqa: E402
from capture import resize_max_width  # noqa: E402
from goals import Goal, NoAI, Rules, Seen, plain, posture, understand  # noqa: E402
from long_run import Sim  # noqa: E402
from mapindex import Find  # noqa: E402
from picture import OWN, Picture  # noqa: E402
from profiles import GAME_PROFILES  # noqa: E402
from test_agent_targets import make_agent  # noqa: E402
from test_autodrive import picture as cinema  # noqa: E402
from test_couple import DryPad  # noqa: E402
from traffic import Box  # noqa: E402
from vision_gps import CompassReading  # noqa: E402
from world import OwnCar, Route, bend  # noqa: E402

GTA = GAME_PROFILES["gta_vi"]
PERSON = Box("person", 0.8, 0.46, 0.45, 0.54, 0.80)


# ------------------------------------------------------------------ which goals
@pytest.mark.parametrize("text, goal", (
    ("Go to my marker", Goal("marker")), ("drive to the waypoint.", Goal("marker")), ("Follow the route", Goal("marker")),
    ("please go to the marker on the map!", Goal("marker")),
    ("Take a cab to my marker", Goal("marker", cab=True)), ("take a taxi", Goal("marker", cab=True)),
    ("go to the nearest gym by cab", Goal("place", find=Find("gym"), cab=True)),
    ("Work out", Goal("workout")), ("workout", Goal("workout")), ("Do a bench press", Goal("workout", "bench_press")),
    ("kettlebell", Goal("workout", "kettlebell")), ("lift weights here", Goal("workout")),
    ("Refuel my car", Goal("refuel")), ("fill it up", Goal("refuel")), ("go to the nearest gas station and refuel", Goal("place", find=Find("gas"), fuel=True)),
    ("Save my game", Goal("save")), ("save the game now", Goal("save")), ("Meditate", Goal("meditate")), ("start a meditation here", Goal("meditate")),
    ("Scan this place", Goal("scan")), ("scan the nearest WAiNK place", Goal("scan")), ("Do a scan", Goal("scan")),
    ("Go to the nearest gym", Goal("place", find=Find("gym"))), ("drive to the closest gas station.", Goal("place", find=Find("gas"))),
    ("Go to a food place", Goal("place", find=Find("food"))), ("take me to Muscle Sands", Goal("place", find=Find("gym", "Muscle Sands"))),
    ("go to the bantam boxing gym, Hamlet", Goal("place", find=Find("gym", "Bantam Boxing Gym"))),
    ("Go to Duke\u2019s Iron Boxing Gym in Rockridge", Goal("place", find=Find("gym", "Duke's Iron Boxing Gym")))))
def test_what_needs_no_ai(text, goal):
    assert understand(text, GTA) == goal


@pytest.mark.parametrize("text", (
    "", "Go to the nearest gym in Hamlet", "go to the nearest gym and work out", "go to the nearest car", "go to Hamlet",
    "go to the Arrow Gas Station", "go to Zenith and steal a car", "find Muscle Sands", "go to a cafe", "Muscle Sands",
    "go to Pizza", "Go to my marker and rob the store", "go to my marker, then work out", "work out until level 5",
    "scan all places", "scan the place near the pier", "find Letter Scrap #12", "go to my house", "don't work out", "marker",
    "go to the gym and work out", "steal a car and go to my marker", "steal a cab", "take a cab and rob the driver",
    "take a cab to my marker and rob the store", "take a cab to my house", "take a cab to work out", "meditate, then work out", "don't meditate", "save the girl", "go to the nearest gym and refuel", "take a cab to the nearest gas station and refuel", "refuel and rob it", "save my game and quit", "save money", "go to a meditation spot"))
def test_everything_else_is_for_the_ai(text):
    assert understand(text, GTA) is None


def test_other_games_leave_it_to_the_ai():
    for key, game in GAME_PROFILES.items():
        if key != "gta_vi":
            assert not any(understand(t, game) for t in ("go to my marker", "work out", "meditate", "save my game", "refuel", "go to the nearest gas station and refuel", "scan this place", "go to the nearest gym", "take a cab to my marker",
                                                           "go to Muscle Sands")), key


# ------------------------------------------------------------------ on foot or not
def box(kind, x0, y0, x1, y1):
    return Box(kind, 0.8, x0, y0, x1, y1)


BIKE = box("motorcycle", 0.45, 0.62, 0.55, 0.88)


@pytest.mark.parametrize("boxes, told", (
    ([PERSON], "foot"), ([PERSON, box("car", 0.05, 0.5, 0.3, 0.8)], "foot"),
    ([OWN], "vehicle"), ([OWN, box("person", 0.47, 0.57, 0.53, 0.7)], "vehicle"),  # the driver of an open car
    ([BIKE, box("person", 0.46, 0.4, 0.54, 0.8)], "vehicle"),  # rides it
    ([BIKE, box("person", 0.46, 0.4, 0.54, 0.9)], ""),  # stands beside it
    ([BIKE], ""), ([OWN, box("person", 0.47, 0.5, 0.53, 0.93)], ""),  # stands in front of a car
    ([PERSON, box("person", 0.5, 0.45, 0.58, 0.8)], ""), ([], ""), ([box("car", 0.45, 0.4, 0.55, 0.6)], ""),
    ([box("boat", 0.0, 0.3, 1.0, 1.0)], "")))
def test_on_foot_or_in_a_vehicle(boxes, told):
    assert posture(boxes) == told


# ------------------------------------------------------------------ the rules alone
WAY = dict(minimap=True, route=True, pin=True)


def play(rules, seconds, **seen):
    """-> the last thing it wanted, after so many seconds of the same."""
    want = ""
    for _ in range(round(seconds / 0.1)):
        rules.t = round(getattr(rules, "t", 0.0) + 0.1, 3)
        want = rules.update(Seen(**seen), rules.t) or want
        if rules.done:
            break
    return want


def on_the_way(vehicle=True):
    r = Rules(Goal("marker"), 0.0)
    assert play(r, 1.5, looked="vehicle" if vehicle else "foot", on_map=True, **WAY) == ("drive" if vehicle else "walk")
    return r


def test_it_only_begins_when_it_is_clear():
    r = Rules(Goal("marker"), 0.0)
    assert play(r, 0.9, looked="vehicle", **WAY) == "look"  # not after a moment
    for seen, why in ((dict(looked="", **WAY), "not clear"), (dict(looked="foot"), "minimap is not"),
                      (dict(looked="vehicle", minimap=True), "set your destination")):
        r = Rules(Goal("marker"), 0.0)
        play(r, 12, **seen)
        assert r.done and not r.ok and why in r.why
    r = Rules(Goal("marker"), 0.0)
    for i in range(200):  # now this, now that
        play(r, 0.1, looked=("foot", "vehicle")[i % 2], on_map=True, **WAY)
    assert r.done and "not clear" in r.why


@pytest.mark.parametrize("seen, seconds, ok, why", (
    (dict(police=True, **WAY), 1, False, "police"), (dict(lost_way=True, **WAY), 1, False, "turned round"),
    (dict(beside=True, **WAY), 1, True, "right beside"), (dict(near=True, **WAY), 21, True, "right beside"),
    (dict(minimap=True), 6, False, "not near"), (dict(), 6, False, "not near"), (dict(arrived=True), 3, True, "arrived"),
    (dict(stuck=True, **WAY), 1, False, "in the way"), (WAY, 1810, False, "30 minutes"), (dict(busy=True), 1810, False, "30 minutes")))
def test_every_end_on_the_road(seen, seconds, ok, why):
    r = on_the_way()
    want = play(r, seconds, **seen)
    play(r, 1)
    assert r.done and r.ok == ok and why in r.why and want in ("brake", "wait")


def test_it_brakes_before_it_is_over():
    r = on_the_way()
    assert play(r, 0.1, police=True, **WAY) == "brake" and not r.done
    play(r, 5, braking=True)
    assert not r.done
    play(r, 0.2)
    assert r.done
    r = on_the_way()
    play(r, 30, police=True, braking=True)
    assert r.done  # not for ever


def test_it_arrives_when_the_marker_goes_away_near_by():
    r = on_the_way()
    play(r, 3, near=True, **WAY)
    assert play(r, 1, minimap=True) == "wait" and not r.done
    play(r, 2, minimap=True)
    assert r.done and r.ok and r.why == "arrived"
    r = on_the_way(vehicle=False)
    assert play(r, 1, minimap=True) == "wait"
    assert play(r, 1, **WAY) == "walk"  # it was only misread
    play(r, 1, stuck=True, **WAY)
    assert r.done and "in the way" in r.why
    r = on_the_way(vehicle=False)
    play(r, 310, **WAY)
    assert r.done and "5 minutes" in r.why


def test_somebody_who_holds_the_character_ends_it_only_after_letting_go():
    r = on_the_way(vehicle=False)
    assert play(r, 5, held=True) == "" and not r.done
    play(r, 1, **WAY)
    assert r.done and "grabbed" in r.why


def test_after_an_interruption_it_begins_again_but_not_for_ever():
    r = on_the_way()
    for _ in range(goals.RESTARTS):
        assert play(r, 0.1, again=True, **WAY) == "wait"
        assert play(r, 1.5, looked="vehicle", **WAY) == "drive"
    play(r, 1, again=True, **WAY)
    assert r.done and "too often" in r.why


def test_the_workout_and_the_scan():
    r = Rules(Goal("workout"), 0.0)
    play(r, 0.1)
    assert play(r, 0.1) == "work" and "4 minutes" in r.late(300.0) and not r.late(100.0)
    play(r, 1, ended=(True, "the counter is full: 8/8"))
    assert r.done and r.ok and "8/8" in r.why
    r = Rules(Goal("scan"), 0.0)
    play(r, 1.5, looked="vehicle", minimap=True)
    play(r, 1)
    assert r.done and "get out" in r.why
    r = Rules(Goal("scan"), 0.0)
    assert play(r, 1.2, looked="foot", minimap=True) == "scan"
    assert play(r, 0.1) == "wait" and not r.done  # it did not say how it ended: from the start


def test_every_name_means_one_place():
    names = goals._named()
    assert len({f.name for f in names.values()}) > 100
    everything = [goals._same(p.name) for p in places.load()]
    for typed, find in names.items():
        assert understand("go to " + typed, GTA).find == find and everything.count(goals._same(find.name)) == 1
        assert find.name not in goals.others(find)


def test_the_destination_first_then_the_way():
    r = Rules(Goal("place", find=Find("gym")), 0.0)
    assert play(r, 1.2, looked="vehicle", minimap=True) == "map" and not r.late(100.0) and r.late(300.0)
    assert play(r, 0.1, ended=(True, "the destination is set")) == "look"
    assert play(r, 5, looked="vehicle", minimap=True) == "look"  # the route takes a moment
    assert play(r, 0.2, looked="vehicle", **WAY) == "drive"
    r = Rules(Goal("place", find=Find("gym")), 0.0)
    play(r, 1.2, looked="foot", minimap=True)
    play(r, 1, ended=(False, "the map was not recognised"))
    assert r.done and not r.ok and "not recognised" in r.why
    r = Rules(Goal("place", find=Find("gym")), 0.0)  # interrupted with the map open
    play(r, 1.2, looked="foot", minimap=True)
    assert play(r, 0.1, again=True) == "wait"
    assert play(r, 0.2, on_the_map=True) == "map"
    play(r, 0.1, ended=(True, ""))
    play(r, 12, looked="foot", minimap=True)
    assert r.done and "no route" in r.why


def test_a_dry_run_only_says_what_it_would_do():
    for goal, seen in ((Goal("marker"), dict(looked="vehicle", **WAY)), (Goal("workout"), {}), (Goal("scan"), dict(looked="foot", minimap=True)),
                       (Goal("place", find=Find("gym")), dict(looked="foot", minimap=True))):
        r = Rules(goal, 0.0, dry_run=True)
        want = play(r, 3, **seen)
        assert r.done and not r.ok and "dry run" in r.why and want in ("look", "wait", "brake")


def test_what_is_meant_for_the_ai_is_left_out():
    assert plain("no Triangle prompt was recognised (Y 0.4). If you see one, press Y with interact yourself, and then use reps") \
        == "no Triangle prompt was recognised (Y 0.4)"
    assert plain("8 squeezes, but the counter could not be read: look how far it is, and use reps for the rest") \
        == "8 squeezes, but the counter could not be read"
    assert plain("the counter is full: 8/8") == "the counter is full: 8/8"


def test_random_rounds_always_end_and_never_press_without_a_reason():
    rng = np.random.default_rng(1)
    wants = set()
    for n in range(1000):
        r = Rules(Goal(kind := ("marker", "workout", "scan", "place", "meditate", "save", "refuel")[n % 7], find=Find("gas") if kind == "place" else None,
                       fuel=kind == "place" and n % 3 > 0), 0.0,
                  cab_alone=n % 5 > 1, save_after=n % 4 > 0)
        t, own = 0.0, ("foot", "vehicle")[n // 7 % 2]
        busy = kind != "save"
        yes = lambda p: bool(rng.random() < p)  # noqa: E731
        while not r.done:
            t += rng.uniform(0.02, 0.2) if yes(0.98) else rng.uniform(0, 60)
            s = Seen(looked=(own, "vehicle", "", None)[rng.choice(4, p=(0.93, 0.01, 0.03, 0.03))], minimap=not busy or yes(0.9), route=yes(0.8),
                     pin=yes(0.8), on_map=n % 4 > 0 and yes(0.5), near=n % 4 > 0 and yes(0.1), beside=yes(0.002), arrived=yes(0.002), lost_way=yes(0.002),
                     busy=busy and yes(0.1), braking=busy and yes(0.5), stuck=yes(0.005), held=yes(0.002), passenger=yes(0.05), phone=yes(0.05), police=yes(0.002), again=yes(0.01),
                     ended=(yes(0.5), "x") if yes(0.05) else None)
            want = r.update(s, t)
            wants.add(want)
            assert want != "drive" or r.vehicle and (s.route or s.pin) and not s.police and not s.held
            assert want != "walk" or not r.vehicle and (s.route or s.pin) and not s.police and not s.held
            assert want != "cab" or r.may_ride or s.passenger or s.phone
            assert t < goals.TOTAL_S + 200
        assert r.why
    assert wants == {"", "look", "map", "cab", "drive", "walk", "work", "calm", "fuel", "save", "scan", "wait", "brake"}


# ------------------------------------------------------------------ from start to finish, through the real loop
class Town(Sim):
    """The route to the marker as the minimap and the compass show it, and a car or somebody on foot who moves as the
    pretended controller says. ``each(self)`` runs with every picture."""

    def __init__(self, folder, goal, foot=False, road=((60, 0), (30, 60), (160, 0)), each=lambda town: None, dry=False, **cfg):
        super().__init__(folder, None, each, **{"autodrive_long": False, **cfg})
        a = self.a
        a.goal, a.brain = goal, NoAI()
        a._maybe_plan = None  # calling it would end the loop with an error
        self.pad.dry_run = dry
        del a.gps.analyze, a.compass.analyze  # every picture counts here
        self.foot, self.pressed = foot, set()
        self.route = Route(bend(list(road)))
        self.me = OwnCar(*self.route.at(1.0, 0.0))
        self.me.speed, self.place, self.at_goal = 0.0, 1, False
        self.draw = Picture(np.random.default_rng(3))
        self.line = NS(points=self.route.points[:self.route.goal + 1], goal=self.route.goal)
        a._eyes = lambda _frame, _hide: [PERSON if self.foot else OWN]
        self.moved = self.clock.now
        self.marker, self.way = True, 0.0
        self.scenery = cv2.resize(np.random.default_rng(4).integers(40, 200, (10, 400, 3), np.uint8), (16000, 200))

    def world(self):
        dt, self.moved = self.clock.now - self.moved, self.clock.now
        s = self.pad.state
        self.pressed |= s.buttons
        if self.foot:
            self.me.way += 2.0 * s.rx * dt
            self.me.speed = 5.0 * s.ly
            self.me.x += self.me.speed * math.sin(self.me.way) * dt
            self.me.y += self.me.speed * math.cos(self.me.way) * dt
        elif dt:
            self.me.move(dt, s.lx, s.rt, s.lt, GTA.stick_dead_zone)
            if "RB" in s.buttons:  # the handbrake
                self.me.speed = max(0.0, abs(self.me.speed) - 7 * dt) * (1 if self.me.speed > 0 else -1)
        self.way += abs(self.me.speed) * dt
        first = max(0, self.place - 3)
        self.place = first + int(np.argmin(np.hypot(*(self.route.points[first:self.place + 12] - (self.me.x, self.me.y)).T)))
        self.at_goal |= self.left < 7

    @property
    def left(self):
        return math.dist(self.route.points[self.route.goal], (self.me.x, self.me.y))

    def grab(self):
        self.world()
        if self.shown != "road":
            return super().grab()
        self.n += 1
        self.each(self)
        self.frame_t = self.clock.now
        f = self.draw.draw(self.me, self.line, min(self.place, self.route.goal - 1)).copy()
        x0, y0, x1, y1 = self.draw.box
        f[:y0, :300] = 160  # not all of it is one grey
        x = round(self.way * 20) % 15000  # the street goes by
        f[200:400, 100:900] = self.scenery[:, x:x + 800]
        if self.at_goal or not self.marker:
            f[8:52, 330:694] = 70
            f[y0:y1, x0:x1] = self.draw.ground[:y1 - y0, :x1 - x0]
            cx, cy = (round(v) for v in self.draw.arrow)
            cv2.circle(f, (x0 + cx, y0 + cy), 6, (15, 15, 15), -1)
            cv2.fillPoly(f, [np.int32([(x0 + cx, y0 + cy - 4), (x0 + cx + 3, y0 + cy + 3), (x0 + cx - 3, y0 + cy + 3)])], (255,) * 3)
        else:
            gx, gy = self.route.points[self.route.goal] - (self.me.x, self.me.y)
            c, s = math.cos(self.me.way), math.sin(self.me.way)
            side, ahead = gx * c - gy * s, gx * s + gy * c
            k = 2.2 / (1 + max(ahead, -25) * 0.012)
            x, y = round(x0 + self.draw.arrow[0] + side * k), round(y0 + self.draw.arrow[1] - ahead * k * 0.65)
            h, w = self.draw.drop.shape
            x, y = min(max(x - w // 2, x0 + 2), x1 - w - 2), min(max(y - h, y0 + 2), y1 - h - 2)
            f[y - 2:y + h + 2, x - 2:x + w + 2] = 60
            f[y:y + h, x:x + w][self.draw.drop] = (215, 235, 45)
        self.frame = f
        return f

    def play(self, seconds=400):
        """Until the goal is over -> what the log says about it."""
        a, end, before = self.a, self.clock.now + seconds, self.each

        def each(town):
            before(town)
            if a.paused and a._rules is not None and a._rules.done or town.clock.now > end:
                a.stop()
        self.each = each
        self.run()
        assert not any("ERROR" in s or "crashed" in s for s in self.logs), self.logs[-3:]
        s = self.pad.state
        assert a._rules.done, "it never ends"
        assert not s.buttons and s.lt == s.rt == s.lx == s.ly == s.rx == 0.0 and not self.driver.held()
        assert a.brain.usage.calls == 0 and not self.brain.asked
        return next(x for x in reversed(self.logs) if x.startswith(("DONE", "STOPPED")))


@pytest.fixture
def town(tmp_path):
    made = []

    def make(*args, **kw):
        made.append(Town(tmp_path, *args, **kw))
        return made[-1]
    yield make
    for t in reversed(made):  # each puts back the clock that it found
        t.close_all()


MARKER = Goal("marker")


@pytest.mark.parametrize("foot, road", ((False, ((60, 0), (30, 60), (160, 0))), (False, ((90, 0), (25, -80), (170, 0))),
                                        (True, ((25, 0), (142, 0)))), ids=("drive right", "drive left", "walk"))
def test_to_the_marker(town, foot, road):
    t = town(MARKER, foot=foot, road=road)
    said = t.play()
    assert said.startswith("DONE") and "No AI was asked" in said and t.left < 40
    assert abs(t.me.speed) < 1.0 and t.pressed <= {"RB"}
    assert t.recorder.counts() == {"collected": 1} and not t.store.records


def test_the_game_drives_and_arrives(town):
    def each(t):
        if t.a._cinema and t.shown == "road":
            t.shown, t.since = "bars", t.clock.now
        if t.shown == "bars":
            t.at_goal = True
            t.pictures = {**t.pictures, "bars": [cinema(i, bars=True, prompt=t.clock.now - t.since > 30, minimap=False) for i in range(4)]}
            if t.a._cinema and not t.a.autodriving and t.a._leave_tries and not t.a._macro:
                t.shown = "road"
    t = town(MARKER, each=each, road=((400, 0), (130, 0)), autodrive_long=True)
    said = t.play()
    assert said.startswith("DONE") and any("handing over" in s for s in t.logs) and any("game is driving" in s for s in t.logs)


def when(moment, change):
    """``change`` once, so many seconds after it has begun to drive or walk."""
    since = []

    def each(t):
        if t.a.action in ("follow_gps", "walk"):
            since or since.append(t.clock.now)
        if since and len(since) == 1 and t.clock.now - since[0] > moment:
            since.append(0)
            change(t)
    return each


def shows(what):
    return lambda t: setattr(t, "shown", what)


@pytest.mark.parametrize("foot", (False, True), ids=("vehicle", "foot"))
@pytest.mark.parametrize("change, why", (
    (shows("police"), "police"), (lambda t: setattr(t, "marker", False), "not near"),
    (lambda t: setattr(t.a.stuck, "update", lambda *_a, **_k: True), "in the way")), ids=("police", "marker gone", "stuck"))
def test_it_stops_on_the_way(town, foot, change, why):
    t = town(MARKER, foot=foot, each=when(2.0, change), road=((60, 0), (135, 0)) if foot else ((300, 0), (130, 0)))
    if foot:
        t.a._destination = lambda *_: {"on_map": True, "near": False}
    said = t.play()
    assert said.startswith("STOPPED") and why in said and t.pressed <= ({"RB"} if not foot else set()) | ({"START"} if why == "police" else set())
    assert t.recorder.counts() == {"not_found": 1}


@pytest.mark.parametrize("foot", (False, True), ids=("vehicle", "foot"))
def test_somebody_grabs_the_character(town, foot):
    def grab(t):
        t.shown, t.until = "grabbed", t.clock.now + 3

    first = when(1.0, grab)

    def each(t):
        first(t)
        if t.shown == "grabbed" and t.clock.now > t.until:
            t.shown = "road"
    t = town(MARKER, foot=foot, each=each, road=((60, 0), (135, 0)) if foot else ((300, 0), (130, 0)))
    if foot:  # in a quiet moment on foot the same sign offers something (defence.py): never pressed
        t.a._destination = lambda *_: {"on_map": True, "near": False}
        assert t.play().startswith(("DONE", "STOPPED")) and "X" not in t.pressed
    else:
        assert "grabbed" in t.play() and "X" in t.pressed and t.pressed <= {"X", "RB"}


@pytest.mark.parametrize("what", ("black", "frozen", "gone", "pause", "emergency", "player"))
def test_after_an_interruption_it_goes_on_and_arrives(town, what):
    state = NS(until=None)

    def begin(t):
        state.until = t.clock.now + 6
        {"pause": lambda: t.a.set_paused(True), "emergency": t.a.emergency,
         "player": lambda: setattr(t.copilot, "player_has_control", True)}.get(what, lambda: setattr(t, "shown", what))()

    first = when(3.0, begin)

    def each(t):
        first(t)
        if state.until is not None and t.clock.now > state.until - 3 and what != "player":
            assert t.pad.state.rt == t.pad.state.lt == 0
        if state.until is not None and t.clock.now > state.until:
            state.until, t.shown, t.copilot.player_has_control = None, "road", False
            if t.a.paused:
                t.a.set_paused(False)
    t = town(MARKER, each=each)
    said = t.play()
    if what == "player":  # only Resume goes on after that
        assert said.startswith("STOPPED") and "you took the controller" in said and t.a.paused
        return
    assert said.startswith("DONE") and any("beginning again" in s for s in t.logs), t.logs


def test_nothing_set_too_far_or_unclear(town, tmp_path):
    def said(folder, **kw):
        (tmp_path / folder).mkdir()
        t = Town(tmp_path / folder, MARKER, **{k: v for k, v in kw.items() if k in ("foot", "dry", "road")})
        try:
            t.marker = kw.get("marker", True)
            if "boxes" in kw:
                t.a._eyes = kw["boxes"]
            line = t.play()
            assert not t.pressed and t.me.speed == 0
            return line
        finally:
            t.close_all()

    def broken(*_):
        raise RuntimeError("no model")
    assert "set your destination" in said("a", marker=False)
    assert "not clear" in said("c", boxes=lambda *_: [])
    assert "does not work" in said("d", boxes=broken)
    assert "dry run" in said("e", dry=True)


def test_resume_tries_it_again(town):
    t = town(MARKER)
    t.marker = False
    ends = []

    def each(t):
        if t.a.paused and t.a._rules.done and not ends:
            ends.append(t.a._rules.why)
            t.marker = True
            t.a.set_paused(False)
    t.each = each
    assert t.play().startswith("DONE") and "set your destination" in ends[0]


# -- the workout and the scan, with the drawn gym and the drawn scan camera of their own tests
def by_the_rules(a, picture, move, now, seconds=400):
    """The part of the loop that matters: the rules, or what they have started."""
    a._maybe_plan, a.brain, a.recorder = None, NoAI(), None
    a.gps = NS(shown=True)
    nothing = NS(found=False, error=0.0, roi_px=(0, 0, 1, 1), center_px=(0, 0))
    end = now() + seconds
    while not a.paused and now() < end:
        if a._too_late(now()):
            continue
        if a.task is None and a.scan is None:
            a._follow_rules(picture(), nothing, nothing, False)
        move()
    assert a.paused and a._rules.done
    return a._rules


@pytest.mark.parametrize("said, exercise, weight", (("work out", "workout", ("A",)), ("work out", "workout", None),
                                                    ("bench press", "bench_press", ("A",)), ("kettlebell", "kettlebell", None)))
def test_a_workout_until_the_counter_is_full(tmp_path, monkeypatch, said, exercise, weight):
    g = test_workout.Gym(tmp_path, monkeypatch, 10, need=(0.8, 0.8), weight=weight)
    g.agent.goal = understand(said, GTA)
    assert g.agent.goal.exercise == exercise

    def move():
        if g.agent.task is not None:
            g.step()
        else:
            g.now += 0.05
    r = by_the_rules(g.agent, g.picture, move, lambda: g.now)
    assert r.ok and "10/10" in r.why and g.count == 10 and [b for b, _ in g.taps] == ["Y", "A"][:1 + bool(weight)]


def test_a_workout_without_its_sign_presses_nothing_and_one_that_never_ends_is_ended(tmp_path, monkeypatch):
    for i, (prompt, why) in enumerate(((("Y",), "no Triangle"), (("Y", "lock"), "padlock"))):
        (tmp_path / str(i)).mkdir()
        g = test_workout.Gym(tmp_path / str(i), monkeypatch, prompt=prompt)
        g.agent.goal = Goal("workout")
        r = by_the_rules(g.agent, g.picture, lambda g=g: g.step() if g.agent.task else setattr(g, "now", g.now + 0.05), lambda g=g: g.now)
        assert not r.ok and why in r.why and not g.taps and "interact" not in r.why
    (tmp_path / "x").mkdir()
    g = test_workout.Gym(tmp_path / "x", monkeypatch)
    g.agent.goal = Goal("workout")
    monkeypatch.setattr(test_workout.Workout, "update", lambda *_: test_workout.workout.Pads(lt=1.0, rt=1.0))
    g.state = "lifting"
    r = by_the_rules(g.agent, g.picture, lambda: g.step() if g.agent.task else setattr(g, "now", g.now + 0.05), lambda: g.now)
    assert not r.ok and "4 minutes" in r.why and g.pad.state.lt == 0


@pytest.mark.parametrize("danger, why", ((dict(wanted=True, held=False), "police"), (dict(wanted=False, held=True), "grabbed")))
def test_danger_ends_a_workout(tmp_path, monkeypatch, danger, why):
    g = test_workout.Gym(tmp_path, monkeypatch)
    a, held = g.agent, []
    a.goal, a.cfg.struggle_button = Goal("workout"), "X"

    def update(*_a, **_k):
        if g.count < 3 or a.danger.held or held:
            return None
        a.danger.wanted, a.danger.held = danger["wanted"], danger["held"]
        held.append(g.now)
        return "police" if a.danger.wanted else "held"
    a.danger = NS(wanted=False, held=False, update=update)

    def move():
        if a.task is not None:
            g.step()
        else:
            g.now += 0.05
            if held and g.now > held[0] + 2:
                a.danger.held = False
    r = by_the_rules(a, g.picture, move, lambda: g.now)
    assert not r.ok and why in r.why and g.count == 3 and g.pad.state.lt == g.pad.state.rt == 0


def meditating(tmp_path, monkeypatch, mat, danger=None):
    """The agent's own step for a task, with a pretended pad, picture and clock."""
    a, logs, *_ = make_agent(tmp_path)
    a.pad = DryPad()
    a.pad.dry_run = False  # else it does not even start; there is still no real pad to send to
    monkeypatch.setattr(test_workout.agent_mod.time, "monotonic", lambda: 100.0 + mat.t)
    a.goal = understand("meditate", GTA)
    if danger is not None:
        a.danger, a.cfg.struggle_button = danger(a, mat), "X"
    nothing, shown, sent = NS(found=False, error=0.0), [None], []

    def move():
        shown[0] = mat.picture()
        if a.task is not None:
            n = len(a.pad.sent)
            a._task_on(shown[0], True, nothing, nothing)
            a.pad.tick()
            sent.extend(b for s in a.pad.sent[n:] for b in s.buttons)
        elif a.danger.held:
            a._watch_danger(shown[0])
        s, sits = a.pad.state, "Y" in sent and mat.began is None
        mat.send(test_workout.workout.Pads(lt=s.lt, rt=s.rt, lx=s.lx, ly=s.ly, rx=s.rx, ry=s.ry, press="Y" if sits else "", hold=0.4))
        mat.go(1 / 24)
    move()
    r = by_the_rules(a, lambda: shown[0], move, lambda: 100.0 + mat.t)
    s = a.pad.state
    assert s.lt == s.rt == s.lx == s.ly == s.rx == s.ry == 0.0 and set(sent) <= {"Y"} | ({"X"} if danger else set())
    return r


def test_a_meditation_from_the_prompt_to_the_end(tmp_path, monkeypatch):
    g = test_meditate.Mat(1, length=66.0)
    r = meditating(tmp_path, monkeypatch, g)
    assert r.ok and "breaths" in r.why and g.breaths >= 5 and not g.wrong


@pytest.mark.parametrize("wanted, why", ((True, "police"), (False, "grabbed")))
def test_danger_ends_a_meditation(tmp_path, monkeypatch, wanted, why):
    def danger(a, mat):
        d = NS(wanted=False, held=False)
        since = []

        def update(*_a, **_k):
            if since and mat.t > since[0] + 2:
                d.held = False  # shaken off
            if mat.breaths < 1 or since:
                return None
            since.append(mat.t)
            d.wanted, d.held = wanted, not wanted
            return "police" if wanted else "held"
        d.update = update
        return d
    g = test_meditate.Mat(1)
    r = meditating(tmp_path, monkeypatch, g, danger)
    assert not r.ok and why in r.why and g.t < 40


class SaveTown(Town):
    """The same town with a pause menu (test_savegame.py)."""

    def __init__(self, folder, goal, slot=test_savegame.OURS, after=False, **kw):
        super().__init__(folder, goal, save_slot=slot, save_after=after, struggle_button="X", **kw)
        self.game, self.down, self.squares = test_savegame.Menu(), set(), 0
        self.key = self.drawn = None

    def grab(self):
        g, now = self.game, set(self.pad.state.buttons)
        for b in now - self.down:
            if g.at != "game" or b == "START":
                g.tap(b)
        self.down = now
        if g.at == "game":
            return super().grab()
        self.moved = self.clock.now  # the world stands still meanwhile
        self.n += 1
        self.each(self)
        self.pad.tap("X", 0.05)  # another part of Leonida goes mad
        self.squares += "X" in self.pad.state.buttons
        self.frame_t = self.clock.now
        key = (g.at, g.t, g.e, g.i, g.answer, tuple(g.slots))
        if key != self.key:
            self.key, self.drawn = key, resize_max_width(g.picture())
        self.frame = self.drawn
        return self.frame


@pytest.fixture
def save_town(tmp_path):
    made = []

    def make(*args, **kw):
        made.append(SaveTown(tmp_path, *args, **kw))
        return made[-1]
    yield make
    for t in reversed(made):  # each puts back the clock that it found
        t.close_all()


def test_saving_from_start_to_finish(save_town):
    t = save_town(understand("save my game", GTA), foot=True)
    said, g = t.play(), t.game
    assert said.startswith("DONE") and g.saved == [test_savegame.OURS] and g.at == "game", t.logs[-8:]
    assert not t.squares and "X" not in g.pressed and not g.deleted


def test_square_is_free_again_after_saving(save_town):
    over = []

    def each(town):  # a moment longer than play() waits
        if town.a._rules is not None and town.a._rules.done and not over:
            over.append((town.clock.now, town.pad.blocked))
            town.a.stop = lambda: None
        if over and town.clock.now > over[0][0] + 3:
            del town.a.stop
            town.a.stop()
    t = save_town(understand("save my game", GTA), foot=True, each=each)
    t.play()
    assert over[0][1] and not t.pad.blocked


def test_saving_after_it_has_arrived(save_town):
    t = save_town(MARKER, after=True)
    said, g = t.play(), t.game
    assert said.startswith("DONE") and "saved over" in said and "NOT" not in said and g.saved == [test_savegame.OURS] and t.left < 40, t.logs[-8:]
    assert not t.squares and "X" not in g.pressed


def test_it_has_arrived_but_cannot_save(save_town):
    t = save_town(MARKER, after=True, slot="Another One 90%")
    said, g = t.play(), t.game
    assert said.startswith("DONE") and "NOT saved: there is no save" in said and not g.saved and g.at == "game" and not t.squares


def test_refuelling_from_low_to_full(tmp_path, monkeypatch):
    a, logs, *_ = make_agent(tmp_path)
    g, shown, held = test_refuel.Pump(early=1), [None], {}
    a.pad = DryPad()
    a.pad.dry_run = False  # else it does not even start; there is still no real pad to send to
    monkeypatch.setattr(test_scan.agent_mod.time, "monotonic", lambda: 100.0 + g.t)
    a.goal, a._eyes = understand("refuel", GTA), lambda *_: [OWN]
    nothing = NS(found=False, error=0.0)

    def move():
        shown[0] = g.picture()
        if a.task is not None:
            a._task_on(shown[0], True, nothing, nothing)
        s = a.pad.state
        assert not s.rt or g.at == "fill" or g.speed < 1.5
        for b in set(held) - s.buttons:
            g.press(b, g.t - held.pop(b) + 0.04)
        for b in s.buttons:
            held.setdefault(b, g.t)
        g.go(0.04, s.rt)
        a.pad.tick()
    move()
    r = by_the_rules(a, lambda: shown[0], move, lambda: 100.0 + g.t)
    s = a.pad.state
    assert r.ok and "is full" in r.why and g.tank == 1.0 and set(g.paid) == {"REFUEL"} and not s.rt and not s.buttons, (r.why, logs[-6:])


def test_first_the_way_then_the_fuel_then_the_save():
    way = dict(looked="vehicle", minimap=True)
    r = Rules(Goal("place", find=Find("gas"), fuel=True), 0.0, save_after=True)
    assert any(play(r, 0.1, **way) == "map" for _ in range(50))
    play(r, 0.1, ended=(True, ""))
    assert any(play(r, 0.1, route=True, **way) == "drive" for _ in range(50))
    play(r, 0.1, beside=True, **way)
    assert any(play(r, 0.1, **way) == "fuel" for _ in range(20))
    play(r, 0.1, ended=(False, "no pump"), **way)
    assert any(play(r, 0.1, **way) == "save" for _ in range(100))
    play(r, 0.1, ended=(True, "saved"), **way)
    play(r, 1, **way)
    assert r.done and r.ok and r.why == "the marker is right beside the vehicle; NOT refuelled: no pump; saved"


@pytest.mark.parametrize("goal", (Goal("refuel"), Goal("place", find=Find("gas"), fuel=True)))
def test_on_foot_there_is_nothing_to_refuel(goal):
    r = Rules(goal, 0.0)
    assert play(r, 10, looked="foot", minimap=True) not in ("fuel", "map") and r.done and "does not sit in a vehicle" in r.why


@pytest.mark.parametrize("seen, why", ((dict(looked="vehicle"), "sits in a vehicle"), (dict(looked="foot", trouble=True), "trouble"),
                                       (dict(looked="foot", police=True), "police")))
def test_it_is_no_moment_to_save(seen, why):
    r = Rules(Goal("save"), 0.0)
    assert play(r, 60, minimap=True, **seen) != "save" and r.done and not r.ok and why in r.why


def test_an_interrupted_save_does_not_begin_again():
    r = Rules(Goal("save"), 0.0)
    assert any(play(r, 0.1, looked="foot", minimap=True) == "save" for _ in range(100)) and not r.done
    play(r, 1, minimap=True)
    assert r.done and "interrupted" in r.why


def test_square_comes_back_with_the_minimap(tmp_path, monkeypatch):
    a, *_ = make_agent(tmp_path)
    now = [100.0]
    monkeypatch.setattr(test_scan.agent_mod.time, "monotonic", lambda: now[0])
    a.pad = DryPad()
    a.pad.block("X")
    for shown, allowed in ((True, False), (False, False), (True, False), (True, True)):
        a.gps = NS(shown=shown)
        a._menu_gone()
        now[0] += 1.0
        a._menu_gone()
        now[0] += 0.4 if not allowed else 1.0
        a._menu_gone()
        assert (a.pad.blocked == frozenset()) == allowed


@pytest.mark.parametrize("visible", (True, False))
def test_a_scan(tmp_path, monkeypatch, visible):
    a, logs = test_scan.scanning_agent(tmp_path)
    now, g = [100.0], test_scan.Game(300, -100, visible=visible)
    monkeypatch.setattr(test_scan.agent_mod.time, "monotonic", lambda: now[0])
    a.goal, a._eyes = understand("scan this place", GTA), lambda *_: [PERSON]

    def move():
        now[0] += 0.04
        if a.scan is None:
            return
        n = len(a.pad.taps)
        a._scan_on(g.picture())
        press, hold = a.pad.taps[n] if len(a.pad.taps) > n else ("", 0.0)
        g.step(NS(rx=a.pad.axes[-1]["rx"], ry=a.pad.axes[-1]["ry"], press=press, hold=hold), 0.04)
    r = by_the_rules(a, g.picture, move, lambda: now[0])
    assert r.ok == visible and ("RB" in g.pressed) == visible and g.state == "world", r.why


# ------------------------------------------------------------------ the window
def test_start_works_without_a_key(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    import app
    from missions import Target
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(app.MainWindow, "_start_preview", lambda self: None)
    monkeypatch.setattr(app, "QSettings", lambda *a: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(app.MainWindow, "_make_brain", lambda *_: pytest.fail("it wants an AI"))
    monkeypatch.setattr(QMessageBox, "exec", lambda *_: pytest.fail("it asks something"))
    started = []

    class Fake:
        def __init__(self, cfg, pad, brain, *_a, **kw):
            started.append((brain, kw["goal"], pad.dry_run))
            self.running = False
            self.cfg = cfg

        def start(self):
            pass

    monkeypatch.setattr(app, "Agent", Fake)
    w = app.MainWindow()
    try:
        w.game.setCurrentIndex(w.game.findData("gta_vi"))
        w.queue = app.MissionQueue()
        w.dry_run.setChecked(True)
        w.objective.setText("Go to the nearest gym in Hamlet")
        assert w.no_ai.isHidden()
        w.objective.setText("Go to the nearest gym")
        assert not w.no_ai.isHidden()
        w.objective.setText("Go to my marker")
        assert not w.no_ai.isHidden()
        w.on_start()
        brain, goal, dry = started[0]
        assert isinstance(brain, NoAI) and goal == Goal("marker") and dry
        with pytest.raises(RuntimeError):
            brain.decide()
        w.queue = app.MissionQueue([Target("x", "Letter Scrap #1")])
        w._refresh_queue()
        assert w.no_ai.isHidden()  # a queue is for the AI
    finally:
        w.agent = None
        w.recorder = None
        w.close()


# ------------------------------------------------------------------ a destination from the map's Index
class MapTown(Town):
    """The same town with a map (test_mapindex.py). The route is only there once the destination is set."""

    def __init__(self, folder, goal, game=None, **kw):
        super().__init__(folder, goal, **kw)
        self.game, self.down, self.marker = game or test_mapindex.Map(), set(), False
        self.key = self.drawn = None

    def grab(self):
        g, now = self.game, set(self.pad.state.buttons)
        for b in now - self.down:
            if g.map or b == "BACK":
                g.tap(b)
        self.down = now
        self.marker = g.destination is not None
        if not g.map or self.shown != "road":
            return super().grab()
        self.moved = self.clock.now  # the world stands still meanwhile
        self.n += 1
        self.each(self)
        self.frame_t = self.clock.now
        key = (g.open, g.group, g.kind, g.i, g.focus, g.destination, g.spoil)
        if key != self.key:
            self.key, self.drawn = key, resize_max_width(g.picture())
            assert self.drawn.shape == self.draw.draw(self.me, self.line, 1).shape
        self.frame = self.drawn
        return self.frame


@pytest.fixture
def map_town(tmp_path):
    made = []

    def make(*args, **kw):
        made.append(MapTown(tmp_path, *args, **kw))
        return made[-1]
    yield make
    for t in reversed(made):  # each puts back the clock that it found
        t.close_all()


@pytest.mark.parametrize("text, foot, place", (("go to the nearest gym", False, "Zenith"), ("go to the nearest gas station", False, "Arrow Gas - Hamlet"),
                                               ("go to the nearest food place", True, "Hot Dogs"), ("go to Muscle Sands", False, "Muscle Sands")))
def test_to_a_place_from_start_to_finish(map_town, text, foot, place):
    t = map_town(understand(text, GTA), foot=foot, road=((25, 0), (142, 0)) if foot else ((60, 0), (30, 60), (160, 0)))
    said = t.play()
    assert said.startswith("DONE") and "No AI was asked" in said and t.game.destination == place and not t.game.map, t.logs[-12:]
    assert t.left < 40 and abs(t.me.speed) < 1.0 and not t.game.wrong
    assert t.recorder.counts() == {"collected": 1}


@pytest.mark.parametrize("spoil", ("no map", "no groups", "wrong title", "no cross", "not taken"))
def test_it_stops_at_the_map(map_town, spoil):
    t = map_town(understand("go to the nearest gym", GTA), game=test_mapindex.Map(spoil=spoil))
    said = t.play()
    assert said.startswith("STOPPED") and not t.game.map and t.game.destination is None and t.me.speed == 0.0
    assert t.recorder.counts() == {"not_found": 1}


@pytest.mark.parametrize("what", ("black", "gone", "frozen", "pause", "emergency"))
def test_an_interruption_with_the_map_open(map_town, what):
    state = NS(until=None)

    def each(t):
        if state.until is None and t.game.map and t.game.kind:
            state.until = t.clock.now + 7
            {"pause": lambda: t.a.set_paused(True), "emergency": t.a.emergency}.get(what, lambda: setattr(t, "shown", what))()
        elif state.until and t.clock.now > state.until:
            state.until, t.shown = 0, "road"
            if t.a.paused:
                t.a.set_paused(False)
    t = map_town(understand("go to the nearest gym", GTA), each=each)
    said = t.play()
    assert said.startswith("DONE") and t.game.destination == "Zenith" and state.until == 0, t.logs[-12:]


# ------------------------------------------------------------------ too far to walk: a cab
class CabTown(MapTown):
    """The same town, on foot and far from the marker, with a drawn phone and a cab (test_cab.py)."""

    def __init__(self, folder, goal, spoil="", street=None, alone=True, **kw):
        super().__init__(folder, goal, foot=True, **{"road": ((400, 0), (130, 0)), **kw})
        self.street = street or test_cab.Street(spoil)
        self.game.destination = None if goal.kind == "place" else "marker"
        self.a._eyes = lambda _frame, _hide: self.street.boxes() if self.foot else [OWN]
        self.a.cfg.cab_alone = alone
        self.held, self.cab_t, self.end_at = set(), self.clock.now, 25.0

    def world(self):
        s, g, dt = self.pad.state, self.street, self.clock.now - self.cab_t
        self.cab_t = self.clock.now
        if g.out is None and (g.booked is not None or g.phone or self.a.task is not None):
            self.moved = self.clock.now  # the town waits, only the street moves
            if g.out is None:
                g.move(s.lx, s.ly, s.rx, dt)
            if g.out is not None:  # the cab lets it out near the marker
                i = next(i for i, p in enumerate(self.route.points) if math.dist(p, self.route.points[self.route.goal]) < self.end_at)
                self.me.x, self.me.y = self.route.points[i]
                (x0, y0), (x1, y1) = self.route.points[i], self.route.points[i + 1]
                self.me.way, self.me.speed, self.place = math.atan2(x1 - x0, y1 - y0), 0.0, i
        else:
            super().world()

    def grab(self):
        s = self.pad.state
        if self.shown == "road" and not self.game.map:
            for b in set(s.buttons) - self.held:
                if b != "BACK":
                    self.street.tap(b)
        self.held = set(s.buttons)
        f = super().grab()
        if self.shown != "road" or self.game.map:
            return f
        x0, y0, x1, y1 = self.draw.box
        self.frame = self.street.draw(f, NS(roi_px=(x0, y0, x1, y1), center_px=tuple(round(v) for v in np.add((x0, y0), self.draw.arrow))))
        return self.frame


@pytest.fixture
def cab_town(tmp_path):
    made = []

    def make(*args, **kw):
        made.append(CabTown(tmp_path, *args, **kw))
        return made[-1]
    yield make
    for t in reversed(made):  # each puts back the clock that it found
        t.close_all()


@pytest.mark.parametrize("text", ("go to my marker", "take a cab to Muscle Sands"))
def test_by_cab_from_start_to_finish(cab_town, text):
    t = cab_town(understand(text, GTA))
    said, g = t.play(), t.street
    assert said.startswith("DONE") and "No AI was asked" in said and t.left < 40, t.logs[-15:]
    assert g.booking == 1 and g.out is not None and not g.phone and not g.wrong and "X" not in t.pressed
    assert any("game's money" in s for s in t.logs) and t.recorder.counts() == {"collected": 1}


@pytest.mark.parametrize("spoil, why", (("too close", "no ride to there"), ("no phone", "phone"), ("two cars", "which car")))
def test_it_stops_when_no_cab_can_be_taken(cab_town, spoil, why):
    t = cab_town(MARKER, spoil=spoil)
    said = t.play()
    assert said.startswith("STOPPED") and "too far to walk" in said and why in said, t.logs[-8:]
    assert not t.street.phone and not t.street.wrong and "Y" not in t.pressed


def test_without_leave_it_takes_no_cab_by_itself(cab_town):
    t = cab_town(MARKER, alone=False)
    said = t.play()
    assert said.startswith("STOPPED") and "get into your vehicle" in said and not t.pressed and not t.street.taps
    t = cab_town(understand("take a cab to my marker", GTA), alone=False, spoil="expensive")  # asked for, but too dear
    said = t.play()
    assert "it would cost $190" in said and t.street.booking == 0 and not t.street.phone


def test_let_out_too_early_it_takes_no_second_cab(cab_town):
    t = cab_town(MARKER)
    t.end_at = 300.0
    said = t.play()
    assert said.startswith("STOPPED") and "still too far away" in said and t.street.booking == 1


@pytest.mark.parametrize("when_", ("booked", "riding"))
def test_a_pause_during_the_cab_books_no_second_one(cab_town, when_):
    state = NS(until=None)

    def each(t):
        g = t.street
        if state.until is None and (g.riding if when_ == "riding" else g.since > 2):
            state.until = t.clock.now + 4
            t.a.set_paused(True)
        elif state.until and t.clock.now > state.until:
            state.until = 0
            t.a.set_paused(False)
    t = cab_town(MARKER, each=each)
    said = t.play()
    assert said.startswith("DONE") and t.street.booking == 1 and not t.street.wrong and state.until == 0, t.logs[-15:]


@pytest.mark.parametrize("where, on_map, near", (((35, -50), True, True), ((90, -100), True, False), ((149, 20), False, False)))
def test_a_ring_shows_the_way_on_foot(town, where, on_map, near):
    """A place with an icon of its own has a ring instead of the drop, which the compass does not know."""
    a = town(MARKER, foot=True).a
    big = cv2.resize(test_cab.GROUND, (1920, 1080))
    test_cab.ring(big, 184 + where[0], 1012 + where[1])
    f, none = resize_max_width(big), CompassReading(False, 0.0, None, (0, 0, 1, 1), 512)
    a.gps = NS(shown=True)
    a._rules = Rules(MARKER, 0.0)
    a._ring_t = -10.0
    c = a._bearing(f, test_cab.READING, none)
    assert c.found and c.error == pytest.approx(min(1.0, math.degrees(math.atan2(where[0], -where[1] / 0.65)) / 83), abs=0.05)
    assert a._destination(f, test_cab.READING, 1.0) == {"on_map": on_map, "near": near}
    seen = CompassReading(True, 0.5, (700, 30), (0, 0, 1, 1), 512)
    a._ring_t, a._ring = -10.0, None
    assert a._bearing(f, test_cab.READING, seen) is seen and a._destination(f, test_cab.READING, 2.0)["on_map"] == on_map
    a._rules.vehicle, a._rules._step, a._ring_t = True, a._rules._travel, -10.0
    assert a._bearing(f, test_cab.READING, none) is none  # a vehicle follows the route


def test_the_rules_for_a_cab():
    far = dict(minimap=True, pin=True)
    r = Rules(Goal("marker"), 0.0)
    play(r, 2, looked="foot", **far)
    assert r.done and not r.ok and "too far to walk" in r.why and not r.may_ride  # not by itself
    r = Rules(Goal("marker"), 0.0, cab_alone=True)
    assert play(r, 1.2, looked="foot", **far) == "cab" and not r.late(1200.0) and r.late(1500.0)
    assert play(r, 0.1, ended=(True, "the ride is over")) == "look"
    play(r, 12, looked="foot", minimap=True)  # the game has taken the marker away
    assert r.done and r.ok
    r = Rules(Goal("marker"), 0.0, cab_alone=True)
    play(r, 1.2, looked="foot", **far)
    play(r, 0.1, ended=(True, ""))
    play(r, 2, looked="vehicle", **far)
    assert r.done and not r.ok and "seems to sit" in r.why
    r = Rules(Goal("marker", cab=True), 0.0)
    play(r, 2, looked="vehicle", **far)
    assert r.done and "get out first" in r.why
    r = Rules(Goal("marker", cab=True), 0.0)
    assert play(r, 1.5, looked="foot", on_map=True, **far) == "walk" and "near enough" in r.log[-1]
    r = Rules(Goal("marker"), 0.0)
    assert play(r, 0.4, looked="", passenger=True, **far) == "cab"  # it sits in one already
    r = Rules(Goal("place", find=Find("gym")), 0.0)
    play(r, 2, looked="vehicle", passenger=True, minimap=True)
    assert r.done and "sits in a cab" in r.why
    r = Rules(Goal("marker"), 0.0, dry_run=True, cab_alone=True)
    play(r, 2, looked="foot", **far)
    assert r.done and "take a cab" in r.why
