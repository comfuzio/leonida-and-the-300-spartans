"""The built-in GTA VI place list: what it finds, what it leaves alone, and where it is used."""

import json

import pytest

import places
from achievement_planner import plan_achievement, plan_without_ai
from places import Place, destination, find, place_notes
from tools.update_places import convert, problem, report, unfinished

GAMES = ("Grand Theft Auto VI", "GTA VI")
SMALL = (
    Place("Hamlet", "", 0, 0, is_area=True),
    Place("Port Gellhorn", "", 0, 5000, is_area=True),
    Place("Bantam Boxing Gym", "Hamlet", 0, -150, ("gym",)),
    Place("Maybe Gym", "Hamlet", 10, 0, ("gym",), unsure=True),
    Place("Iron Gym", "Port Gellhorn", 0, 5100, ("gym",)),
    Place("Arrow Gas Station", "Port Gellhorn", 300, 5000, ("gas",)),
    Place("Salt & Sand, Bar", "Hamlet", 90, 90, ("bar",)),
)


def test_kind_in_an_area_confirmed_and_inside_first():
    assert [p.name for p in find("nearest gym in Hamlet", places=SMALL)] == [
        "Bantam Boxing Gym", "Maybe Gym", "Iron Gym"]


def test_a_named_place_wins_over_its_kind():
    assert [p.name for p in find("Drive to bantam boxing gym!", places=SMALL)] == ["Bantam Boxing Gym"]


@pytest.mark.parametrize("text", ["", "Follow the GPS to the waypoint", "Collect Letter Scrap #12",
                                  "Park the car and go to sleep", "Win the race"])
def test_other_objectives_find_nothing(text):
    assert find(text) == []


def test_notes_say_where_and_when_the_area_has_none():
    notes = place_notes("gym in Hamlet", places=SMALL)
    assert "Bantam Boxing Gym, Hamlet: about 150 m south of the middle of Hamlet" in notes
    assert "Maybe Gym" in notes and "(not confirmed)" in notes
    assert "none known in Hamlet" in place_notes("gas station in Hamlet", places=SMALL)
    assert "not sorted by distance" in place_notes("go to a gym", places=SMALL)


def test_other_games_get_no_places():
    assert place_notes("go to the nearest gym", "GTA 5") == "" and destination("go to the nearest gym", "GTA 5") == []


@pytest.mark.parametrize("text,ok", [
    ("Go to the nearest gym", True), ("Bantam Boxing Gym", True), ("find a gas station in Port Gellhorn", True),
    ("go to Hamlet", True), ("go to Salt & Sand, Bar", True),
    ("find all gyms", False), ("go to the gym and train", False), ("find the treasure in Hamlet", False),
    ("rob the gas station", False), ("gym", False)])
def test_only_plain_trips_skip_the_ai(text, ok):
    assert bool(destination(text, places=SMALL)) is ok


def test_plan_it_makes_a_trip_without_ai():
    res = plan_without_ai("Go to the Bantam Boxing Gym", [], GAMES, finder=lambda q: None)
    assert res is not None and res.cost_usd == 0 and res.error is None
    [target] = res.queue.targets
    assert target.location_hint == "Bantam Boxing Gym, Hamlet" and "gtadb.org" in res.plan.summary
    assert plan_without_ai("Get all Letter Scraps", [], GAMES, finder=lambda q: None) is None
    assert plan_without_ai("Go to the nearest gym", [], ("GTA 5",), finder=lambda q: None) is None


def test_ai_plan_gets_the_places_and_works_without_a_guide():
    seen = []

    class Llm:
        model = "fake"

        def structured(self, system, prompt, schema, effort):
            seen.append(prompt)
            obj = schema(achievement="x", summary="", autopilot_suitable=True, caveats="", steps=[])
            return type("R", (), {"obj": obj, "error": None, "cost": 0.0})()

    assert plan_achievement(Llm(), "Train at a gym in Hamlet").error is None
    assert "Bantam Boxing Gym" in seen[0]
    assert plan_achievement(Llm(), "All Letter Scraps").error and len(seen) == 1


def test_agent_reads_guide_and_places_for_the_objective():
    from agent import Agent, AgentConfig
    a = Agent.__new__(Agent)
    a.cfg, a.learned = AgentConfig(game="GTA VI"), None
    assert "Bantam Boxing Gym" in a._reference(None, "Go to the Bantam Boxing Gym")
    a.cfg = AgentConfig()
    assert a._reference(None, "Go to the Bantam Boxing Gym") == ""


def test_shipped_list_is_complete_and_credited():
    raw = json.loads(places.DATA_FILE.read_text(encoding="utf-8"))
    assert "CC BY 4.0" in raw["credit"] and len(places.load()) == len(raw["places"]) > 3000


def test_missing_file_is_harmless(tmp_path):
    assert places.load(tmp_path / "none.json") == ()


def test_convert_drops_unnamed_removed_and_unplaced():
    def row(name, pos, tags):
        return [name, pos, None, "", None, None, tags, "", []]
    got = convert({"L1": row("?, Hamlet", [1, 2], []), "L2": row("Old Gym, Hamlet", [1, 2], ["demolished"]),
                   "L3": row("Lost Gym, Hamlet", None, []), "L4": row("Cut Above?, Hamlet", [1.4, 2.6], ["#hair"])},
                  {"labels": [{"name": "Hamlet", "point": [0, 0], "kind": "municipality"},
                              {"name": "Atlantic Ocean", "point": [9, 9], "kind": "ocean"}]})
    assert got == [["Hamlet", "", 0, 0, [], 1, 0], ["Cut Above", "Hamlet", 1, 3, ["hair"], 0, 1]]


@pytest.mark.parametrize("name, stand_in", [
    ("_ Mamey Cir", True), ("_Pennywort St", True), ("? (N)", True), ("(E)?", True), ("C", True), ("?", True), ("", True),
    ("84", False), ("24/7", False), ("Mio?", False), ("H_DD_N", False), ("Tortoise Head Power Plant (N)", False)])
def test_unfinished_names(name, stand_in):
    assert unfinished(name) is stand_in
    got = convert({"L1": [f"{name}, Hamlet", [1, 2], None, "", None, None, [], "", []]}, {"labels": []})
    assert bool(got) is not stand_in


def test_a_broken_download_does_not_replace_the_list():
    old = [[f"Place {i}", "", 0, 0, [], 0, 0] for i in range(3000)]
    assert problem(old[:500], []) and problem(old[:2000], old)
    assert problem(old[:2900], old) == "" and problem(old, []) == ""


def test_report_names_what_changed_and_stays_inside_its_code_block():
    old = [["Old Gym", "Hamlet", 0, 0, [], 0, 0], ["Same", "", 0, 0, [], 0, 0]]
    new = [["New ```\n@someone", "Hamlet", 0, 0, [], 0, 0], ["Same", "", 5, 5, [], 0, 0]]
    text = report(new, old)
    assert "1 names added, 1 removed" in text and "Old Gym, Hamlet" in text and "Same" not in text
    assert text.count("```") == 4 and "New ''' @someone, Hamlet" in text
