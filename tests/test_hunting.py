"""The hunting facts (assets/gta_vi_hunting.json, hunting.py)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hunting  # noqa: E402
from build import __file__ as build_file  # noqa: E402

FACTS = hunting.facts()
CERTAIN = set(FACTS["certainty"])


def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def test_every_line_has_a_source_and_says_how_certain_it_is():
    known = {s["id"] for s in FACTS["sources"]}
    n = 0
    for d in walk({k: v for k, v in FACTS.items() if k not in ("sources", "certainty")}):
        for key in d:
            if key.endswith("certainty"):
                n += 1
                sources = d.get(key.replace("certainty", "sources"), [])
                assert d[key] in CERTAIN and set(sources) <= known, d
                assert sources or d[key] in ("unknown", "contradictory"), d
                assert d[key] != "confirmed" or len(sources) >= 2, d
        if "sources" in d and isinstance(d["sources"], list):
            assert any(k in d for k in ("certainty", "claim", "fact")) or "source" in d, d
    assert n > 250


def test_sources_are_public_pages_and_none_is_one_we_must_not_read():
    for s in FACTS["sources"]:
        assert s["url"].startswith("https://") and s["publisher"]
    text = json.dumps(FACTS)
    assert "map.stateofleonida.net" not in text and "https://gta.wiki" not in text


def test_all_missions_and_animals():
    assert [m["number"] for m in FACTS["missions"]] == list(range(16))
    ids = [a["id"] for a in FACTS["animals"]]
    assert len(ids) == len(set(ids))
    assert sum(w.count for n in range(1, 16) for w in hunting.wanted(n)) == 38
    for n in range(1, 16):
        assert hunting.wanted(n) and hunting.areas(n), n


def test_the_exact_kind_counts():
    assert hunting.find("golden  fox").id == "golden_fox" and hunting.find("Nine Banded Armadillo") and hunting.find("Fox") is None


def test_unknown_stays_unknown():
    buck = hunting.find("Piebald Whitetail Buck")
    assert buck.large is None and any("carried or photographed" in w for w in hunting.warnings(11))
    assert hunting.find("Golden Fox").advised is None  # the guides disagree
    assert hunting.known("unknown") is None and hunting.find("Whitetail Doe").where is None
    assert "CONTRADICTORY" not in json.dumps(FACTS)


def test_the_players_rules_come_first():
    for a in hunting.animals().values():
        assert a.gun == hunting.SNIPER
    rules = {r["id"]: r for r in FACTS["player_rules"]}
    assert rules["sniper_only"]["verdict"] == "disagrees" and len(rules) == 9
    assert any("may ruin it" in w for w in hunting.warnings(3))


@pytest.mark.parametrize("name, large", [("American Alligator", True), ("Wild Boar", True), ("Cane Toad", False), ("Marsh Rabbit", False)])
def test_large_or_small(name, large):
    assert hunting.find(name).large is large


def test_dangerous_animals_are_named_before_the_hunt():
    text = " ".join(hunting.warnings(6))
    assert "American Crocodile: attacks" in text and "Cottonmouth: whether it hurts" in text
    assert any("Skunk: night" in w for w in hunting.warnings(2))


def test_the_file_is_in_the_package():
    assert '"gta_vi_hunting.json"' in Path(build_file).read_text(encoding="utf-8")
