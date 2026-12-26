"""Behaviour tab logic: polite/de-escalation prompt, care detours that resume the guide, character switching."""

import time

from behaviours import BehaviourConfig, Character
from claude_brain import system_rules
from missions import Target
from test_agent_targets import decision, feed, make_agent


def test_config_roundtrip_and_prompt():
    cfg = BehaviourConfig(polite=True, greet_button="DPAD_LEFT", defuse=True,
                          characters=BehaviourConfig.parse_characters("Jason = DPAD_DOWN:0.6, DPAD_LEFT; Lucia"),
                          current_character="Jason", auto_switch=True)
    cfg.care["eat"].enabled = True
    cfg.care["gym"].every_min = 45
    again = BehaviourConfig.from_json(cfg.to_json())
    assert again.polite and again.greet_button == "DPAD_LEFT" and again.care["eat"].enabled
    assert again.care["gym"].every_min == 45 and [c.name for c in again.characters] == ["Jason", "Lucia"]
    assert again.character("lucia").switch_combo == "" and again.character("JASON").switch_combo
    assert BehaviourConfig.format_characters(again.characters) == "Jason = DPAD_DOWN:0.6, DPAD_LEFT; Lucia"
    text = again.prompt_section()
    assert "DPAD_LEFT" in text and "never draw or use a weapon" in text and "hungry" in text
    assert "tired" not in text  # sleep is off
    rules = system_rules("legend", "BACK", "B", behaviour=text)
    assert rules.endswith(text) and "Behaviour settings chosen by the player" in rules
    assert BehaviourConfig.from_json("not json").polite is False
    off = BehaviourConfig(defuse=False)
    assert "De-escalate" not in off.prompt_section() and system_rules("l", "B", "B", behaviour="") == system_rules("l", "B", "B")


def _queue():
    return [Target("go 1", "Letter Scrap #1"), Target("go 2", "Letter Scrap #2")]


def test_need_seen_starts_detour_and_resumes_the_guide(tmp_path):
    a, logs, store, rec = make_agent(tmp_path, _queue())
    a.behaviour.care["eat"].enabled = True
    a.history.append("note before detour")
    feed(a, decision(action="follow_gps", needs_seen=["hungry"]))
    assert a._care is not None and a._care.key == "eat" and "hungry" in a.cfg.objective
    assert a.target.name == "Letter Scrap #1" and a.queue.targets[0].status == "active"
    # finishing the meal must not tick off the collectible
    feed(a, decision(action="complete", target_status="collected_now"))
    assert a._care is None and a.cfg.objective == "go 1" and a.target.name == "Letter Scrap #1"
    assert not store.is_done("Letter Scrap #1") and not a.paused
    assert "note before detour" in a.history[0]
    assert rec.counts() == {"care": 1}
    # cooldown: the same need right away does not start another detour
    feed(a, decision(action="follow_gps", needs_seen=["hungry"]))
    assert a._care is None


def test_disabled_needs_are_ignored_and_give_up_after_not_here(tmp_path):
    a, *_ = make_agent(tmp_path, _queue())
    feed(a, decision(needs_seen=["tired"]))  # sleep is off by default
    assert a._care is None
    a.behaviour.care["sleep"].enabled = True
    feed(a, decision(needs_seen=["tired"]))
    assert a._care.key == "sleep"
    feed(a, decision(target_status="not_here"))
    feed(a, decision(target_status="not_here"))
    assert a._care is None and a.target.name == "Letter Scrap #1" and a.queue.targets[0].status == "active"


def test_timed_detour(tmp_path):
    a, *_ = make_agent(tmp_path, _queue())
    rule = a.behaviour.care["gym"]
    rule.enabled, rule.every_min = True, 30
    a._check_care_timers()
    assert a._care is None
    a._care_clock = time.monotonic() - 31 * 60
    a._check_care_timers()
    assert a._care is rule


def test_character_switch_for_a_guide_step(tmp_path):
    targets = [Target("go 1", "Mission A", character="Lucia"), Target("go 2", "Mission B", character="Jason")]
    a, logs, *_ = make_agent(tmp_path, [])
    a.behaviour = BehaviourConfig(characters=[Character("Jason", "DPAD_DOWN:0.6, DPAD_LEFT"),
                                              Character("Lucia", "")],
                                  current_character="Jason", auto_switch=True)
    from missions import MissionQueue
    a.queue = MissionQueue(targets)
    assert a._activate_next()  # Lucia needed, but no switch sequence is set for her
    assert not a._macro and any("no switch sequence" in m for m in logs)
    a.behaviour.characters[1].switch_combo = "DPAD_DOWN:0.6, DPAD_RIGHT"
    a.target = None
    targets[0].status = "pending"
    assert a._activate_next()
    assert [b for op, b, _ in a._macro if op == "hold"] == ["DPAD_DOWN", "DPAD_RIGHT"] and a._macro_kind == "switch"
    assert a.behaviour.current_character == "Lucia"
    # running the switch sequence must not start "autodrive"
    a._macro_next_t = 0
    while a._macro or a._macro_held:
        a._run_macro()
        a._macro_next_t = 0
    assert not a.autodriving and a._macro_kind == "autodrive" and "Character switch sent." in logs
