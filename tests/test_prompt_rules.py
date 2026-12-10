from claude_brain import system_rules


def test_collision_guidance_in_planner_prompt():
    rules = system_rules("legend", "BACK", "DPAD_DOWN:1.2")
    assert "Collision awareness" in rules
    assert "short hold_seconds" in rules  # waits stay short so the agent reassesses quickly
    assert "Do not start autodrive when a visible hazard" in rules
    assert "{" not in rules and "\\\n" not in rules  # template fully formatted, no stray continuations
